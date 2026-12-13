"""Linux filesystem confinement and process-tree supervision for one shell.

The mounted backend scopes metadata updates with read-only mounts. Bare
Landlock cannot scope them by path, so its seccomp filter denies them globally.
"""

import ctypes
import errno
import json
import os
import platform
from pathlib import Path
import select
import signal
import stat
import subprocess
import sys
import tempfile
from typing import Literal, cast, get_args

PermissionMode = Literal["read-only", "workspace-write", "full-access"]
MODES = get_args(PermissionMode)
# These architectures use Linux's common syscall numbering.
_AUDIT_ARCH = {"x86_64": 0xC000003E, "aarch64": 0xC00000B7, "riscv64": 0xC00000F3}
_CREATE, _ADD, _RESTRICT = 444, 445, 446
_EXECUTE = 1
_WRITE_FILE = 1 << 1
_READ_FILE = 1 << 2
_READ_DIR = 1 << 3
_READ_RIGHTS = _EXECUTE | _READ_FILE | _READ_DIR
_WRITE_RIGHTS = _WRITE_FILE | sum(1 << bit for bit in range(4, 15))
_IOCTL_DEV = 1 << 15
_SYSTEM_DIRS = (
    "/bin", "/sbin", "/lib", "/lib32", "/lib64", "/usr/bin", "/usr/sbin",
    "/usr/lib", "/usr/lib32", "/usr/lib64", "/usr/local/bin", "/usr/local/lib",
    "/usr/share/locale", "/usr/share/zoneinfo", "/usr/share/terminfo",
)
_SYSTEM_FILES = (
    "/etc/gitconfig", "/etc/ld.so.cache", "/etc/localtime", "/etc/nsswitch.conf", "/etc/passwd",
    "/etc/ssl/certs/ca-certificates.crt",
    "/etc/group", "/etc/hosts", "/etc/resolv.conf", "/dev/null", "/dev/urandom",
)


def normalize_mode(mode: str) -> PermissionMode:
    mode = mode.replace("_", "-") if isinstance(mode, str) else ""
    if mode not in MODES:
        raise ValueError("Expected read-only, workspace-write or full-access.")
    return cast(PermissionMode, mode)


# The launcher writes this before exec. Command output cannot impersonate setup failures.
SHELL_READY = b"FRIDAY_READY\0"
SANDBOXES = ("auto", "bubblewrap", "landlock", "none")
_RUNNER = "/run/friday-sandbox.py"
_BWRAP = ("/usr/bin/bwrap", "--unshare-user", "--unshare-pid", "--unshare-ipc", "--unshare-uts",
          "--new-session", "--die-with-parent", "--disable-userns", "--cap-drop", "ALL")


def effective_sandbox(mode: PermissionMode, sandbox: str) -> str:
    if sandbox not in SANDBOXES:
        raise ValueError(f"Unknown sandbox: {sandbox}")
    if mode == "full-access":
        return "none"
    if sandbox == "auto":
        return select_sandbox(sandbox)[0]
    return "landlock" if sandbox == "none" else sandbox


def _bubblewrap(workspace_fd, grants, mode, tmpdir, command, links):
    # Build an empty root, not a read-only view of the user's entire home.
    args = [*_BWRAP, "--proc", "/proc", "--dev", "/dev", "--perms", "0700", "--tmpfs", tmpdir,
            "--ro-bind", os.path.abspath(__file__), _RUNNER]
    if os.getenv("FRIDAY_BWRAP_UNSHARE_NET") == "1":
        args.append("--unshare-net")
    reserved = [Path(_RUNNER), Path(tmpdir), Path("/proc"), Path("/dev"), Path("/sys")]
    for name in (*_SYSTEM_DIRS, *_SYSTEM_FILES):
        path = Path(name)
        if name.startswith("/dev/") or not path.exists():
            continue
        reserved.append(path)
        if path.is_symlink() and path.parent == Path("/"):
            args.extend(["--symlink", os.readlink(path), name])
        else:
            args.extend(["--ro-bind", name, name])

    mounts = {}
    for fd in (workspace_fd, *grants):
        kind = "workspace" if fd == workspace_fd else grants[fd][1]
        path = Path(os.readlink(f"/proc/self/fd/{fd}"))
        info = os.fstat(fd)
        if not path.is_absolute() or not os.path.samestat(info, path.lstat()):
            raise ValueError("Mount changed before launch.")
        if fd != workspace_fd and str(path) != grants[fd][0]:
            raise ValueError("External path changed before launch.")
        if any(p.is_relative_to(path) or path.is_relative_to(p) for p in reserved):
            raise ValueError(f"Mount overlaps the sandbox runtime: {path}")
        mounts[path] = (fd, kind, info.st_dev, info.st_ino)

    # Never create a destination inside a user-controlled mount. Reads already
    # covered by a parent are verified again inside the namespace.
    mounted = {}
    manifest = []
    for path in sorted(mounts):
        fd, kind, dev, ino = mounts[path]
        manifest.append((str(path), kind, dev, ino))
        parent = next((p for p in mounted if path.is_relative_to(p)), None)
        if parent:
            if kind in ("workspace", "write") or mounted[parent] in ("workspace", "write"):
                raise ValueError("Overlapping workspace or writable grants.")
            continue
        mounted[path] = kind
        writable = mode == "workspace-write" and kind in ("workspace", "write")
        args.extend(["--bind-fd" if writable else "--ro-bind-fd", str(fd), str(path)])
    # Recreate only missing links in the empty root, after all FD mounts.
    # A link must never redirect creation into an existing mount or another link.
    occupied = [*reserved, *mounted]
    for name, value in sorted(links.items()):
        path = Path(name)
        if os.readlink(path) != value:
            raise ValueError(f"Link changed before launch: {path}")
        if any(path.is_relative_to(p) for p in occupied):
            continue
        if any(p.is_relative_to(path) for p in occupied):
            raise ValueError(f"Link overlaps a sandbox mount: {path}")
        args.extend(["--symlink", value, name])
        occupied.append(path)
    return [*args, "--remount-ro", "/", "--chdir", "/", "--",
            "/usr/bin/python3", "-ISB", _RUNNER, "inside", mode, json.dumps(manifest), command]


def _inside(mode, manifest, command):
    # No workspace imports before confinement. O_PATH descriptors are CLOEXEC.
    grants = {}
    for path, kind, dev, ino in json.loads(manifest):
        fd = os.open(path, os.O_PATH | os.O_NOFOLLOW)
        info = os.fstat(fd)
        if (info.st_dev, info.st_ino) != (dev, ino):
            raise ValueError(f"Mount identity changed: {path}")
        if kind == "workspace":
            workspace_fd = fd
            os.chdir(path)
        else:
            grants[fd] = (path, kind)
    confine(mode, workspace_fd, os.environ["TMPDIR"], grants, mounted=True)
    os.write(1, SHELL_READY)
    os.execv("/bin/bash", _bash(command))


def _bash(command):
    return ["/bin/bash", "--noprofile", "--norc", "-o", "pipefail", "-c", command]


def _probe(backend):
    # Exercise the same launcher, mounts, Landlock and seccomp as a real command.
    with tempfile.TemporaryDirectory(prefix="friday-probe-") as root:
        fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
        reader, writer = os.pipe()
        try:
            cmd = "touch probe && chmod 600 probe" if backend == "bubblewrap" else "printf ok > probe"
            result = subprocess.run(
                [sys.executable, "-I", os.path.abspath(__file__), "workspace-write", backend, str(fd), cmd],
                env={"PATH": os.defpath, "LC_ALL": "C.UTF-8"}, pass_fds=(fd,), stdin=reader,
                capture_output=True, text=True, timeout=5)
            if result.returncode or not (Path(root) / "probe").exists():
                raise ValueError(result.stderr.strip() or f"{backend} probe failed")
        finally:
            os.close(fd)
            os.close(reader)
            os.close(writer)


def select_sandbox(requested):
    if requested == "none":
        return "none", ""
    if requested not in SANDBOXES:
        raise ValueError(f"Unknown sandbox: {requested}")
    errors = []
    for backend in (("bubblewrap", "landlock") if requested == "auto" else (requested,)):
        try:
            _probe(backend)
            return backend, "; ".join(errors)
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            errors.append(f"{backend}: {exc}")
    raise ValueError("SANDBOX_UNAVAILABLE: " + "; ".join(errors))


class _PathRule(ctypes.Structure):
    _layout_ = "ms"  # The kernel declares this structure packed.
    _pack_ = 1
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]


class _Filter(ctypes.Structure):
    _fields_ = [("code", ctypes.c_ushort), ("if_true", ctypes.c_ubyte),
                ("if_false", ctypes.c_ubyte), ("value", ctypes.c_uint32)]


class _FilterProgram(ctypes.Structure):
    _fields_ = [("length", ctypes.c_ushort), ("instructions", ctypes.POINTER(_Filter))]


def _checked(result):
    if result == -1:
        errno = ctypes.get_errno()
        raise OSError(errno, os.strerror(errno))
    return result


def _deny_metadata_writes(libc, architecture, *, allow_metadata):
    # Landlock does not mediate chmod, ownership, timestamps or extended attributes.
    if architecture == "x86_64":
        numbers = (90, 91, 92, 93, 94, 132, 188, 189, 190, 197, 198, 199, 235, 260, 261, 268, 280)
    else:
        numbers = (5, 6, 7, 14, 15, 16, 52, 53, 54, 55, 88)
    if allow_metadata:
        # Only chmod and timestamp operations. Keep ownership and xattrs blocked.
        metadata = {90, 91, 132, 235, 261, 268, 280} if architecture == "x86_64" else {52, 53, 88}
        numbers = tuple(n for n in numbers if n not in metadata)
    else:
        numbers += (452,)  # fchmodat2
    numbers += (425, 463, 466)  # io_uring_setup, setxattrat, removexattrat
    load, equal, mask, return_value = 0x20, 0x15, 0x54, 0x06
    deny = (return_value, 0, 0, 0x00050000 | errno.EPERM)
    instructions = [(load, 0, 0, 4), (equal, 1, 0, _AUDIT_ARCH[architecture]), deny,
                    (load, 0, 0, 0), (mask, 0, 0, ~0x40000000 & 0xFFFFFFFF)]
    for number in numbers:
        instructions.extend(((equal, 0, 1, number), deny))
    instructions.append((return_value, 0, 0, 0x7FFF0000))
    filters = (_Filter * len(instructions))(*(_Filter(*row) for row in instructions))
    program = _FilterProgram(len(filters), filters)
    _checked(libc.prctl(22, 2, ctypes.byref(program), 0, 0))  # PR_SET_SECCOMP, SECCOMP_MODE_FILTER


def confine(mode: str, workspace_fd: int, tmpdir: str, grants, *, mounted=False) -> None:
    """Apply filesystem rules before exec so every descendant inherits them."""
    architecture = platform.machine()
    if sys.platform != "linux" or architecture not in _AUDIT_ARCH:
        raise ValueError("Landlock is unavailable on this platform.")
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    abi = _checked(libc.syscall(_CREATE, 0, 0, 1))
    if abi < 3:
        raise ValueError("Landlock ABI 3 or later is required to restrict truncation.")
    # PR_SET_NO_NEW_PRIVS also prevents gaining privilege through a setuid executable.
    _checked(libc.prctl(38, 1, 0, 0, 0))
    rights = _READ_RIGHTS | _WRITE_RIGHTS | (_IOCTL_DEV if abi >= 5 else 0)
    rules = ctypes.c_uint64(rights)
    rules_fd = _checked(libc.syscall(_CREATE, ctypes.byref(rules), ctypes.sizeof(rules), 0))
    try:
        def allow(fd, access):
            rule = _PathRule(access, fd)
            _checked(libc.syscall(_ADD, rules_fd, 1, ctypes.byref(rule), 0))

        workspace_write = mode == "workspace-write"
        write = _WRITE_RIGHTS & ~((1 << 6) | (1 << 11)) if workspace_write else 0
        allow(workspace_fd, _READ_RIGHTS | write)
        for fd, (_, kind) in grants.items():
            rights = _READ_FILE
            if kind == "write":
                rights |= _READ_DIR | write
            elif kind == "execute":
                rights |= _EXECUTE
            elif stat.S_ISDIR(os.fstat(fd).st_mode):
                rights |= _READ_DIR
            allow(fd, rights)
        # CPU math libraries need topology, not the process tree or environment.
        cpu_info = ("/proc/cpuinfo",) if mounted else ()
        for path in (*_SYSTEM_DIRS, *_SYSTEM_FILES, *cpu_info, tmpdir):
            try:
                fd = os.open(path, os.O_PATH)
            except FileNotFoundError:
                if path == tmpdir:
                    raise
                continue
            try:
                if stat.S_ISDIR(os.fstat(fd).st_mode):
                    access = _READ_RIGHTS | (write if path == tmpdir else 0)
                else:
                    access = _READ_FILE
                    if path == "/dev/null":
                        access |= _WRITE_FILE
                allow(fd, access)
            finally:
                os.close(fd)
        _checked(libc.syscall(_RESTRICT, rules_fd, 0))
    finally:
        os.close(rules_fd)
    _deny_metadata_writes(libc, architecture, allow_metadata=mounted and workspace_write)


def _children():
    # A Linux subreaper adopts descendants that outlive their immediate parent.
    return [int(pid) for pid in Path("/proc/thread-self/children").read_text().split()]


def _reap_tree(child):
    # Keep the shell leader waitable until the group signal has been sent.
    try:
        os.killpg(child.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    while pids := _children():
        for pid in pids:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            _, status = os.waitpid(pid, 0)
            if pid == child.pid:
                child.returncode = os.waitstatus_to_exitcode(status)


def supervise(mode, sandbox, workspace, command, grants_json="{}", links_json="{}"):
    mode = normalize_mode(mode)
    backend = effective_sandbox(mode, sandbox)
    linux = sys.platform == "linux"
    if not linux and backend == "landlock":
        raise ValueError("Landlock confinement requires Linux.")
    if linux:
        libc = ctypes.CDLL(None, use_errno=True)
        _checked(libc.prctl(36, 1, 0, 0, 0))  # PR_SET_CHILD_SUBREAPER
    grants = {int(fd): entry for fd, entry in json.loads(grants_json).items()}
    workspace_fd = int(workspace)
    os.fchdir(workspace_fd)
    if select.select([0], [], [], 0)[0]:
        return 1

    # Create outside the workspace so a concurrent shell cannot use or replace
    # this directory by gaining write access to the workspace.
    with tempfile.TemporaryDirectory(prefix="friday-shell-", dir="/tmp") as tmpdir:
        def prepare_shell():
            # This launcher is a single-threaded process. All restrictions precede exec.
            if backend == "landlock":
                confine(mode, workspace_fd, tmpdir, grants)
            for fd in (workspace_fd, *grants):
                os.close(fd)
            os.write(1, SHELL_READY)

        paths = [os.environ["PATH"] if mode == "full-access" else os.defpath]
        paths.extend(dict.fromkeys(str(Path(p).parent) for p, kind in grants.values() if kind == "execute"))
        env = {"PATH": os.pathsep.join(paths), "LC_ALL": "C.UTF-8", "TMPDIR": tmpdir,
               "TMP": tmpdir, "TEMP": tmpdir, "GIT_OPTIONAL_LOCKS": "0"}
        env["HOME"] = os.path.expanduser("~")
        if mode != "full-access":
            # Keep user Git and XDG configuration out of restricted commands.
            env["GIT_CONFIG_GLOBAL"] = "/dev/null"
            env["XDG_CONFIG_HOME"] = os.path.join(tmpdir, "config")
            env["UV_CACHE_DIR"] = os.path.join(tmpdir, "uv-cache")
        if backend == "bubblewrap":
            args = _bubblewrap(workspace_fd, grants, mode, tmpdir, command, json.loads(links_json))
            env.update(UV_PYTHON_DOWNLOADS="never", UV_LINK_MODE="copy")
            if mode == "workspace-write":
                env["UV_CACHE_DIR"] = os.path.join(os.getcwd(), ".friday", "uv-cache")
        else:
            args = _bash(command)
        child = subprocess.Popen(
            args, preexec_fn=None if backend == "bubblewrap" else prepare_shell,
            env=env, stdin=subprocess.DEVNULL, start_new_session=True, pass_fds=(workspace_fd, *grants),
        )
        if linux:
            try:
                leader = os.pidfd_open(child.pid)
                try:
                    select.select([0, leader], [], [])
                finally:
                    os.close(leader)
            finally:
                _reap_tree(child)
        else:
            try:
                while child.poll() is None and not select.select([0], [], [], .05)[0]:
                    pass
            finally:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                child.wait()
        return child.returncode if child.returncode >= 0 else 128 + abs(child.returncode)


if __name__ == "__main__":
    try:
        if sys.argv[1] == "inside":
            _inside(*sys.argv[2:])
        sys.exit(supervise(*sys.argv[1:]))
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        sys.exit(f"Shell confinement unavailable: {exc}")
