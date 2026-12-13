"""Linux filesystem confinement and process-tree supervision for one shell.

Both restricted modes block explicit metadata-changing syscalls. Landlock cannot
scope these operations by path, so chmod, chown and timestamp preservation also
fail inside a writable workspace.
"""

import ctypes
import errno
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
    "/etc/ld.so.cache", "/etc/localtime", "/etc/nsswitch.conf", "/etc/passwd",
    "/etc/group", "/etc/hosts", "/etc/resolv.conf", "/dev/null", "/dev/urandom",
)


def normalize_mode(mode: str) -> PermissionMode:
    mode = mode.replace("_", "-") if isinstance(mode, str) else ""
    if mode not in MODES:
        raise ValueError("Expected read-only, workspace-write or full-access.")
    return cast(PermissionMode, mode)


def effective_sandbox(mode: PermissionMode, sandbox: str) -> str:
    if sandbox not in {"landlock", "none"}:
        raise ValueError("Expected landlock or none for the shell sandbox.")
    return sandbox if mode == "full-access" else "landlock"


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


def _deny_metadata_writes(libc, architecture):
    # Landlock does not mediate chmod, ownership, timestamps or extended attributes.
    if architecture == "x86_64":
        numbers = (90, 91, 92, 93, 94, 132, 188, 189, 190, 197, 198, 199, 235, 260, 261, 268, 280)
    else:
        numbers = (5, 6, 7, 14, 15, 16, 52, 53, 54, 55, 88)
    numbers += (425, 452, 463, 466)  # io_uring_setup, fchmodat2, setxattrat, removexattrat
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


def confine(mode: str, workspace_fd: int, tmpdir: str) -> None:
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
    if mode == "full-access":
        return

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
        for path in (*_SYSTEM_DIRS, *_SYSTEM_FILES, tmpdir):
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
                    if workspace_write and path == "/dev/null":
                        access |= _WRITE_FILE
                allow(fd, access)
            finally:
                os.close(fd)
        _checked(libc.syscall(_RESTRICT, rules_fd, 0))
    finally:
        os.close(rules_fd)
    _deny_metadata_writes(libc, architecture)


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


def supervise(mode, sandbox, workspace, command):
    mode = normalize_mode(mode)
    backend = effective_sandbox(mode, sandbox)
    linux = sys.platform == "linux"
    if not linux and backend == "landlock":
        raise ValueError("Landlock confinement requires Linux.")
    if linux:
        libc = ctypes.CDLL(None, use_errno=True)
        _checked(libc.prctl(36, 1, 0, 0, 0))  # PR_SET_CHILD_SUBREAPER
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
                confine(mode, workspace_fd, tmpdir)
            os.close(workspace_fd)

        child = subprocess.Popen(
            ["/bin/sh", "-c", command], preexec_fn=prepare_shell,
            env={"PATH": os.defpath, "LC_ALL": "C.UTF-8", "TMPDIR": tmpdir, "TMP": tmpdir, "TEMP": tmpdir},
            stdin=subprocess.DEVNULL, start_new_session=True, pass_fds=(workspace_fd,),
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
        sys.exit(supervise(*sys.argv[1:]))
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        sys.exit(f"Shell confinement unavailable: {exc}")
