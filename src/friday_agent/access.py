"""Session reads and one-command write grants. Discovery proposes paths; only the host can approve."""

from collections import deque
from dataclasses import dataclass
import io
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import stat
import tokenize

from .sandbox import _SYSTEM_DIRS, _SYSTEM_FILES


def external_path(root, value):
    if value == "~" or value.startswith("~/"):
        return Path(value).expanduser()
    return root / value


def _resolve(path, links):
    """Record the spellings a mounted shell must traverse, not additional grants."""
    target = path.resolve(strict=True)
    if links is None or target == path:
        return target

    # Follow relative targets from the containing directory, including links
    # in a target's parents. Never replace the canonical approval with an alias.
    pending = deque(path.absolute().parts[1:])
    current = Path("/")
    chain = {}
    hops = 0
    while pending:
        part = pending.popleft()
        if part.startswith("/"):  # Linux treats both / and // as the same root.
            current = Path("/")
            continue
        if part == "..":
            current = current.parent
            continue
        node = current / part
        if not node.is_symlink():
            current = node
            continue
        hops += 1
        if hops > 40:  # Linux path lookup limit
            raise OSError("Too many symbolic links")
        value = os.readlink(node)
        chain[str(node)] = value
        pending.extendleft(reversed(Path(value).parts))
    if current != target:
        raise OSError("Link changed during resolution")
    links.update(chain)
    return target


def _git_metadata(root, cwd, links):
    # Git searches ancestors. Never inspect a pointer outside the workspace.
    try:
        directory = cwd.resolve(strict=True)
        if not directory.is_relative_to(root):
            return
        while not (directory / ".git").exists():
            if directory == root:
                return
            directory = directory.parent
        # Inspect only the bounded pointer file, never follow it as a symlink.
        fd = os.open(directory / ".git", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                return
            line = os.read(fd, 4096).decode().strip()
        finally:
            os.close(fd)
        if not line.startswith("gitdir: "):
            return
        gitdir = _resolve(directory / line[8:], links)
    except (OSError, ValueError, RuntimeError):
        return
    if gitdir.parent.name == "worktrees" and gitdir.parent.parent.name == ".git":
        return gitdir.parent.parent
    return gitdir


_PYTHON_STDIN = re.compile(
    r"""[ \t]*(?:cd[ \t]+[\w./-]+[ \t]*&&[ \t]*)?(?:/usr/bin/)?python(?:3(?:\.\d+)?)?"""
    r"""[ \t]+(?:-[ \t]*)?<<[ \t]*(['"])(\w+)\1[ \t]*\n"""
)


def _discovery_text(command):
    """Keep literal paths, but don't propose Python division operators as root mounts."""
    header = _PYTHON_STDIN.match(command)
    if not header:
        return command
    end = re.compile(r"^" + re.escape(header[2]) + r"$", re.MULTILINE).search(command, header.end())
    if not end:
        return command
    body = command[header.end():end.start()]
    lines = body.split("\n")
    try:
        for token in tokenize.generate_tokens(io.StringIO(body).readline):
            if token.type == tokenize.OP and token.string in ("/", "//"):
                row, col = token.start
                line = lines[row - 1]
                lines[row - 1] = line[:col] + " " * len(token.string) + line[token.end[1]:]
    except (tokenize.TokenError, SyntaxError):
        return command
    return command[:header.end()] + "\n".join(lines) + command[end.start():]


def _shell_paths(root, command, links=None):
    """Suggest literal dependencies. Opaque commands can declare read_paths explicitly."""
    try:
        lexer = shlex.shlex(_discovery_text(command), posix=True, punctuation_chars="();<>|&\n")
        lexer.whitespace = " \t\r"
        lexer.whitespace_split = True
        words = list(lexer)
    except ValueError:
        return
    cwd = root
    group = []
    parents = []
    for token in [*words, ";"]:
        if not token or not all(char in ";&|()\n" for char in token):
            group.append(token)
            continue
        if group:
            yield from _command_paths(root, cwd, group, links)
            # Only follow literal directory changes in sequential commands.
            if group[0] == "cd" and token.strip() in ("", "&&", ";"):
                args = group[2:] if group[1:2] == ["--"] else group[1:]
                if len(args) == 1 and args[0] and not args[0].startswith("-"):
                    cwd = external_path(cwd, args[0])
            group = []
        for operator in token:
            if operator == "(":
                parents.append(cwd)
            elif operator == ")" and parents:
                cwd = parents.pop()


def _command_paths(root, cwd, words, links):
    for index, word in enumerate(words):
        if word not in ("git", "/usr/bin/git", "/bin/git"):
            continue
        git_cwd = cwd
        i = index + 1
        while i < len(words) and words[i].startswith("-C"):
            path = words[i][2:]
            if not path and i + 1 < len(words):
                i += 1
                path = words[i]
            git_cwd = git_cwd / path
            i += 1
        if metadata := _git_metadata(root, git_cwd, links):
            yield metadata, False
        break
    uv_run = "uv" in words and "run" in words[words.index("uv") + 1:]
    if uv_run:
        words.append(".venv/bin/python")

    start = True
    for position, word in enumerate(words):
        # uv selects its project interpreter, not Friday's own activated venv.
        if uv_run and position > words.index("run") and word in ("python", "python3"):
            continue
        if not word or word.startswith("-") or len(word) > 512 or "\0" in word:
            continue
        program = start or word in ("uv", "uvx", "git", "python", "python3")
        start = word in ("env", "command", "exec")
        if program and "/" not in word:
            # Restricted shells search the system PATH before approved host tools.
            # The launching virtualenv must not shadow that interpreter here.
            found = shutil.which(word, path=os.defpath) or shutil.which(word)
            if not found:
                continue
            path = Path(found)
        else:
            path = external_path(cwd, word)
        try:
            if not program and "/" not in word and not path.is_symlink():
                continue
            if program and path.parent.name == "bin" and (path.parent.parent / "pyvenv.cfg").is_file():
                python = path.parent / "python"
                if python != path:
                    words.append(str(python))
            target = _resolve(path, links)
        except (OSError, RuntimeError):
            continue
        if target.is_relative_to(root) or str(target) in _SYSTEM_FILES or any(
                target.is_relative_to(d) for d in _SYSTEM_DIRS):
            continue
        python = target.name.startswith("python") and target.parent.name == "bin"
        yield target, (program or python) and target.is_file() and os.access(target, os.X_OK)
        if python:
            yield target.parent.parent / "lib", False


@dataclass(frozen=True)
class ShellGrant:
    # Host-only, never serialized to the model, session ledger or session grants.
    writes: dict[Path, os.stat_result]
    links: dict[str, str]


class WorkspaceAccess:
    def __init__(self, root, data):
        self.root = root
        self.private = (data, (Path.home() / ".friday").resolve(), Path("/proc"), Path("/sys"), Path("/dev"))
        self.read = {}
        self.executables = {}

    def readable(self, path):
        return any(path == grant or (stat.S_ISDIR(info.st_mode) and path.is_relative_to(grant))
                   for grant, info in self.read.items())

    def _expire(self):
        for grants in (self.read, self.executables):
            for path, info in list(grants.items()):
                try:
                    if os.path.samestat(path.lstat(), info):
                        continue
                except OSError:
                    pass
                del grants[path]

    def _write_targets(self, args):
        paths = args["write_paths"]
        if not isinstance(paths, list) or not all(isinstance(p, str) and p for p in paths):
            raise ValueError("write_paths must be a list of existing external directories.")
        if not isinstance(args.get("justification"), str) or not args["justification"].strip():
            raise ValueError("Explain why this command needs write_paths in justification.")
        writes = {}
        protected = (*self.private, self.root, Path("/run"), Path("/etc"), Path("/usr"),
                     Path("/boot"), Path("/var"), Path("/root"))
        for name in paths:
            path = external_path(self.root, name)
            target = path.resolve(strict=True)
            if path != target or not target.is_dir():
                raise ValueError("Use a real absolute directory without symlinks or '..' for write_paths.")
            if any(target.is_relative_to(p) or p.is_relative_to(target) for p in protected):
                raise ValueError("Write grant overlaps workspace, private data or a protected system path.")
            if any(target.is_relative_to(p) or p.is_relative_to(target) for p in writes):
                raise ValueError("Write grants must be disjoint.")
            writes[target] = target.lstat()
        return writes

    async def authorize(self, name, args, confirm):
        self._expire()
        writes = {}
        links = {} if name == "run_shell" else None
        if name == "run_shell":
            if "write_paths" in args and args["write_paths"] != []:
                try:
                    writes = self._write_targets(args)
                except (ValueError, OSError, RuntimeError) as exc:
                    return False, f"INVALID_WRITE_GRANT: {exc}"
            paths = args.get("read_paths", [])
            if not isinstance(paths, list) or not all(isinstance(p, str) and p for p in paths):
                return False, "read_paths must be a list of paths."
            candidates = [(external_path(self.root, path), False) for path in paths]
            if isinstance(args.get("command"), str):
                candidates.extend(_shell_paths(self.root, args["command"], links))
        else:
            path = args.get("path", ".")
            if not isinstance(path, str) or not path:
                return True, ""
            candidates = [(external_path(self.root, path), False)]

        reads, programs = {}, {}
        for path, executable in candidates:
            try:
                target = _resolve(path, links)
                info = target.stat()
            except (OSError, RuntimeError):
                continue
            if target.is_relative_to(self.root) or any(target.is_relative_to(p) for p in writes):
                continue
            if any(target.is_relative_to(p) or p.is_relative_to(target) for p in self.private):
                return False, "External access cannot expose Friday data or system filesystems."
            if not stat.S_ISREG(info.st_mode) and not stat.S_ISDIR(info.st_mode):
                return False, "Only regular files and directories can be approved."
            if executable:
                if target not in self.executables:
                    programs[target] = info
            elif not self.readable(target):
                reads[target] = info
        if any(path != grant and (path.is_relative_to(grant) or grant.is_relative_to(path))
               for path in writes for grant in (*self.read, *self.executables, *reads, *programs)):
            return False, "INVALID_WRITE_GRANT: Use disjoint read and write roots."
        if writes:
            lines = ["Write directory tree ONCE: " + json.dumps(str(p), ensure_ascii=False) for p in writes]
            lines.append("Request: " + json.dumps(args, ensure_ascii=False))
            allowed, _ = await confirm(name, "\n".join(lines),
                                       "Allow this command only to read, modify and delete files in these directories?")
            if not allowed:
                return False, "WRITE_GRANT_DENIED: Command did not run. Do not retry without user input."
        grant = ShellGrant(writes, links) if writes or links else ""
        if not reads and not programs:
            return True, grant
        lines = []
        for target, info in reads.items():
            scope = "Read directory tree" if stat.S_ISDIR(info.st_mode) else "Read file"
            lines.append(f"{scope}: {json.dumps(str(target), ensure_ascii=False)}")
        for target in programs:
            lines.append("Read and execute: " + json.dumps(str(target), ensure_ascii=False))
        lines.append("Request: " + json.dumps(args, ensure_ascii=False))
        allowed, _ = await confirm(name, "\n".join(lines),
                                   "Allow external access for this session until exit? No external writes.")
        if not allowed:
            return False, "External access denied. Do not retry without permission."
        self.read.update(reads)
        self.executables.update(programs)
        self._expire()
        if not (reads.keys() <= self.read.keys() and programs.keys() <= self.executables.keys()):
            return False, "An external target changed during approval."
        return True, grant
