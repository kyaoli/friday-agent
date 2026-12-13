"""Workspace I/O and tool dispatch for a Friday session."""

import asyncio
from copy import deepcopy
from contextlib import ExitStack, asynccontextmanager, contextmanager
import itertools
import json
import os
from pathlib import Path
import stat
import sys
from threading import Lock
import uuid
from weakref import WeakValueDictionary

from .access import external_path
from .mcp_client import connect_servers
from .policy import is_credential_path
from .sandbox import SHELL_READY, effective_sandbox, normalize_mode

LIMIT = 64 * 1024
RANGED_FILE_LIMIT = 8 * 1024 * 1024
SHELL_LIMIT = 8 * 1024 * 1024
DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
FILE_FLAGS = os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW


# All file tools in this process share the lock for a destination. Shell
# commands and external editors do not participate in this protocol.
_path_locks = WeakValueDictionary()
_registry_lock = Lock()


def _path_lock(path):
    with _registry_lock:
        return _path_locks.setdefault(path, Lock())


def _version(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _tool(name, description, properties, required):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties,
                           "required": required, "additionalProperties": False},
        },
    }


PATH = {"type": "string", "description": "Workspace-relative path. External reads require approval; writes stay in the workspace."}
SCHEMAS = [
    _tool("read_file", "Read UTF-8 text. Prefer focused 1-based inclusive line ranges for large files. "
          "Whole files or returned ranges: up to 64 KiB; ranged source files: up to 8 MiB.",
          {"path": PATH, "start_line": {"type": "integer", "minimum": 1},
           "end_line": {"type": "integer", "minimum": 1}}, ["path"]),
    _tool("write_file", "Create or replace a UTF-8 file, creating parent directories. "
          "Read existing files first with read_file; re-read and merge on WRITE_CONFLICT.",
          {"path": PATH, "content": {"type": "string"}}, ["path", "content"]),
    _tool("list_dir", "List names in one directory (default .).", {"path": PATH}, []),
    _tool("compare_paths", "Compare two workspace files or directory trees by bytes, baseline to target. "
          "Returns relative file paths grouped by change. Ignores metadata and empty directories. "
          "No links or credentials. Each side: up to 2048 entries and 8 MiB.",
          {"baseline": {"type": "string"}, "target": {"type": "string"}}, ["baseline", "target"]),
    _tool("run_shell", "Run Bash with pipefail in the workspace. Large results use read_spill. Limit: 8 MiB. "
          "Restricted shells block chmod and timestamp updates even in the workspace. If package installation "
          "fails on those operations, report the blocker and give the user the command instead of retrying. "
          "Sandbox restrictions can hide files. Verify access before claiming a path is missing or a worktree is broken.",
          {"command": {"type": "string", "maxLength": 16384},
           "read_paths": {"type": "array", "items": {"type": "string"},
                          "description": "Request approval before execution for external files or directories needed by the command."},
           "timeout_seconds": {"type": "number", "minimum": 0.05, "maximum": 30}}, ["command"]),
]


async def join_cleanup(task):
    """Delay repeated cancellation until cleanup settles, preserving any cleanup error."""
    cancelled = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            cancelled = True
    task.result()
    if cancelled:
        raise asyncio.CancelledError


async def _close_supervisor(spawn):
    process = await spawn
    # The kernel closes this pipe for us if the worker receives SIGKILL.
    process.stdin.close()
    while await process.stdout.read(8192):
        pass
    await process.wait()


async def _supervised(command, directory, timeout_seconds, mode, sandbox, grants, links):
    supervisor = Path(__file__).with_name("sandbox.py")
    path = os.getenv("PATH", os.defpath) if mode == "full-access" else os.defpath
    env = {"PATH": path, "LC_ALL": "C.UTF-8"}
    if sandbox == "bubblewrap" and os.getenv("FRIDAY_BWRAP_UNSHARE_NET") == "1":
        env["FRIDAY_BWRAP_UNSHARE_NET"] = "1"
    spawn = asyncio.create_task(asyncio.create_subprocess_exec(
        sys.executable, "-I", str(supervisor), mode, sandbox, str(directory), command, json.dumps(grants),
        json.dumps(links),
        env=env,
        pass_fds=(directory, *grants), start_new_session=True, stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
    ))
    try:
        async with asyncio.timeout(timeout_seconds):
            process = await asyncio.shield(spawn)
            output = bytearray()
            while block := await process.stdout.read(8192):
                output.extend(block)
                if len(output) > SHELL_LIMIT + len(SHELL_READY):
                    prefix = output.removeprefix(SHELL_READY)[:SHELL_LIMIT].decode("utf-8", errors="replace")
                    raise ValueError("Shell stopped after 8 MiB; partial output only. "
                                     "Workspace changes may persist.\n" + prefix)
            code = await process.wait()
    finally:
        # The supervisor owns the process tree and also sees EOF on worker exit.
        cleanup = asyncio.create_task(_close_supervisor(spawn))
        await join_cleanup(cleanup)
    setup = not output.startswith(SHELL_READY)
    result = output.removeprefix(SHELL_READY).decode("utf-8", errors="replace")
    if code or setup:
        kind = "SANDBOX_START_FAILED" if setup else "COMMAND_FAILED"
        details = {"kind": kind, "backend": sandbox, "detail": f"exit {code}: {result}"}
        if not setup and any(msg in result.lower() for msg in (
                "permission denied", "operation not permitted", "read-only file system")):
            details["hint"] = "Possible permission denial. Check access before retrying; changes may persist."
        if not setup and mode != "full-access" and "fatal: not a git repository" in result:
            details["hint"] = (
                "Git may lack sandbox read access. This does not prove the repository is missing. "
                "Check the .git pointer; for an external worktree, request the common .git directory "
                "(parent of worktrees/) via read_paths before retrying a read-only check."
            )
        raise ValueError(json.dumps(details, ensure_ascii=False))
    return result


@contextmanager
def open_directory(path: Path, *, create=False):
    fd = os.open("/", DIR_FLAGS)
    try:
        for part in path.absolute().parts[1:]:
            if part == "..":
                raise ValueError("directory cannot contain '..'")
            try:
                child = os.open(part, DIR_FLAGS, dir_fd=fd)
            except FileNotFoundError:
                if not create:
                    raise
                try:
                    os.mkdir(part, mode=0o700, dir_fd=fd)
                except FileExistsError:
                    pass
                child = os.open(part, DIR_FLAGS, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


class WorkspaceTools:
    schemas = SCHEMAS

    def __init__(self, root: Path, *, mode="workspace-write", sandbox="landlock", create=True, access=None):
        self.mode = normalize_mode(mode)
        self._versions = {}
        self.access = None if self.mode == "full-access" else access
        self.sandbox = effective_sandbox(self.mode, sandbox)
        long_shell = self.mode == "full-access" or (self.sandbox == "bubblewrap" and self.mode == "workspace-write")
        self.shell_limit = 300 if long_shell else 30
        self.shell_default = 120 if long_shell else 10
        self.schemas = deepcopy(SCHEMAS)
        shell = next(t["function"] for t in self.schemas if t["function"]["name"] == "run_shell")
        props = shell["parameters"]["properties"]
        props["timeout_seconds"]["maximum"] = self.shell_limit
        if self.sandbox == "bubblewrap" or self.mode == "full-access":
            shell["description"] = (
                "Run Bash with pipefail. Use foreground commands; background jobs end with the shell. "
                "Large results use read_spill. Limit: 8 MiB. Verify access before inferring missing files."
            )
        shell["description"] += (
            " Inspect file types before traversing. Use compare_paths to cross-check file changes. "
            "Preserve exit codes and use the requested tools for required checks. Verify each deliverable "
            "against the request before reporting completion, not just a successful exit."
        )
        if long_shell:
            shell["description"] += " For installs like uv sync use timeout_seconds=300."
        if self.mode == "full-access":
            del props["read_paths"]
            for schema in self.schemas:
                path = schema["function"]["parameters"]["properties"].get("path")
                if path:
                    path["description"] = "Absolute, home-relative or workspace-relative path."
        if self.mode == "workspace-write" and access:
            props["write_paths"] = {
                "type": "array", "items": {"type": "string"},
                "description": "Request one-command write access to existing external directories. "
                               "Use absolute real paths and supply justification. Never needed inside the workspace.",
            }
            props["justification"] = {"type": "string", "description": "Why these directories must be writable."}
        self.root = Path("/", *Path(root).absolute().parts[1:])
        if self.mode != "full-access" and any(
            self.root.is_relative_to(system) or system.is_relative_to(self.root)
            for system in map(Path, ("/proc", "/sys", "/dev"))
        ):
            raise ValueError("A restricted workspace cannot contain or overlap a system filesystem.")
        with self._directory((), create=create):
            pass

    @staticmethod
    def _parts(path):
        if not isinstance(path, str) or not path or "\0" in path:
            raise ValueError("expected a non-empty relative path")
        value = Path(path)
        if value.is_absolute() or ".." in value.parts:
            raise ValueError("path must stay in the workspace")
        return value.parts

    def _directory(self, parts, create=False):
        return open_directory(self.root.joinpath(*parts), create=create)

    def _host_path(self, path):
        if not isinstance(path, str) or not path or "\0" in path:
            raise ValueError("expected a non-empty path")
        return external_path(self.root, path).resolve()

    def _read_path(self, path):
        if self.mode == "full-access":
            return self._host_path(path)
        if self.access and self.access.read and isinstance(path, str) and path:
            target = external_path(self.root, path).resolve(strict=True)
            if self.access.readable(target):
                return target
        return self.root.joinpath(*self._parts(path))

    @contextmanager
    def _input(self, path, limit):
        source = self._read_path(path)
        if source == self.root:
            raise ValueError("expected a file path")
        with _path_lock(source):
            try:
                with open_directory(source.parent) as parent:
                    fd = os.open(source.name, FILE_FLAGS, dir_fd=parent)
            except FileNotFoundError:
                self._versions[source] = None
                raise
            with os.fdopen(fd, "rb") as file:
                info = os.fstat(fd)
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > limit:
                    raise ValueError(f"expected a single-link regular file of at most {limit // 1024} KiB")
                yield file
                self._versions[source] = _version(info)

    def read_file(self, path, start_line=None, end_line=None):
        for line in (start_line, end_line):
            if line is not None and (type(line) is not int or line < 1):
                raise ValueError("line numbers must be positive integers")
        if start_line and end_line and end_line < start_line:
            raise ValueError("end_line must be at least start_line")
        ranged = start_line is not None or end_line is not None
        limit = RANGED_FILE_LIMIT if ranged else LIMIT
        with self._input(path, limit) as file:
            if not ranged:
                data = file.read(LIMIT + 1)
            else:
                data = bytearray()
                remaining = limit
                number = 0
                while end_line is None or number < end_line:
                    raw = file.readline(remaining + 1)
                    if not raw:
                        break
                    remaining -= len(raw)
                    if remaining < 0:
                        raise ValueError("file exceeds range scan limit")
                    number += 1
                    if number >= (start_line or 1):
                        data.extend(raw)
                        if len(data) > LIMIT:
                            break
            if len(data) > LIMIT:
                raise ValueError("result exceeds 64 KiB; request fewer lines")
            return data.decode("utf-8")

    def write_file(self, path, content):
        if self.mode == "read-only":
            raise ValueError("This workspace is read-only.")
        if not isinstance(content, str):
            raise ValueError("content must be text")
        data = content.encode("utf-8")
        if len(data) > LIMIT:
            raise ValueError("file exceeds 64 KiB")
        if self.mode == "full-access":
            destination = self._host_path(path)
        else:
            destination = self.root.joinpath(*self._parts(path))
        if destination == self.root or not destination.name:
            raise ValueError("expected a file path")
        with _path_lock(destination), open_directory(destination.parent, create=True) as parent:
            try:
                info = os.stat(destination.name, dir_fd=parent, follow_symlinks=False)
            except FileNotFoundError:
                current = None
            else:
                if not stat.S_ISREG(info.st_mode):
                    raise ValueError("destination must be a regular file")
                current = _version(info)
            if destination in self._versions and current != self._versions[destination]:
                raise ValueError(f"WRITE_CONFLICT: {path} changed. Re-read it and merge before writing.")
            temp = f".write-{uuid.uuid4().hex}"
            fd = os.open(temp, os.O_WRONLY | os.O_EXCL | os.O_CREAT, 0o600, dir_fd=parent)
            try:
                with os.fdopen(fd, "wb") as stream:
                    stream.write(data)
                    stream.flush()
                    os.fsync(stream.fileno())
                    os.replace(temp, destination.name, src_dir_fd=parent, dst_dir_fd=parent)
                    self._versions[destination] = _version(os.fstat(fd))
            finally:
                try:
                    os.unlink(temp, dir_fd=parent)
                except FileNotFoundError:
                    pass
        return f"Wrote {len(data)} bytes to {path}"

    def list_dir(self, path="."):
        with open_directory(self._read_path(path)) as directory, os.scandir(directory) as entries:
            names = [entry.name for entry in itertools.islice(entries, 2049)]
        result = json.dumps(sorted(names), ensure_ascii=False)
        if len(names) > 2048 or len(result.encode()) > LIMIT:
            raise ValueError("directory listing exceeds the output limit")
        return result

    def _file_snapshot(self, path):
        # Never resolve through grants or symlinks, even for a full-access shell.
        parts = self._parts(path)
        files = {}
        left = RANGED_FILE_LIMIT
        entries = 0

        def visit(parent, name, relative):
            nonlocal left, entries
            if is_credential_path(str(Path(path) / relative)):
                raise ValueError("credential paths cannot be compared")
            info = os.stat(name, dir_fd=parent, follow_symlinks=False)
            if stat.S_ISDIR(info.st_mode):
                fd = os.open(name, DIR_FLAGS, dir_fd=parent)
                try:
                    with os.scandir(fd) as children:
                        for child in children:
                            entries += 1
                            if entries > 2048:
                                raise ValueError("comparison exceeds 2048 entries")
                            visit(fd, child.name, relative / child.name)
                    after = os.fstat(fd)
                finally:
                    os.close(fd)
            elif stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                if info.st_size > left:
                    raise ValueError("comparison exceeds 8 MiB")
                with os.fdopen(os.open(name, FILE_FLAGS, dir_fd=parent), "rb") as source:
                    if _version(os.fstat(source.fileno())) != _version(info):
                        raise ValueError("file changed during comparison")
                    data = source.read(info.st_size + 1)
                    after = os.fstat(source.fileno())
                if len(data) != info.st_size:
                    raise ValueError("incomplete file read")
                left -= len(data)
                files[str(relative)] = data
            else:
                raise ValueError("comparison requires directories or single-link regular files")
            if _version(info) != _version(after):
                raise ValueError("path changed during comparison")

        with self._directory(parts[:-1]) as parent:
            visit(parent, parts[-1] if parts else ".", Path("."))
        return files

    def compare_paths(self, baseline, target):
        old = self._file_snapshot(baseline)
        new = self._file_snapshot(target)
        if ("." in old) != ("." in new):
            raise ValueError("compare two files or two directories")
        groups = {"added": sorted(new.keys() - old.keys()), "removed": sorted(old.keys() - new.keys()),
                  "changed": [], "unchanged": []}
        for path in sorted(old.keys() & new.keys()):
            groups["unchanged" if old[path] == new[path] else "changed"].append(path)
        result = json.dumps({"baseline": baseline, "target": target, **groups}, ensure_ascii=False)
        if len(result.encode()) > LIMIT:
            raise ValueError("comparison output exceeds 64 KiB; compare smaller subtrees")
        return result

    async def run_shell(self, command, timeout_seconds=10, *, grant=None):
        if not isinstance(command, str) or not command.strip() or len(command) > 16384 or "\0" in command:
            raise ValueError("expected a command of up to 16384 characters")
        if type(timeout_seconds) not in (float, int) or not 0.05 <= timeout_seconds <= self.shell_limit:
            raise ValueError(f"timeout_seconds must be between 0.05 and {self.shell_limit}")
        with self._directory(()) as directory, ExitStack() as stack:
            # Pin every external target without following replacement symlinks.
            grants = {}
            targets = self.access.read | self.access.executables if self.access else {}
            writes = grant.writes if grant else {}
            if writes and self.mode != "workspace-write":
                raise ValueError("External writes require workspace-write mode.")
            for path, info in (targets | writes).items():
                with open_directory(path.parent) as parent:
                    fd = os.open(path.name, os.O_PATH | os.O_NOFOLLOW, dir_fd=parent)
                stack.callback(os.close, fd)
                executable = path in self.access.executables
                if not os.path.samestat(os.fstat(fd), info):
                    raise ValueError("External target changed; request approval again.")
                kind = "write" if path in writes else "execute" if executable else "read"
                grants[fd] = (str(path), kind)
            links = grant.links if grant and self.sandbox == "bubblewrap" else {}
            return await _supervised(command, directory, timeout_seconds, self.mode, self.sandbox, grants, links)

    async def execute(self, name: str, arguments: str, *, grant=None) -> tuple[str, str]:
        try:
            params = json.loads(arguments)
            if not isinstance(params, dict):
                raise ValueError("arguments must be a JSON object")
            if name == "run_shell":
                params.pop("read_paths", None)  # Host policy has already reviewed these paths.
                requested = params.pop("write_paths", [])
                params.pop("justification", None)
                if requested and not (grant and grant.writes) and self.mode != "full-access":
                    return "denied", "WRITE_GRANT_REQUIRED: Command did not run."
                params.setdefault("timeout_seconds", self.shell_default)
                return "completed", await self.run_shell(**params, grant=grant)
            if name not in {"read_file", "write_file", "list_dir", "compare_paths"}:
                raise ValueError("unknown tool")
            return "completed", getattr(self, name)(**params)
        except TimeoutError:
            return "timeout", "Command exceeded its timeout. Workspace changes may persist; outcome unknown."
        except (ValueError, TypeError, OSError, RecursionError) as exc:
            return "error", str(exc)


_EXTERNAL_READS = frozenset({"read_file", "list_dir", "read_spill", "load_skill"})
_LOCAL_RISKS = {name: "read_only" for name in _EXTERNAL_READS | {"session_search", "read_session"}}
_LOCAL_RISKS.update(compare_paths="read_only", write_file="workspace_write", spawn_subagent="delegation", send_message="delegation",
                    wait_agent="delegation", list_agents="delegation", interrupt_agent="delegation",
                    close_agent="delegation")
_HISTORY_ARGUMENTS = {
    "session_search": ("query", "limit"),
    "read_session": ("session_label", "start_turn", "end_turn"),
}


def validate_workspace(root, data, mode, sid=None):
    if mode == "full-access":
        return
    if data.is_relative_to(root) or any(
        root.is_relative_to(data / private) for private in ("spills", "skills", "sessions.sqlite3.locks")
    ):
        raise ValueError(
            f"A restricted workspace cannot expose Friday's private data directory ({data}). "
            f"Choose a separate workspace or move the data outside {root} and update FRIDAY_DATA_DIR."
        )
    legacy = data / "workspaces"
    if root.is_relative_to(legacy) and (sid is None or root != legacy / sid):
        raise ValueError("A restricted workspace cannot expose another session's workspace.")


class AgentTools:
    def __init__(self, workspace: WorkspaceTools | Path, *, runtime=None, sid=None,
                 worker=None, memory_qa=False, question_date=None, history_cutoff=None, mode=None, sandbox=None):
        from .skills import SkillLibrary

        if not isinstance(workspace, WorkspaceTools):
            workspace = WorkspaceTools(workspace, mode=mode or "workspace-write", sandbox=sandbox or "landlock")
        elif mode is not None or sandbox is not None:
            workspace = WorkspaceTools(workspace.root, mode=mode or workspace.mode,
                                       sandbox=sandbox or workspace.sandbox, create=False, access=workspace.access)
        if runtime is not None:
            validate_workspace(workspace.root, runtime.root, workspace.mode, sid)
        self.workspace = workspace
        self.runtime = runtime
        self.sid = sid
        self.question_date = question_date
        self.history_cutoff = history_cutoff
        external = runtime is not None and runtime.store.memory_mode(sid) == "read_only"
        self.allowed = None
        if external and not worker:
            self.allowed = _EXTERNAL_READS
        elif memory_qa:
            self.allowed = frozenset({"session_search", "read_session"})
        skill_roots = [runtime.root / "skills"] if runtime is not None else []
        self.skills = SkillLibrary(extra_roots=[*skill_roots, workspace.root / ".friday" / "skills"])
        self._remote = {}
        self.mcp_risks: dict[str, str] = {}
        self.skill_catalog = self.skills.catalog
        self._local_schemas = [
            *workspace.schemas,
            _tool("load_skill", "Read the full SKILL.md for a matching task. For requested workspace installs, "
                  "use .friday/skills/<name>/SKILL.md or .friday/skills/@<owner>/<name>/SKILL.md, "
                  "not ./skills or the private data directory. Check YAML name and description. "
                  "The catalog refreshes next turn. Available skills:\n"
                  + self.skill_catalog, {"name": {"type": "string", "enum": list(self.skills.metadata)}},
                  ["name"]),
        ]
        if runtime is not None:
            from .delegation.tools import SCHEMAS
            from .memory import MEMORY_SCHEMAS
            from .spill import READ_SPILL_SCHEMA

            self._local_schemas.extend([READ_SPILL_SCHEMA, *MEMORY_SCHEMAS])
            self._local_schemas.extend(schema for schema in SCHEMAS if not worker
                                       or worker.depth < runtime.agents.depth
                                       or schema["function"]["name"] not in {
                                           "spawn_subagent", "interrupt_agent", "close_agent"})
        if workspace.mode == "read-only":
            self._local_schemas = [schema for schema in self._local_schemas
                                   if schema["function"]["name"] != "write_file"]
        if self.allowed is not None:
            self._local_schemas = [schema for schema in self._local_schemas
                                   if schema["function"]["name"] in self.allowed]
        self.schemas = self._local_schemas
        self._local_names = {schema["function"]["name"] for schema in self.schemas}

    def risk(self, name):
        if name in self._local_names:
            return _LOCAL_RISKS.get(name, "approval")
        return self.mcp_risks.get(name, "blocked")

    @asynccontextmanager
    async def connected(self):
        path = os.getenv("FRIDAY_MCP_CONFIG") if self.allowed is None else None
        async with connect_servers(Path(path) if path else None) as (connections, records):
            schemas = list(self._local_schemas)
            try:
                for conn in connections:
                    for name, tool in conn.tools.items():
                        risk = conn.risk(tool)
                        if self.workspace.mode == "read-only" and risk != "read_only":
                            continue
                        self._remote[name] = (conn, tool)
                        self.mcp_risks[name] = risk
                        schemas.append({"type": "function", "function": {
                            "name": name, "description": tool.description or tool.name,
                            "parameters": tool.inputSchema,
                        }})
                self.schemas = schemas
                yield records
            finally:
                self._remote.clear()
                self.mcp_risks.clear()
                self.schemas = self._local_schemas

    def declaration_metadata(self, name, *, sid, turn, step, call_id):
        if self.runtime is not None and name == "spawn_subagent" and self.risk(name) != "blocked":
            from .delegation import child_session_id

            return {"child_session_id": child_session_id(sid, turn, step, call_id)}
        return {}

    async def execute_call(self, name, arguments, *, call, turn, step):
        if self.risk(name) == "blocked":
            return "error", "Tool is outside this session's permissions."
        if name == "run_shell":
            return await self.workspace.execute(name, arguments, grant=call.get("shell_grant"))
        if self.risk(name) != "delegation":
            return await self.execute(name, arguments)
        try:
            params = json.loads(arguments)
            if not isinstance(params, dict):
                raise ValueError
        except (ValueError, TypeError, RecursionError):
            return "error", "Tool arguments must be a JSON object."
        try:
            result = await turn.team.execute(turn.agent, name, params, turn, step, call)
            return "completed", result
        except ValueError as exc:
            return "error", str(exc)

    async def execute(self, name: str, arguments: str) -> tuple[str, str]:
        if self.risk(name) == "blocked":
            return "error", "Tool is outside this session's permissions."
        if name not in {"load_skill", "read_spill", *_HISTORY_ARGUMENTS} and not name.startswith("mcp__"):
            return await self.workspace.execute(name, arguments)
        try:
            params = json.loads(arguments)
            if not isinstance(params, dict):
                raise ValueError
        except (ValueError, TypeError, RecursionError):
            if name in _HISTORY_ARGUMENTS:
                return "error", f"Tool arguments must be a JSON object containing {_HISTORY_ARGUMENTS[name][0]}."
            return "error", "Tool arguments must be a JSON object."
        if name in _HISTORY_ARGUMENTS:
            fields = _HISTORY_ARGUMENTS[name]
            if fields[0] not in params or params.keys() - fields:
                return "error", f"Provide {fields[0]}. Optional fields: {', '.join(fields[1:])}."
        if name == "read_spill" and self.runtime is not None:
            from .spill import SpillStore

            try:
                return "completed", SpillStore(self.runtime.root, self.sid).read(**params)
            except (ValueError, TypeError, OSError):
                return "error", "Invalid spill handle or range for this session."
        if name in _HISTORY_ARGUMENTS and self.runtime is not None:
            return await self.runtime.memory.execute(name, params, self.sid, question_date=self.question_date,
                                                     history_cutoff=self.history_cutoff)
        if name == "load_skill":
            if set(params) != {"name"}:
                return "error", "load_skill requires a single skill name."
            try:
                return "completed", self.skills.load(params["name"])
            except ValueError as exc:
                return "error", str(exc)
        if name not in self._remote:
            return "error", "MCP tool unavailable. Check the server's discovery event."
        conn, tool = self._remote[name]
        return await conn.call(tool, params)
