"""Workspace I/O and tool dispatch for a Friday session."""

import asyncio
from contextlib import asynccontextmanager, contextmanager
import itertools
import json
import os
from pathlib import Path
import stat
import sys
import uuid

from .mcp_client import connect_servers
from .sandbox import effective_sandbox, normalize_mode

LIMIT = 64 * 1024
DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
FILE_FLAGS = os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW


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


PATH = {"type": "string", "description": "Relative path in this session workspace"}
SCHEMAS = [
    _tool("read_file", "Read a UTF-8 text file up to 64 KiB.", {"path": PATH}, ["path"]),
    _tool("write_file", "Create or replace a UTF-8 file, creating parent directories.",
          {"path": PATH, "content": {"type": "string"}}, ["path", "content"]),
    _tool("list_dir", "List names in one directory (default .).", {"path": PATH}, []),
    _tool("run_shell", "Run a Linux shell command in the workspace under this session's write policy.",
          {"command": {"type": "string", "maxLength": 16384},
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


async def _supervised(command, directory, timeout_seconds, mode, sandbox):
    supervisor = Path(__file__).with_name("sandbox.py")
    spawn = asyncio.create_task(asyncio.create_subprocess_exec(
        sys.executable, "-I", str(supervisor), mode, sandbox, str(directory), command,
        env={"PATH": os.defpath, "LC_ALL": "C.UTF-8"},
        pass_fds=(directory,), start_new_session=True, stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
    ))
    try:
        async with asyncio.timeout(timeout_seconds):
            process = await asyncio.shield(spawn)
            output = bytearray()
            while block := await process.stdout.read(8192):
                output.extend(block)
                if len(output) > LIMIT:
                    raise ValueError("Shell output exceeds 64 KiB. Workspace changes may persist.")
            code = await process.wait()
    finally:
        # The supervisor owns the process tree and also sees EOF on worker exit.
        cleanup = asyncio.create_task(_close_supervisor(spawn))
        await join_cleanup(cleanup)
    result = output.decode("utf-8", errors="replace")
    if code:
        raise ValueError(f"exit {code}: {result}")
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

    def __init__(self, root: Path, *, mode="workspace-write", sandbox="landlock", create=True):
        self.mode = normalize_mode(mode)
        self.sandbox = effective_sandbox(self.mode, sandbox)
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

    @contextmanager
    def _input(self, path):
        parts = self._parts(path)
        if not parts:
            raise ValueError("expected a file path")
        with self._directory(parts[:-1]) as parent:
            with os.fdopen(os.open(parts[-1], FILE_FLAGS, dir_fd=parent), "rb") as file:
                info = os.fstat(file.fileno())
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > LIMIT:
                    raise ValueError("expected a single-link regular file of at most 64 KiB")
                yield file

    def read_file(self, path):
        with self._input(path) as file:
            data = file.read(LIMIT + 1)
        if len(data) > LIMIT:
            raise ValueError("file exceeds 64 KiB")
        return data.decode("utf-8")

    def write_file(self, path, content):
        if self.mode == "read-only":
            raise ValueError("This workspace is read-only.")
        if not isinstance(content, str):
            raise ValueError("content must be text")
        data = content.encode("utf-8")
        if len(data) > LIMIT:
            raise ValueError("file exceeds 64 KiB")
        parts = self._parts(path)
        if not parts:
            raise ValueError("expected a file path")
        with self._directory(parts[:-1], create=True) as parent:
            try:
                mode = os.stat(parts[-1], dir_fd=parent, follow_symlinks=False).st_mode
            except FileNotFoundError:
                pass
            else:
                if not stat.S_ISREG(mode):
                    raise ValueError("destination must be a regular file")
            temp = f".write-{uuid.uuid4().hex}"
            fd = os.open(temp, os.O_WRONLY | os.O_EXCL | os.O_CREAT, 0o600, dir_fd=parent)
            try:
                with os.fdopen(fd, "wb") as stream:
                    stream.write(data)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temp, parts[-1], src_dir_fd=parent, dst_dir_fd=parent)
            finally:
                try:
                    os.unlink(temp, dir_fd=parent)
                except FileNotFoundError:
                    pass
        return f"Wrote {len(data)} bytes to {path}"

    def list_dir(self, path="."):
        with self._directory(self._parts(path)) as directory, os.scandir(directory) as entries:
            names = [entry.name for entry in itertools.islice(entries, 2049)]
        result = json.dumps(sorted(names), ensure_ascii=False)
        if len(names) > 2048 or len(result.encode()) > LIMIT:
            raise ValueError("directory listing exceeds the output limit")
        return result

    async def run_shell(self, command, timeout_seconds=10):
        if not isinstance(command, str) or not command.strip() or len(command) > 16384 or "\0" in command:
            raise ValueError("expected a command of up to 16384 characters")
        if type(timeout_seconds) not in (float, int) or not 0.05 <= timeout_seconds <= 30:
            raise ValueError("timeout_seconds must be between 0.05 and 30")
        with self._directory(()) as directory:
            return await _supervised(command, directory, timeout_seconds, self.mode, self.sandbox)

    async def execute(self, name: str, arguments: str) -> tuple[str, str]:
        try:
            params = json.loads(arguments)
            if not isinstance(params, dict):
                raise ValueError("arguments must be a JSON object")
            if name == "run_shell":
                return "completed", await self.run_shell(**params)
            if name not in {"read_file", "write_file", "list_dir"}:
                raise ValueError("unknown tool")
            return "completed", getattr(self, name)(**params)
        except TimeoutError:
            return "timeout", "Command exceeded its timeout. Workspace changes may persist; outcome unknown."
        except (ValueError, TypeError, OSError, RecursionError) as exc:
            return "error", str(exc)


_EXTERNAL_READS = frozenset({"read_file", "list_dir", "read_spill", "load_skill"})
_LOCAL_RISKS = {name: "read_only" for name in _EXTERNAL_READS | {"session_search", "read_session"}}
_LOCAL_RISKS.update(write_file="workspace_write", spawn_subagent="delegation")
_HISTORY_ARGUMENTS = {
    "session_search": ("query", "limit"),
    "read_session": ("session_label", "start_turn", "end_turn"),
}


class AgentTools:
    def __init__(self, workspace: WorkspaceTools | Path, *, runtime=None, sid=None,
                 memory_qa=False, question_date=None, history_cutoff=None, mode=None, sandbox=None):
        from .skills import SkillLibrary

        if not isinstance(workspace, WorkspaceTools):
            workspace = WorkspaceTools(workspace, mode=mode or "workspace-write", sandbox=sandbox or "landlock")
        elif mode is not None or sandbox is not None:
            workspace = WorkspaceTools(workspace.root, mode=mode or workspace.mode,
                                       sandbox=sandbox or workspace.sandbox, create=False)
        if runtime is not None and workspace.mode != "full-access":
            data = runtime.root
            if data.is_relative_to(workspace.root) or any(
                workspace.root.is_relative_to(data / private) for private in ("spills", "skills", "sessions.sqlite3.locks")
            ):
                raise ValueError("A restricted workspace cannot expose Friday's private data directory.")
            managed_root = data / "workspaces"
            if (workspace.root.is_relative_to(managed_root)
                    and (sid is None or workspace.root != managed_root / sid)):
                raise ValueError("A restricted workspace cannot expose another session's workspace.")
        self.workspace = workspace
        self.runtime = runtime
        self.sid = sid
        self.question_date = question_date
        self.history_cutoff = history_cutoff
        external = runtime is not None and runtime.store.memory_mode(sid) == "read_only"
        self.allowed = None
        if external:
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
            _tool("load_skill", "Read the full SKILL.md for a matching task. Available skills:\n"
                  + self.skill_catalog, {"name": {"type": "string", "enum": list(self.skills.metadata)}},
                  ["name"]),
        ]
        if runtime is not None:
            from .delegation import SPAWN_SCHEMA
            from .memory import MEMORY_SCHEMAS
            from .spill import READ_SPILL_SCHEMA

            self._local_schemas.extend([READ_SPILL_SCHEMA, *MEMORY_SCHEMAS, SPAWN_SCHEMA])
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
        if name != "spawn_subagent" or self.runtime is None:
            return await self.execute(name, arguments)
        try:
            params = json.loads(arguments)
            if not isinstance(params, dict):
                raise ValueError
        except (ValueError, TypeError, RecursionError):
            return "error", "Tool arguments must be a JSON object."
        from .delegation import spawn_subagent

        return await spawn_subagent(self.runtime, turn, step, call, params, workspace=self.workspace)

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
