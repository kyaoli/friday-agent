"""Session ownership, host configuration and entry points shared by the CLI and scheduler."""

import asyncio
import inspect
import logging
import os
from contextlib import contextmanager
from functools import cached_property
from pathlib import Path

from dotenv import dotenv_values

from .access import WorkspaceAccess
from .context import DEFAULT_COMPACT_TOKENS, DEFAULT_SPILL_CHARS, semantic_record
from .engine import Engine
from .delegation.manager import AgentManager
from .memory import MemoryStore
from .policy import Policy
from .projections import can_resume
from .provider import OpenAIProvider, complete_json
from .sandbox import select_sandbox
from .scheduler import Scheduler
from .store import Store
from .tools import AgentTools, WorkspaceTools, validate_workspace


class ConfigurationError(ValueError):
    pass


class ResumeUnavailable(ValueError):
    pass


def config_path():
    config = Path.home() / ".friday" / ".env"
    return config if config.exists() else Path.cwd() / ".env"


def _config():
    if os.getenv("PYTHON_DOTENV_DISABLED", "").lower() in {"1", "true", "t", "yes", "y"}:
        return {}
    values = dotenv_values(config_path(), interpolate=False)
    # Keep the file's workspace local to this launch, distinct from an exported override.
    for name, value in values.items():
        if name != "FRIDAY_WORKSPACE" and value is not None:
            os.environ.setdefault(name, value)
    return values


def data_root(data_dir=None):
    _config()
    return _data_path(data_dir)


def _data_path(data_dir):
    return Path(data_dir or os.getenv("FRIDAY_DATA_DIR") or "~/.friday").expanduser().resolve()


def _workspace(value, config):
    if value is not None:
        source = "--workspace"
    elif "FRIDAY_WORKSPACE" in os.environ:
        value, source = os.environ["FRIDAY_WORKSPACE"], "environment (FRIDAY_WORKSPACE)"
    elif "FRIDAY_WORKSPACE" in config:
        value, source = config["FRIDAY_WORKSPACE"], str(config_path())
    else:
        value, source = "~/workspace/friday", "default"
    if not value or not str(value).strip():
        raise ConfigurationError(f"Empty workspace path in {source}")
    try:
        return Path(value).expanduser().resolve(), source
    except (RuntimeError, OSError) as exc:
        raise ConfigurationError(f"Invalid workspace in {source}: {exc}") from exc


class Runtime:
    def __init__(self, data_dir=None, provider=None, *, workspace=None, mode="workspace-write", approval="ask",
                 sandbox=None, model=None, handler=None, observer_provider=None, structured=None):
        config = _config()
        self.requested_sandbox = sandbox or os.getenv("FRIDAY_SANDBOX", "auto")
        self.sandbox_warning = ""
        self.root = _data_path(data_dir)
        self.workspace, self.workspace_source = _workspace(workspace, config)
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.store = Store(self.root / "sessions.sqlite3")
        self.memory = MemoryStore(self.store.path)
        self._grants = {}
        self.policy = Policy(mode, approval, handler)
        self.model = model or os.getenv("FRIDAY_MODEL") or "deepseek-flash"
        self.provider = provider
        self.observer_provider = observer_provider
        self.observe_at_end = observer_provider is not None or os.getenv("FRIDAY_OBSERVER") == "1"
        self.structured = structured or self._structured
        self.compact_tokens = int(os.getenv("FRIDAY_COMPACT_TOKENS", DEFAULT_COMPACT_TOKENS))
        self.spill_chars = int(os.getenv("FRIDAY_SPILL_CHARS", DEFAULT_SPILL_CHARS))
        concurrency = int(os.getenv("FRIDAY_SUBAGENT_CONCURRENCY", "3"))
        if concurrency < 1:
            raise ConfigurationError("FRIDAY_SUBAGENT_CONCURRENCY must be positive.")
        depth = int(os.getenv("FRIDAY_SUBAGENT_DEPTH", "1"))
        budget = int(os.getenv("FRIDAY_SUBAGENT_STEPS", "120"))
        if not 1 <= depth <= 8 or budget < 1:
            raise ConfigurationError("Expected subagent depth 1–8 and a positive team step budget.")
        self.agents = AgentManager(self, concurrency, depth, budget)
        self._approval_lock = asyncio.Lock()
        self.cron = Scheduler(self)

    def sandbox_for(self, mode):
        return "none" if mode == "full-access" else self._restricted_sandbox

    @property
    def sandbox(self):
        return self.sandbox_for(self.policy.mode)

    @cached_property
    def _restricted_sandbox(self):
        # History-only commands must remain usable even without a shell backend.
        try:
            backend, self.sandbox_warning = select_sandbox(self.requested_sandbox)
            return backend
        except ValueError as exc:
            raise ConfigurationError(str(exc)) from exc

    def _provider(self):
        if self.provider is None:
            key = os.getenv("FRIDAY_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
            if not key:
                raise ConfigurationError("Set FRIDAY_API_KEY or DEEPSEEK_API_KEY.")
            url = os.getenv("FRIDAY_BASE_URL") or os.getenv("DEEPSEEK_BASE_URL") or "https://api.deepseek.com"
            self.provider = OpenAIProvider(api_key=key, base_url=url, model=self.model)
        return self.provider

    async def _structured(self, system, state):
        return await complete_json(self._provider(), system, state)

    def workspace_for(self, sid):
        return self.workspace

    def prepare_workspace(self):
        validate_workspace(self.workspace, self.root, self.policy.mode)
        try:
            WorkspaceTools(self.workspace, mode=self.policy.mode, sandbox=self.sandbox)
            required = os.R_OK | os.X_OK
            if self.policy.mode != "read-only":
                required |= os.W_OK
            if not os.access(self.workspace, required):
                raise PermissionError("insufficient directory permissions")
        except OSError as exc:
            raise ConfigurationError(f"Cannot open workspace {self.workspace} ({self.workspace_source}): {exc}") from exc

    def workspace_warning(self, sid, events):
        last = next((e["data"] for e in reversed(events) if e["type"] == "turn/start"), None)
        if not last:
            return ""
        previous = last.get("workspace")
        if not previous:
            legacy = self.root / "workspaces" / sid
            previous = str(legacy) if legacy.is_dir() else "unknown (legacy session)"
        if previous == str(self.workspace):
            return ""
        return (f"Previous workspace: {previous}\nCurrent workspace: {self.workspace}\n"
                "History was opened without switching folders. Check paths before continuing.")

    @contextmanager
    def claim(self, sid, prompt, *, mode=None, approval=None, memory_qa=None, question_date=None,
              history_cutoff=None, team=None, worker=None, team_step_limit=None):
        if sid.startswith("sub_") and worker is None:
            raise ValueError("Continue a worker through its parent session.")
        if memory_qa is not None and (type(memory_qa) is not int or not 1 <= memory_qa <= 5):
            raise ValueError("Memory QA requires one to five retrieval steps.")
        with self.store.exclusive(sid):
            self.store.repair(sid)
            events = self.store.events(sid)
            if prompt is None and not can_resume(events):
                raise ResumeUnavailable("This session has no unfinished request.")
            if prompt is None:
                root_turn = next(e["data"] for e in reversed(events)
                                 if e["type"] == "turn/start" and "resumed_from" not in e["data"])
                if root_turn.get("memory_qa"):
                    memory_qa = root_turn.get("qa_tool_budget", 1)
                    question_date = root_turn.get("question_date")
                    history_cutoff = root_turn.get("history_cutoff")
            read_only_session = not worker and self.store.memory_mode(sid) == "read_only"
            if worker:
                mode, approval = team.policy.mode, team.policy.approval
            effective_mode = "read-only" if read_only_session else (mode or self.policy.mode)
            root = self.workspace_for(sid)
            access = None
            if effective_mode != "full-access":
                access = self._grants.setdefault(team.root.sid if worker else sid, WorkspaceAccess(root, self.root))

            async def confirm(name, arguments, reason):
                async with self._approval_lock:
                    label = f"[{worker.name}] {name}" if worker else name
                    result = self.policy.handler(label, arguments, reason)
                    return await result if inspect.isawaitable(result) else result

            policy = Policy(effective_mode, approval or self.policy.approval, confirm if self.policy.handler else None,
                            access=None if read_only_session or memory_qa else access)
            workspace = WorkspaceTools(root, mode=effective_mode, sandbox=self.sandbox_for(effective_mode),
                                       access=access)
            tools = AgentTools(workspace, runtime=self, sid=sid, worker=worker, memory_qa=memory_qa is not None,
                               question_date=question_date, history_cutoff=history_cutoff)

            async def flush(events, through_seq):
                return await self.observe(sid, through=through_seq)

            warning = self.workspace_warning(sid, events)

            async def changed_workspace(events, messages):
                return warning + "\nTreat old paths and project instructions as historical. Verify files before acting."

            options = {}
            if worker:
                options.update(team=team, agent=worker, max_steps=worker.steps + 1, turn_timeout=worker.timeout)
            elif not read_only_session and memory_qa is None:
                options.update(manager=self.agents, turn_timeout=1200)
            yield Engine(self.store, self._provider(), tools, policy=policy, team_step_limit=team_step_limit,
                         shell_timeout=workspace.shell_limit + 5,
                         turn_context=changed_workspace if warning and memory_qa is None else None,
                         initial_profile=lambda: self.memory.initial_prefix(team.root.sid if worker else sid),
                         memory_qa=memory_qa, compact_tokens=self.compact_tokens, spill_chars=self.spill_chars,
                         before_compact=flush if memory_qa is None and not worker else None,
                         structured=self.structured if memory_qa is None else None, **options)

    async def run_turn(self, sid, prompt, *, emit=None, **options):
        with self.claim(sid, prompt, **options) as engine:
            if prompt is None:
                warning = self.workspace_warning(sid, self.store.events(sid))
                if warning:
                    allowed, _ = await engine.policy.confirm(
                        "Continue in current workspace", warning, "Resume the interrupted task here?"
                    )
                    if not allowed:
                        raise ValueError(f"Task not resumed. {warning}")
            status = await engine.run(sid, prompt, emit)
            if self.observe_at_end and engine.memory_qa is None:
                try:
                    await self.observe(sid)
                except Exception as exc:
                    logging.getLogger(__name__).warning("Observation deferred (%s)", type(exc).__name__)
            return status

    async def observe(self, sid=None, *, through=None):
        provider = self.observer_provider or self._provider()
        batches = await self.memory.observe(provider, sid=sid, through=through)
        if batches:
            await self.memory.reflect(provider)
        return {"observed_batches": batches}

    async def compact_async(self, sid):
        with self.store.exclusive(sid):
            self.store.repair(sid)
            events = self.store.events(sid)

            async def flush(events, through_seq):
                return await self.observe(sid, through=through_seq)

            record = await semantic_record(events, trigger="manual", threshold=self.compact_tokens,
                                           structured=self.structured, rescue=flush)
            return self.store.append_many(sid, [record])[0] if record else None

    def compact(self, sid):
        return asyncio.run(self.compact_async(sid))

    async def close(self):
        if self.provider is not None and hasattr(self.provider, "close"):
            await self.provider.close()
