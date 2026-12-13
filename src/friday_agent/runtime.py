"""Session ownership, host configuration and entry points shared by the CLI and scheduler."""

import asyncio
import logging
import os
from contextlib import contextmanager
from pathlib import Path

from dotenv import load_dotenv

from .context import DEFAULT_COMPACT_TOKENS, DEFAULT_SPILL_CHARS, semantic_record, standing_rules
from .engine import Engine
from .memory import MemoryStore
from .policy import Policy
from .projections import can_resume
from .provider import OpenAIProvider, complete_json
from .scheduler import Scheduler
from .store import Store
from .tools import AgentTools, WorkspaceTools


class ConfigurationError(ValueError):
    pass


class ResumeUnavailable(ValueError):
    pass


class Runtime:
    def __init__(self, data_dir=None, provider=None, *, workspace=None, mode="workspace-write", approval="ask",
                 sandbox="landlock", model=None, handler=None, observer_provider=None, structured=None):
        load_dotenv(Path.cwd() / ".env", interpolate=False)
        self.root = Path(data_dir or os.getenv("FRIDAY_DATA_DIR") or ".friday").resolve()
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.store = Store(self.root / "sessions.sqlite3")
        self.memory = MemoryStore(self.store.path)
        self.workspace = Path(workspace).resolve() if workspace is not None else None
        self.policy = Policy(mode, approval, handler)
        self.sandbox = sandbox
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
        self.subagent_slots = asyncio.Semaphore(concurrency)
        self.cron = Scheduler(self)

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
        return self.workspace or self.root / "workspaces" / sid

    @contextmanager
    def claim(self, sid, prompt, *, mode=None, approval=None, memory_qa=None, question_date=None,
              history_cutoff=None):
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
            read_only_session = self.store.memory_mode(sid) == "read_only"
            effective_mode = "read-only" if read_only_session else (mode or self.policy.mode)
            policy = self.policy
            if effective_mode != policy.mode or (approval is not None and approval != policy.approval):
                policy = Policy(effective_mode, approval or policy.approval, policy.handler)
            root = self.workspace_for(sid)
            workspace = WorkspaceTools(root, mode=effective_mode, sandbox=self.sandbox)
            tools = AgentTools(workspace, runtime=self, sid=sid, memory_qa=memory_qa is not None,
                               question_date=question_date, history_cutoff=history_cutoff)
            prefix = None
            if not any(e["type"] == "system/message" for e in events):
                prefix = standing_rules(self.root, root) or None

            async def flush(events, through_seq):
                return await self.observe(sid, through=through_seq)

            yield Engine(self.store, self._provider(), tools, system_prompt=prefix, policy=policy,
                         initial_profile=lambda: self.memory.initial_prefix(sid),
                         memory_qa=memory_qa, compact_tokens=self.compact_tokens, spill_chars=self.spill_chars,
                         before_compact=flush if memory_qa is None else None,
                         structured=self.structured if memory_qa is None else None, subagent_slots=self.subagent_slots)

    async def run_turn(self, sid, prompt, *, emit=None, **options):
        with self.claim(sid, prompt, **options) as engine:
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
