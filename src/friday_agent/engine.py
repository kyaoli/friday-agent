"""Single-turn execution. The caller holds the session lease until run returns."""

import asyncio
from collections.abc import Awaitable, Callable
from contextlib import aclosing, nullcontext
from copy import deepcopy
from datetime import UTC, datetime
from dataclasses import dataclass
import json
from math import isfinite
from time import monotonic
from typing import Protocol

from .access import ShellGrant
from .context import (
    CONTEXT_VERSION, DEFAULT_COMPACT_TOKENS, DEFAULT_SPILL_CHARS, MAX_TURN_CONTEXT_CHARS,
    CoreProfile, Rescue, Structured, derive_messages, micro_record, semantic_record,
    standing_rules, static_prefix, with_turn_context,
)
from .delegation import mailbox
from .delegation.context import instruction
from .memory import MEMORY_QA_RESCUE
from .projections import can_resume
from .provider import Attempt, Provider, StreamFailure, classify_error
from .spill import SpillStore
from .store import Record, Store
from .tools import LIMIT

Emit = Callable[[dict], Awaitable[None]]
TurnContext = Callable[[list[dict], list[dict]], Awaitable[str]]

DEFAULT_TOOL_STEPS = 20
_FINAL_ANSWER_INSTRUCTION = (
    "Host instruction for this step: the tool budget is exhausted. "
    "Do not output any tool calls or tool-call markers, even as text. "
    "Answer the user directly in plain natural language using the evidence already available."
)
_PRE_REFUSAL_CHECK = (
    "Host verification: before concluding UNKNOWN, call session_search at least once for the original question. "
    "Use two to four focused entity or topic keywords. "
    "After reviewing the results, answer the original question or reply exactly UNKNOWN if it remains unsupported."
)
_QA_ERRORS = {
    "qa_budget": "The tool batch exceeded the remaining history-read allowance. Answer from available evidence.",
    "qa_tool": "Only session_search and read_session are allowed for this task.",
    "qa_search": "Use session_search first to verify the history.",
}
_QA_TOOLS = {"session_search", "read_session"}
_LOCAL_RISKS = {"read_file": "read_only", "list_dir": "read_only", "compare_paths": "read_only",
                "write_file": "workspace_write"}


class Tools(Protocol):
    schemas: list

    async def execute(self, name: str, arguments: str) -> tuple[str, str]: ...


class Policy(Protocol):
    async def authorize(self, name: str, arguments: str, risk: str) -> tuple[bool, str | ShellGrant]: ...


@dataclass
class _Turn:
    store: Store
    sid: str
    events: list[dict]
    emit: Emit | None
    number: int
    deadline: asyncio.Timeout
    qa_budget: int | None
    team: object
    agent: object

    async def notify(self, item: dict) -> None:
        if self.emit is not None:
            try:
                await self.emit(item)
            except Exception:
                # A detached observer cannot affect a committed turn.
                pass

    async def append(self, records: list[Record]) -> None:
        committed = self.store.append_many(self.sid, [
            (kind, {"turn": self.number, **data}) for kind, data in records
        ])
        await self.publish(committed)

    async def publish(self, events) -> None:
        self.events.extend(events)
        if self.emit is not None:
            for event in events:
                await self.notify({"type": "event", "event": deepcopy(event)})

    def logical_events(self):
        for index in range(len(self.events) - 1, -1, -1):
            event = self.events[index]
            if event["type"] == "turn/start" and "resumed_from" not in event["data"]:
                return self.events[index:]
        return ()


def _is_qa_rescue(event):
    return event["type"] == "user/message" and event["data"].get("reason") == MEMORY_QA_RESCUE


def _repeat_notice(events):
    """Report identical observations; never infer that rerunning a shell is safe."""
    signature = None
    count = 0
    result = None
    for event in reversed(events):
        kind, data = event["type"], event["data"]
        if kind in {"turn/start", "user/message", "agent/message_received"}:
            break
        if kind == "tool/result":
            if result or data["status"] != "completed" or data.get("spill"):
                break
            result = data
        if kind != "tool/call":
            continue
        if not result or data["call_id"] != result["call_id"]:
            break
        if data["name"] not in {"read_file", "list_dir", "compare_paths", "run_shell"}:
            break
        try:
            args = json.loads(data["arguments"])
        except (ValueError, RecursionError):
            break
        current = data["name"], args, result["content"]
        if count and current != signature:
            break
        signature = current
        count += 1
        result = None
    if count < 3:
        return ""
    if signature[0] == "run_shell" and not any(
        e["type"] == "tool/result" and e["data"]["status"] == "error" for e in events
    ):
        return ""
    times = "three" if count == 3 else str(count)
    return (f"Host notice: the same tool call was declared {times} times with identical output. "
            "This does not rule out side effects. Unless intentionally polling, test a different "
            "hypothesis or explain the blocker.")


def _execution_guidance(turn):
    """Ephemeral guidance from observed outcomes, not from the user's task text."""
    recent = [e["data"] for e in turn.events if e["type"] == "tool/result"
              and e["data"]["turn"] >= turn.number - 1]
    current = [r for r in recent if r["turn"] == turn.number]
    if not current and any(r["status"] == "unknown" for r in recent):
        return ("A prior action may already have taken effect. Reconcile the entire requested set "
                "against durable state, including work completed before the interruption. "
                "Perform only missing operations in order; if uncertain, stop and report.")
    if current and current[-1]["status"] == "error":
        if sum(r["status"] == "error" for r in current[-4:]) >= 2:
            return ("Repeated failures: re-read current state, isolate the smallest failing example, "
                    "and change the approach rather than stacking speculative edits. Recheck the original failure.")
        return ("Check input types and preconditions before retrying. If a fallback is available, "
                "inspect the source itself rather than inferring its contents from a listing.")
    return ""


class Engine:
    def __init__(
        self, store: Store, provider: Provider, tools: Tools, *,
        policy: Policy | None = None, system_prompt: str | None = None, before_compact: Rescue | None = None,
        max_steps: int = DEFAULT_TOOL_STEPS + 1, max_attempts: int = 3, retry_delay: float = 0.25,
        model_timeout: float = 120, tool_timeout: float = 120, turn_timeout: float = 600,
        shell_timeout: float | None = None,
        turn_context: TurnContext | None = None, memory_qa: int | None = None,
        compact_tokens: int = DEFAULT_COMPACT_TOKENS, spill_chars: int = DEFAULT_SPILL_CHARS,
        structured: Structured | None = None, initial_profile: CoreProfile | None = None,
        manager=None, team=None, agent=None, team_step_limit: int | None = None,
    ):
        if max_steps < 1 or max_attempts < 1 or retry_delay < 0:
            raise ValueError("Step and attempt limits must be positive; retry delay must be nonnegative.")
        if compact_tokens < 1 or spill_chars < 1:
            raise ValueError("Compaction and spill thresholds must be positive.")
        if shell_timeout is None:
            shell_timeout = tool_timeout
        if any(not isfinite(value) or value <= 0 for value in (model_timeout, tool_timeout, turn_timeout, shell_timeout)):
            raise ValueError("Deadlines must be finite and positive.")
        if memory_qa is not None and (type(memory_qa) is not int or not 1 <= memory_qa <= 5):
            raise ValueError("Memory QA allows 1 to 5 history reads.")
        self.store = store
        self.provider = provider
        self.tools = tools
        self.policy = policy
        self.system_prompt = system_prompt
        self.before_compact = before_compact
        self.turn_context = turn_context
        self.memory_qa = memory_qa
        self.compact_tokens = compact_tokens
        self.structured = structured
        self.initial_profile = initial_profile
        self.spill_chars = spill_chars
        if team_step_limit is not None and team_step_limit < 1:
            raise ValueError("A shared step limit must leave room for a final answer.")
        self.team_step_limit = team_step_limit
        self.manager = manager
        self.team = team
        self.agent = agent
        self.history = None
        self.max_steps = max_steps
        self.max_attempts = max_attempts
        self.retry_delay = retry_delay
        self.model_timeout = model_timeout
        self.tool_timeout = tool_timeout
        self.shell_timeout = shell_timeout
        self.turn_timeout = turn_timeout

    def _system_message(self):
        profile = self.initial_profile() if self.initial_profile else None
        base = self.system_prompt
        if base is None:
            workspace = getattr(self.tools, "workspace", self.tools)
            base = standing_rules(self.store.path.parent, getattr(workspace, "root", None)) or None
        system = {"content": static_prefix(profile, base), "slot": "SYSTEM_STATIC"}
        if profile and profile["observation_sources"]:
            system["observation_sources"] = profile["observation_sources"]
        return system

    async def run(self, sid: str, prompt: str | None, emit: Emit | None = None) -> str:
        async with self.manager.scope(self, sid, emit) if self.manager else nullcontext():
            return await self._run(sid, prompt, emit)

    async def _run(self, sid, prompt, emit):
        """Run new input or resume an unfinished exchange without retransmitting old calls."""
        events = self.store.events(sid)
        starts = [e["data"] for e in events if e["type"] == "turn/start"]
        previous = starts[-1] if starts else {}
        if events and previous and not any(e["type"] == "turn/end" and e["data"]["turn"] == previous["turn"]
                                           for e in events):
            raise ValueError("Repair the unfinished turn under the session lease before running.")
        qa_budget = self.memory_qa
        origin = {"ledger_version": 2}
        if self.agent:
            origin["activation_id"] = self.agent.activation
            if self.history:
                origin["fork_history"] = self.history
        workspace = getattr(self.tools, "workspace", self.tools)
        if getattr(workspace, "root", None) is not None:
            origin["workspace"] = str(workspace.root)
            # Older sessions could change directories without updating their initial rules.
            # Bind a fresh snapshot to the opening batch, including on confirmed resumes.
            if previous:
                binding = next((start for start in reversed(starts) if "standing_rules" in start), starts[0])
                if binding.get("workspace") != origin["workspace"]:
                    origin["standing_rules"] = standing_rules(self.store.path.parent, workspace.root)
        opening: list[Record] = []
        if prompt is None:
            if not can_resume(events):
                raise ValueError("Session has no unfinished task to resume.")
            origin["resumed_from"] = previous["turn"]
            root = next(start for start in reversed(starts) if "resumed_from" not in start)
            qa_budget = root.get("qa_tool_budget", qa_budget)
        else:
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError("Prompt is empty.")
            if qa_budget is not None:
                origin.update(memory_qa=1, qa_tool_budget=qa_budget)
                for field in ("question_date", "history_cutoff"):
                    value = getattr(self.tools, field, None)
                    if value is not None:
                        origin[field] = value.isoformat() if hasattr(value, "isoformat") else value
            if not any(e["type"] == "system/message" for e in events):
                opening.append(("system/message", self._system_message()))
            opening.append(("user/message", {"content": prompt}))

        deadline = asyncio.timeout(self.turn_timeout)
        turn = _Turn(self.store, sid, events, emit, previous.get("turn", 0) + 1, deadline, qa_budget, self.team, self.agent)
        try:
            async with deadline:
                await turn.append([("turn/start", origin), *opening])
                connected = getattr(self.tools, "connected", None)
                async with connected() if connected else nullcontext([]) as discoveries:
                    if discoveries:
                        await turn.append([("mcp/discovery", item) for item in discoveries])
                    step = 1
                    while step <= self._step_limit(turn):
                        status = await self._step(turn, step)
                        if status is not None:
                            return status
                        step += 1
        except TimeoutError:
            if not deadline.expired():
                raise
            await turn.publish(self.store.repair(sid, status="timeout"))
            return turn.events[-1]["data"]["status"]
        except asyncio.CancelledError:
            self.store.repair(sid, status="cancelled")
            raise
        raise AssertionError("The final step must return a terminal status.")

    def _approval_cutoff(self, turn):
        # Keep the hard turn deadline, but leave time to summarize after waiting for consent.
        reserve = min(self.model_timeout, self.turn_timeout / 5) if turn.qa_budget is None else 0
        return turn.deadline.when() - reserve

    async def _step(self, turn: _Turn, step: int) -> str | None:
        previous = next((e["data"] for e in reversed(turn.events) if e["type"] == "step/end"), {})
        reactive = previous.get("turn") == turn.number and previous["status"] == "context_overflow"
        if not reactive:
            await self._compact(turn, "threshold")

        receipts = []
        remaining = self._step_limit(turn) - step
        if self.team:
            shared = self.team.take_step(self.agent)
            if shared == -1:
                await turn.append([("turn/end", {"status": "step_limit", "reason": "team_budget"})])
                return "step_limit"
            if shared is not None:
                remaining = min(remaining, shared)
            if self.team.busy(self.agent) and (
                remaining == 0 or asyncio.get_running_loop().time() >= self._approval_cutoff(turn)
            ):
                await self.team.wait(self.agent, seconds=None, join=True)
            receipts = [("agent/message_received", item) for item in mailbox.pending(self.store, turn.sid)]
        # Project the pending receipts, then commit them together with the request
        # that first contains them. A crash before step/start leaves mail pending.
        prefix = turn.events + [
            {"seq": len(turn.events) + i, "type": kind, "data": {"turn": turn.number, **item}}
            for i, (kind, item) in enumerate(receipts, 1)
        ]
        messages = derive_messages(prefix)
        context = await self.turn_context(turn.events, deepcopy(messages)) if self.turn_context and not reactive else ""
        if self.agent and self.agent.depth:
            context = instruction(self.agent) + ("\n" + context if context else "")
        budget, search_attempted, force_search = self._qa_state(turn)
        # The last request is reserved for synthesis, within the caller's total cap.
        time_low = budget is None and asyncio.get_running_loop().time() >= self._approval_cutoff(turn)
        answer_only = time_low or remaining == 0 or (budget is not None and budget <= 0)
        if answer_only:
            hint = _FINAL_ANSWER_INSTRUCTION
            if budget is None:
                hint += " State any unresolved questions or unverified results explicitly."
        else:
            hint = "" if receipts else _repeat_notice(turn.logical_events())
            if budget is None and remaining <= 3:
                hint = (f"Host notice: {remaining} tool-enabled {'step' if remaining == 1 else 'steps'} left "
                        f"including this one, then a final answer without tools. "
                        f"Batch independent reads or answer now. {hint}").rstrip()
        if budget is None and self.team:
            guidance = _execution_guidance(turn)
            hint = " ".join(text for text in (hint, guidance) if text)
        suffix = ("\n\n" if context else "") + hint if hint else ""
        slot = context[:MAX_TURN_CONTEXT_CHARS - len(suffix)] + suffix

        request = {"model": self.provider.model, "messages": with_turn_context(messages, slot),
                   "stream": True, "stream_options": {"include_usage": True}}
        schemas = self.tools.schemas
        if budget is not None:
            schemas = [schema for schema in schemas if schema["function"]["name"] in _QA_TOOLS]
        if not answer_only and schemas:
            request["tools"] = deepcopy(schemas)
            if force_search:
                request["tool_choice"] = {"type": "function", "function": {"name": "session_search"}}
        await turn.append([*receipts, ("step/start", {
            "step": step, "context_version": CONTEXT_VERSION, "turn_context": slot, "request": request,
        })])
        buffering = self.team and self.team.busy(self.agent)
        for number in range(1, self.max_attempts + 1):
            attempt = Attempt()
            try:
                async with asyncio.timeout(self.model_timeout), aclosing(self.provider.stream(deepcopy(request))) as chunks:
                    async for chunk in chunks:
                        delta = attempt.accept(chunk)
                        if delta and not buffering:
                            await turn.notify({"type": "delta", "text": delta})
                message = attempt.finish()
                calls = message.get("tool_calls") or []
                rejection = None
                if answer_only and calls:
                    raise StreamFailure("invalid_tool_call", "Provider called a tool in an answer-only step.")
                if budget is not None and calls:
                    names = {call["function"]["name"] for call in calls}
                    if len(calls) > budget:
                        rejection = "qa_budget"
                    elif names - _QA_TOOLS:
                        rejection = "qa_tool"
                    elif ((force_search and names != {"session_search"})
                          or (not search_attempted and len(calls) == budget and "session_search" not in names)):
                        rejection = "qa_search"
                if (budget is not None and not search_attempted and not calls and message["content"].strip() == "UNKNOWN"
                        and (answer_only or any(_is_qa_rescue(e) for e in turn.logical_events()))):
                    raise StreamFailure("invalid_tool_call", "Provider omitted the required history search.")
            except asyncio.CancelledError:
                status = "timeout" if turn.deadline.expired() else "cancelled"
                error = {"kind": status, "message": f"Model call {status}.", "retryable": False}
                await self._record_failure(turn, step, attempt, number, error, status)
                raise
            except Exception as exc:
                error = classify_error(exc)
                if budget is not None and error["kind"] == "invalid_tool_call":
                    error["retryable"] = True
                overflow = error["kind"] == "context_length_exceeded" and not self._overflow_retry(turn)
                retry = not overflow and error["retryable"] and number < self.max_attempts
                status = "retrying" if retry else "context_overflow" if overflow else "failed"
                await self._record_failure(turn, step, attempt, number, error, status)
                if retry:
                    await asyncio.sleep(min(4.0, self.retry_delay * 2 ** (number - 1)))
                    continue
                if not overflow:
                    return "failed"
                # The refused request has been settled. Retry only after reducing context.
                if await self._compact(turn, "reactive") or context:
                    return None
                await turn.append([("turn/end", {"status": "failed", "reason": "no_smaller_context"})])
                return "failed"

            # A model may finish while a worker is still active or a new instruction is in flight.
            # Keep that draft out of the answer history; wait for progress, then synthesize again.
            if self.team and not calls and remaining > 0 and (
                self.team.busy(self.agent) or mailbox.pending(self.store, turn.sid)
            ):
                await turn.append([
                    ("assistant/attempt", {**attempt.details(number), "step": step,
                                           "status": "deferred", "partial": message}),
                    ("step/end", {"step": step, "status": "deferred"}),
                ])
                await self.team.wait(self.agent, seconds=None)
                return None
            return await self._settle(turn, step, message, attempt.details(number), rejection=rejection)
        raise AssertionError("The final attempt must settle the step.")

    @staticmethod
    async def _record_failure(turn, step, attempt, number, error, status):
        detail = {**attempt.details(number), "step": step, "status": status, "partial": attempt.message(), "error": error}
        if status == "context_overflow":
            detail["status"] = "failed"
        records = [("assistant/attempt", detail)]
        if status != "retrying":
            records.append(("step/end", {"step": step, "status": status}))
        if status not in {"retrying", "context_overflow"}:
            records.append(("turn/end", {"status": status}))
        await turn.append(records)

    async def _compact(self, turn, trigger):
        micro = micro_record(turn.events, threshold=1 if trigger == "reactive" else self.compact_tokens)
        if micro:
            await turn.append([micro])
        record = await semantic_record(
            turn.events, trigger=trigger, threshold=self.compact_tokens, structured=self.structured,
            before_compact=self.before_compact,
        )
        if record:
            await turn.append([record])
        return bool(micro or record)

    @staticmethod
    def _qa_state(turn):
        if turn.qa_budget is None:
            return None, False, False
        events = turn.logical_events()
        names = [e["data"]["name"] for e in events
                 if e["type"] == "tool/call" and not e["data"].get("qa_rejection")]
        budget = turn.qa_budget - len(names)
        searched = "session_search" in names
        force_search = not searched and (budget == 1 or any(_is_qa_rescue(e) for e in events))
        return budget, searched, force_search

    @staticmethod
    def _overflow_retry(turn):
        return any(e["type"] == "step/end" and e["data"]["turn"] == turn.number
                   and e["data"]["status"] == "context_overflow" for e in turn.events)

    def _step_limit(self, turn):
        rescued = turn.qa_budget is not None and any(_is_qa_rescue(e) and e["data"]["turn"] == turn.number
                                                      for e in turn.logical_events())
        limit = self.max_steps if turn.qa_budget is None else turn.qa_budget + 1
        return limit + int(self._overflow_retry(turn)) + int(rescued)

    async def _settle(self, turn, step, message, details, *, rejection=None):
        records = [("assistant/message", {"step": step, "message": message, **details})]
        calls = message.get("tool_calls", [])
        if not calls:
            if turn.qa_budget is not None and message["content"].strip() == "UNKNOWN" and step < self._step_limit(turn):
                _, searched, _ = self._qa_state(turn)
                if not searched and not any(_is_qa_rescue(e) for e in turn.logical_events()):
                    records.extend([
                        ("step/end", {"step": step, "status": "completed", "reason": MEMORY_QA_RESCUE}),
                        ("user/message", {"content": _PRE_REFUSAL_CHECK, "source": "host", "reason": MEMORY_QA_RESCUE}),
                    ])
                    await turn.append(records)
                    return None
            records.extend([
                ("step/end", {"step": step, "status": "completed"}),
                ("turn/end", {"status": "completed"}),
            ])
            await turn.append(records)
            return "completed"

        declarations = []
        metadata = getattr(self.tools, "declaration_metadata", None)
        classify_risk = getattr(self.tools, "risk", None)
        for call in calls:
            name = call["function"]["name"]
            risk = classify_risk(name) if classify_risk else _LOCAL_RISKS.get(name, "approval")
            data = {"step": step, "call_id": call["id"], **call["function"], "risk": risk}
            if rejection:
                data.update(risk="blocked", qa_rejection=rejection)
            elif metadata and name == "spawn_subagent":
                extra = metadata(name, sid=turn.sid, turn=turn.number, step=step, call_id=call["id"])
                if extra.get("child_session_id"):
                    data["child_session_id"] = extra["child_session_id"]
            declarations.append(data)
            records.append(("tool/call", data))
        await turn.append(records)
        return await self._dispatch(turn, step, declarations)

    async def _authorize(self, call):
        risk = call["risk"]
        if rejection := call.get("qa_rejection"):
            return False, _QA_ERRORS[rejection]
        if self.policy is not None:
            try:
                allowed, reason = await self.policy.authorize(call["name"], call["arguments"], risk)
            except TimeoutError:
                raise
            except Exception:
                return False, "Tool authorization failed."
            return allowed is True and risk != "blocked", reason
        if risk == "blocked":
            return False, "Tool is outside this session's permissions."
        return risk in {"read_only", "workspace_write", "delegation"}, "Tool requires host authorization."

    async def _execute_one(self, turn, step, call):
        name, arguments = call["name"], call["arguments"]
        timing = {"started_at": None, "tool_ms": 0}
        child = name == "spawn_subagent" and call.get("child_session_id")
        try:
            cutoff = self._approval_cutoff(turn)
            if asyncio.get_running_loop().time() >= cutoff:
                raise TimeoutError
            async with asyncio.timeout_at(min(cutoff, asyncio.get_running_loop().time() + self.tool_timeout)):
                allowed, reason = await self._authorize(call)
            if allowed is True:
                if isinstance(reason, ShellGrant):
                    call = {**call, "shell_grant": reason}
                timeout = self.shell_timeout if name == "run_shell" else self.tool_timeout
                if name == "wait_agent":
                    timeout = None  # Mailbox timeout inside the enclosing turn deadline.
                async with asyncio.timeout(timeout):
                    if asyncio.get_running_loop().time() >= cutoff:
                        raise TimeoutError
                    timing["started_at"] = datetime.now(UTC).isoformat()
                    started = monotonic()
                    execute_call = getattr(self.tools, "execute_call", None)
                    try:
                        if execute_call:
                            status, content = await execute_call(name, arguments, call=call, turn=turn, step=step)
                        else:
                            status, content = await self.tools.execute(name, arguments)
                        if not isinstance(status, str) or not isinstance(content, str):
                            raise TypeError("Invalid tool result")
                    finally:
                        timing["tool_ms"] = round((monotonic() - started) * 1000, 3)
            else:
                status, content = "denied", str(reason)[:512] or "Host policy denied this tool call."
        except TimeoutError:
            status = "timeout"
            if timing["started_at"]:
                content = "Tool execution timed out. Its outcome is unknown."
            elif asyncio.get_running_loop().time() >= cutoff:
                content = "Turn time reserved for the final answer. Tool did not run."
            elif child:
                content = "Child timed out before dispatch."
            else:
                content = "Authorization timed out. Tool did not run. Do not repeat this request without user input."
        except Exception:
            status, content = "error", "Tool execution failed unexpectedly. Check workspace state."
        if timing["started_at"] and child:
            timing["ended_at"] = datetime.now(UTC).isoformat()

        spill = {}
        large = len(content) > self.spill_chars or (name == "run_shell" and len(content.encode()) > LIMIT)
        if (large and timing["started_at"] and name not in {"read_spill", "session_search"}
                and not (name == "read_session" and turn.qa_budget is not None)):
            try:
                content, metadata = SpillStore(self.store.path.parent, turn.sid).put(content, self.spill_chars)
                spill = {"spill": metadata}
            except (OSError, ValueError):
                status, content = "error", "Tool returned large output but saving it failed. Check state before retrying."
        return "tool/result", {"step": step, "call_id": call["call_id"], "content": content,
                               "status": status, **timing, **spill}

    async def _dispatch(self, turn, step, calls):
        for call in calls:
            result = await self._execute_one(turn, step, call)
            await turn.append([result])
        await turn.append([("step/end", {"step": step, "status": "completed"})])
