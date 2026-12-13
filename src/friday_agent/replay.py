"""Verify a committed ledger prefix and replay its recorded model requests offline."""

from collections.abc import Callable, Sequence
from contextlib import closing
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3

from .context import (
    CONTEXT_VERSION, MICRO_VERSION, SUMMARY_VERSION, _WITHDRAWN,
    checkpoint_valid, compact_record, derive_messages, micro_record, step_messages,
)
from .memory import MEMORY_QA_RESCUE
from .projections import stats, trajectory
from .store import EVENT_TYPES, LEGACY_EVENT_TYPES, SessionEvent

_EVENT_TYPES = EVENT_TYPES | LEGACY_EVENT_TYPES
_LEGACY_STEP_VERSIONS = ("idempotency_version", "taint_policy_version")


def read_session_events(path: str | Path, sid: str) -> list[SessionEvent]:
    """Read one consistent SQLite snapshot, including active WAL commits."""
    uri = Path(path).resolve().as_uri() + "?mode=ro"
    try:
        with closing(sqlite3.connect(uri, uri=True)) as db:
            db.execute("BEGIN")
            if db.execute("SELECT 1 FROM sessions WHERE id=?", (sid,)).fetchone() is None:
                raise KeyError(sid)
            rows = db.execute("SELECT seq,type,ts,data FROM events WHERE session_id=? ORDER BY seq", (sid,))
            return [SessionEvent(seq=seq, type=kind, ts=ts, data=json.loads(data))
                    for seq, kind, ts, data in rows]
    except sqlite3.Error as exc:
        raise ValueError("Could not open the session ledger for read-only replay.") from exc


def _require(ok: bool, seq: int, reason: str) -> None:
    if not ok:
        raise ValueError(f"Replay mismatch at seq {seq}: {reason}")


def _verify_spill(data, seq):
    spill = data.get("spill")
    if spill is None:
        return
    _require(re.fullmatch(r"spill_[0-9a-f]{32}", spill["handle"])
             and re.fullmatch(r"[0-9a-f]{64}", spill["sha256"])
             and type(spill["chars"]) is int and spill["chars"] > 0, seq, "invalid spill reference")
    if data["content"] == _WITHDRAWN and data.get("memory_sources"):
        return
    preview = json.loads(data["content"])
    _require(preview["read_spill"] == spill["handle"] and preview["chars"] == spill["chars"]
             and isinstance(preview["preview"], str) and len(preview["preview"]) <= 1024
             and len(preview["preview"]) < spill["chars"], seq, "invalid spill reference")


def _verify_compaction(events, seq, step, turn):
    event = events[seq - 1]
    data = event["data"]
    prefix = events[:seq - 1]
    _require(step is None and data.get("turn") == turn, seq, "compaction must occur between steps")
    if event["type"] == "compaction/summary":
        _require((data["trigger"] == "manual") == (turn is None), seq, "compaction trigger scope")
        if data["trigger"] == "reactive":
            prior = next((e for e in reversed(prefix) if e["type"] == "step/end"), None)
            _require(prior and prior["data"]["turn"] == turn
                     and prior["data"]["status"] == "context_overflow", seq, "reactive compaction source")
        _require(checkpoint_valid(prefix, data), seq, "compaction boundary or summary")
    else:
        version = data.get("version")
        _require(type(version) is int and version in {1, MICRO_VERSION}, seq, "unknown micro compaction version")
        expected = micro_record(prefix, threshold=data["threshold"], historical=version == 1)
        _require(turn is not None and expected is not None and expected[1] ==
                 {k: v for k, v in data.items() if k != "turn"}, seq, "micro compaction references")


def _verify(events: Sequence[SessionEvent]):
    """Check transaction boundaries, tool pairing and request history from committed events."""
    turn = step = pending = None
    turns = set()
    steps = set()
    order = []
    declared = []
    received = []
    assistant = None
    attempt = 0
    awaiting = None
    v2 = False
    system_seen = False
    qa = qa_rescued = False

    for seq, event in enumerate(events, 1):
        kind, data = event["type"], event["data"]
        _require(event["seq"] == seq and kind in _EVENT_TYPES, seq, "event sequence or type")

        if awaiting == "user":
            _require(kind in {"system/message", "user/message"}, seq, "incomplete opening batch")
        elif awaiting == "answer":
            _require(kind == "step/end", seq, "incomplete final answer or tool declaration batch")
        elif awaiting == "end":
            _require(kind == "turn/end", seq, "incomplete final answer batch")
        elif awaiting == "rescue":
            _require(kind == "user/message" and data.get("reason") == MEMORY_QA_RESCUE,
                     seq, "incomplete QA refusal verification batch")
        if len(declared) < len(order):
            _require(kind == "tool/call", seq, "incomplete tool declaration batch")

        if kind == "turn/start":
            number = data["turn"]
            _require(turn is None and type(number) is int and number > 0 and number not in turns,
                     seq, "invalid, overlapping or duplicate turn")
            version = data.get("ledger_version", 1)
            _require(type(version) is int and (version == 2 or "ledger_version" not in data),
                     seq, "unknown ledger version")
            v2 = version == 2
            turn = number
            steps.clear()
            if parent := data.get("resumed_from"):
                _require(parent in turns and parent == number - 1, seq, "invalid resumed turn")
            else:
                qa, qa_rescued = data.get("memory_qa") == 1, False
                if v2:
                    awaiting = "user"
            turns.add(number)
            continue
        if kind.startswith("agent/"):
            if kind == "agent/message_received":
                _require(turn is not None and data["turn"] == turn and step is None
                         and data["message_id"] and isinstance(data["content"], str), seq, "invalid inbox receipt")
            elif kind == "agent/message_sent":
                _require(data.get("turn") == turn and data["message_id"] and data["recipient"]
                         and (turn is None or step is not None), seq, "invalid outbox event")
            else:
                _require(turn is None and "activation_id" in data, seq, "invalid agent lifecycle boundary")
            continue
        if kind == "cron/notification":
            _require("turn" not in data, seq, "invalid cron notification")
            continue
        if kind in {"compaction/micro", "compaction/summary"}:
            _verify_compaction(events, seq, step, turn)
            continue
        if kind == "system/message":
            _require((not v2 or (awaiting == "user" and not system_seen))
                     and ("turn" not in data or data["turn"] == turn), seq, "invalid system prefix")
            system_seen = True
            continue
        _require(turn is not None and data.get("turn") == turn, seq, "missing or wrong active turn")
        if kind == "user/message":
            _require(step is None and isinstance(data["content"], str), seq, "invalid user message")
            if data.get("reason") == MEMORY_QA_RESCUE:
                _require(awaiting == "rescue" and data.get("source") in {"host", "steering"},
                         seq, "invalid QA refusal verification prompt")
            elif v2:
                _require(awaiting == "user" and system_seen and data["content"].strip(),
                         seq, "invalid opening user input")
            awaiting = None
        elif kind == "step/start":
            number = data["step"]
            _require(step is None and type(number) is int and number > 0 and number not in steps,
                     seq, "invalid active step")
            for field in _LEGACY_STEP_VERSIONS:
                if field in data:
                    _require(type(data[field]) is int and data[field] == 1, seq, f"unknown {field}")
            if v2:
                request = data.get("request")
                _require("context_version" in data and isinstance(request, dict)
                         and isinstance(request.get("messages"), list), seq, "missing request context version or snapshot")
            step = number
            steps.add(number)
            order, declared, received = [], [], []
            assistant, attempt = None, 0
        elif kind == "turn/end":
            _require(step is None, seq, "unsettled step")
            _require(awaiting != "end" or data["status"] == "completed", seq, "invalid final answer status")
            turn, awaiting = None, None
        elif kind == "mcp/discovery":
            continue
        elif kind == "decision/result":
            _require(not v2, seq, "unexpected legacy decision")
        else:
            _require(step is not None and data.get("step") == step, seq, "missing or wrong active step")
            if kind == "assistant/attempt":
                _require(assistant is None and (not v2 or data["attempt"] == attempt + 1),
                         seq, "invalid model attempt order")
                attempt += 1
            elif kind == "assistant/message":
                _require(assistant is None and (not v2 or data["attempt"] == attempt + 1),
                         seq, "invalid assistant settlement")
                assistant = data["message"]
                _require(assistant["role"] == "assistant", seq, "invalid assistant message")
                order = assistant.get("tool_calls", [])
                ids = [call["id"] for call in order]
                _require(len(set(ids)) == len(ids) and all(ids), seq, "duplicate or empty tool call ID")
                if not order:
                    awaiting = "answer"
            elif kind == "tool/call":
                _require(len(declared) < len(order) and order[len(declared)]["id"] == data["call_id"],
                         seq, "tool declaration order")
                expected = order[len(declared)]["function"]
                _require(expected == {key: data[key] for key in ("name", "arguments")},
                         seq, "tool declaration differs from assistant")
                declared.append(data["call_id"])
            elif kind == "tool/result":
                _require(len(received) < len(declared) and declared[len(received)] == data["call_id"],
                         seq, "tool result order")
                if pending is not None:
                    _require(data.get("synthetic") and data["status"] == "skipped" and pending[1] == data["call_id"],
                             seq, "result before pending request settled")
                    pending = None
                _require(isinstance(data["content"], str) and isinstance(data["status"], str),
                         seq, "invalid tool result")
                _require(not v2 or data["status"] != "denied" or not data.get("started_at"),
                         seq, "denied tool has dispatch timing")
                _verify_spill(data, seq)
                received.append(data["call_id"])
            elif kind == "step/end":
                _require(received == declared and pending is None, seq, "unsettled tool calls")
                verification = data.get("reason") == MEMORY_QA_RESCUE
                if verification:
                    _require(qa and not qa_rescued and awaiting == "answer"
                             and assistant["content"].strip() == "UNKNOWN", seq, "invalid QA refusal verification")
                    qa_rescued = True
                    awaiting = "rescue"
                elif awaiting == "answer":
                    awaiting = "end"
                step = None
            elif kind == "approval/request":
                cid = data["call_id"]
                _require(not v2 and pending is None and declared[len(received):len(received) + 1] == [cid],
                         seq, "invalid pending request")
                pending = seq, cid
            elif kind == "approval/decision":
                _require(not v2 and pending == (data["request_seq"], data["call_id"]),
                         seq, "decision does not match pending request")
                pending = None
            elif kind == "security/taint":
                _require(not v2, seq, "unexpected legacy security marker")
            else:
                _require(False, seq, "unexpected event type")

    seq = len(events)
    _require(len(declared) == len(order), seq, "incomplete tool declaration batch")
    batches = {"user": "opening", "rescue": "QA refusal verification"}
    _require(awaiting is None, seq, f"incomplete {batches.get(awaiting, 'final answer')} batch")
    trace = trajectory(events)
    total = stats(events)
    for projected in (step for turn in trace["turns"] for step in turn["steps"]):
        raw = projected["raw_request"] or {}
        if "messages" in raw and raw["messages"] != projected["request"]:
            raise ValueError(f"Replay mismatch in step {projected['step']}: recorded request history")
    return trace, total


def _substitute_message(original: dict, replacement: dict, seq: int) -> tuple[dict, dict]:
    """Match the fixed tool path. A replacement model may allocate fresh call IDs."""
    _require(isinstance(replacement, dict) and replacement.get("role") == "assistant",
             seq, "replacement must supply an assistant message")
    before, after = original.get("tool_calls", []), replacement.get("tool_calls", [])
    _require([c["function"] for c in before] == [c["function"] for c in after],
             seq, "replacement model requested a different tool path")
    remap = {a["id"]: b["id"] for a, b in zip(before, after)}
    _require(len(set(remap.values())) == len(remap) and all(remap.values()), seq, "invalid replacement call ID")
    return deepcopy(replacement), remap


def replay(events: Sequence[SessionEvent], *, prompt: str | None = None, model: str | None = None,
           respond: Callable[[dict], dict] | None = None) -> dict:
    """Rebuild each request from recorded messages/results; never construct a tool runtime.

    prompt edits the last user input and model edits the request envelopes. By default
    assistant messages come from the recording. A caller can pass a pure, local respond
    function to evaluate different answers along the same recorded tool path.
    """
    try:
        trace, total = _verify(events)
        # Keep the projection digest and returned history of untouched M1/M2
        # recordings, including their historical reasoning. Mixed sessions use
        # their recorded layout at each step and the current layout for the tail.
        versions = [e["data"]["context_version"] for e in events
                    if e["type"] == "step/start" and "context_version" in e["data"]]
        summaries = [e["data"]["version"] for e in events if e["type"] == "compaction/summary"]
        legacy = not (versions or summaries)
        historical = CONTEXT_VERSION not in versions and SUMMARY_VERSION not in summaries
        original_history = derive_messages(events, legacy=legacy, historical=historical)
        digest = sha256(json.dumps(
            [original_history, trace, total], ensure_ascii=False, sort_keys=True,
            separators=(",", ":"), allow_nan=False,
        ).encode()).hexdigest()
        target = next((row["seq"] for row in reversed(events) if row["type"] == "user/message"
                       and row["data"].get("reason") != MEMORY_QA_RESCUE), None)
        if prompt is not None and target is None:
            raise ValueError("No recorded user message to replace.")
        requests, prefix = [], []
        checked_requests = sum("messages" in (step["raw_request"] or {})
                               for turn in trace["turns"] for step in turn["steps"])
        replayed = 0
        remap = {}
        for event in events:
            kind, data, seq = event["type"], event["data"], event["seq"]
            edited = event
            if kind == "user/message" and prompt is not None and seq == target:
                edited = {**event, "data": {**data, "content": prompt}}
            elif kind == "compaction/summary" and data.get("source") != "llm" and (prompt is not None or respond is not None):
                # The recorded checkpoint fixes the cutoff. Refresh excerpts if offline
                # replacements changed a source message, even if token pressure also changed.
                _, recalculated = compact_record(prefix, trigger="manual", threshold=data["threshold"],
                                                 historical=data["version"] < SUMMARY_VERSION)
                edited = {**event, "data": {**data, "summary": recalculated["summary"]}}
            elif kind == "step/start":
                request = deepcopy(data.get("request") or {})
                request["messages"] = step_messages(prefix, data)
                if model is not None:
                    request["model"] = model
                requests.append({"turn": data["turn"], "step": data["step"], "request": request})
                remap = {}
            elif kind == "assistant/message" and respond is not None:
                message, remap = _substitute_message(data["message"], respond(deepcopy(request)), seq)
                edited = {**event, "data": {**data, "message": message}}
            elif kind == "tool/result":
                cid = data["call_id"]
                if cid in remap:
                    edited = {**event, "data": {**data, "call_id": remap[cid]}}
                replayed += 1
            prefix.append(edited)
        messages = derive_messages(prefix, legacy=legacy, historical=historical)
        return {"verified": True, "event_count": len(events), "tool_results_replayed": replayed,
                "recorded_requests_checked": checked_requests, "idempotency_keys_checked": 0,
                "requests": requests, "messages": messages, "stats": total, "projection_sha256": digest}
    except (KeyError, IndexError, TypeError, AttributeError) as exc:
        raise ValueError("Replay mismatch: invalid event or message shape.") from exc
