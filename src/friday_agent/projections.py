"""Read models built from one ordered snapshot of SessionEvent rows."""

from collections.abc import Sequence
from datetime import datetime

from .context import derive_messages as derive_messages, step_messages
from .store import SessionEvent

_EVENT_COUNTS = {
    "decision/result": "decision_batches",
    "compaction/micro": "micro_compactions",
    "cron/notification": "cron_notifications",
    "compaction/summary": "compactions",
    "mcp/discovery": "mcp_discoveries",
}


def can_resume(events: Sequence[SessionEvent]) -> bool:
    """Only the latest closed, unfinished task with a durable input may continue."""
    last_start = next((e for e in reversed(events) if e["type"] == "turn/start"), None)
    if last_start is None:
        return False
    turn = last_start["data"]["turn"]
    end = next((e for e in reversed(events) if e["type"] == "turn/end"), None)
    if not end or end["data"]["turn"] != turn:
        return False
    return end["data"]["status"] in {"interrupted", "failed", "cancelled", "step_limit", "timeout"} and (
        bool(last_start["data"].get("resumed_from")) or any(
            e["type"] == "user/message" and e["data"].get("turn") == turn for e in events
        ))


def _close(node: dict, event: SessionEvent) -> None:
    data = event["data"]
    node["status"] = data["status"]
    node["ended_at"] = event["ts"]
    if not data.get("synthetic") and node["started_at"] is not None:
        elapsed = datetime.fromisoformat(event["ts"]) - datetime.fromisoformat(node["started_at"])
        node["duration_ms"] = max(0, round(elapsed.total_seconds() * 1000, 3))


def trajectory(events: Sequence[SessionEvent]) -> dict:
    """Group turns, model steps and paired tool records; keep the observed request prefix."""
    turns: dict[int, dict] = {}
    steps: dict[tuple[int, int], dict] = {}
    tools: dict[tuple[int, int, str], dict] = {}
    compactions = []
    notifications = []
    folds = []
    for index, event in enumerate(events):
        kind, data = event["type"], event["data"]
        turn_id, step_id = data.get("turn"), data.get("step")
        key = (turn_id, step_id)
        span = {"started_at": event["ts"], "ended_at": None, "duration_ms": None, "status": "running"}
        if kind == "turn/start":
            turns[turn_id] = {
                **span, "turn": turn_id, "resumed_from": data.get("resumed_from"),
                "user_messages": [], "steps": [], "discoveries": [],
            }
            turns[turn_id].update((key, data[key]) for key in ("cron", "inbox") if key in data)
        elif kind == "compaction/summary":
            compactions.append(event)
        elif kind == "decision/result":
            turns[turn_id].setdefault("decisions", []).append(event)
        elif kind == "cron/notification":
            notifications.append(event)
        elif kind == "compaction/micro":
            folds.append(event)
        elif kind == "mcp/discovery":
            turns[turn_id]["discoveries"].append(event)
        elif kind == "user/message" and turn_id in turns:
            turns[turn_id]["user_messages"].append(event)
        elif kind == "step/start":
            step = {
                **span, "step": step_id, "request": step_messages(events[:index], data),
                "raw_request": data.get("request"),
                "assistant": None, "attempts": [], "tools": [],
            }
            if "context_version" in data:
                step["turn_context"] = data["turn_context"]
            steps[key] = step
            turns[turn_id]["steps"].append(step)
        elif kind == "assistant/message":
            steps[key]["assistant"] = event
        elif kind == "assistant/attempt":
            steps[key]["attempts"].append(event)
        elif kind == "tool/call":
            tool = {
                **span, "call_id": data["call_id"], "name": data["name"],
                "arguments": data["arguments"], "call": event, "result": None, "risk": data.get("risk"),
            }
            if "child_session_id" in data:
                tool["child_session_id"] = data["child_session_id"]
            if data.get("synthetic"):
                tool["started_at"] = None
            tools[(*key, data["call_id"])] = tool
            steps[key]["tools"].append(tool)
        elif kind == "tool/result":
            tool = tools[(*key, data["call_id"])]
            if "started_at" in data:
                tool["started_at"] = data["started_at"]
            _close(tool, event)
            if data.get("ended_at"):
                tool["ended_at"] = data["ended_at"]
            tool["result"] = event
            if data.get("tool_ms") is not None:
                tool["duration_ms"] = data["tool_ms"]
        elif kind == "step/end":
            _close(steps[key], event)
        elif kind == "turn/end":
            _close(turns[turn_id], event)
    groups = {"notifications": notifications, "micro_compactions": folds, "compactions": compactions}
    return {"turns": list(turns.values()), **{key: group for key, group in groups.items() if group}}


def stats(events: Sequence[SessionEvent]) -> dict[str, int | float]:
    """Sum observed contributor values, excluding unknown recovery intervals.

    Count closed steps and the distinct turns containing them. Model timings and
    billed usage include any settled attempt with measurements, including retries.
    """
    totals = dict.fromkeys((
        "turns", "steps", "llm_ms", "tool_ms", "ttft_ms", "decode_ms",
        "prompt_tokens", "completion_tokens", "total_tokens", "cached_tokens", "cache_miss_tokens",
        "failed_attempts", "tool_calls", "ttft_samples", "usage_samples",
    ), 0)

    def count(field: str) -> None:
        # M2 counters are sparse so the statistics of a historical M1 log stay stable.
        totals[field] = totals.get(field, 0) + 1

    counted_turns: set[int] = set()
    pending = {}
    for event in events:
        kind, data = event["type"], event["data"]
        if kind == "step/end":
            counted_turns.add(data["turn"])
            totals["steps"] += 1
        elif kind in {"assistant/message", "assistant/attempt"}:
            timing, usage = data.get("timing") or {}, data.get("usage") or {}
            totals["failed_attempts"] += kind == "assistant/attempt" and data.get("status") != "deferred"
            totals["ttft_samples"] += timing.get("ttft_ms") is not None
            totals["usage_samples"] += bool(usage)
            for field in ("llm_ms", "ttft_ms", "decode_ms"):
                totals[field] += timing.get(field) or 0
            for field in ("prompt_tokens", "completion_tokens", "total_tokens", "cached_tokens", "cache_miss_tokens"):
                totals[field] += usage.get(field) or 0
        elif kind in _EVENT_COUNTS:
            count(_EVENT_COUNTS[kind])
            if kind == "mcp/discovery" and data["status"] == "error":
                count("mcp_discovery_errors")
        elif kind == "tool/call":
            if data["name"].startswith("mcp__"):
                count("mcp_calls")
            pending[(data["turn"], data["step"], data["call_id"])] = data["name"]
            totals["tool_calls"] += 1
        elif kind == "tool/result":
            if data.get("spill"):
                count("spills")
            name = pending.pop((data["turn"], data["step"], data["call_id"]), None)
            if name is not None:
                totals["tool_ms"] += data.get("tool_ms") or 0
                if name.startswith("mcp__") and data["status"] in {"error", "timeout"}:
                    count("mcp_failures")
                if name == "load_skill" and data["status"] == "completed":
                    count("skill_loads")
    totals["turns"] = len(counted_turns)
    for field in ("llm_ms", "tool_ms", "ttft_ms", "decode_ms"):
        totals[field] = round(totals[field], 3)
    return totals
