"""Run one frozen Route 2 QA turn in a caller-owned v2 session."""

from collections import Counter
from hashlib import sha256
from time import perf_counter

from friday_agent.context import static_prefix
from friday_agent.memory import MEMORY_QA_RESCUE
from friday_agent.memory_time import calendar_date, display_date
from friday_agent.replay import read_session_events, replay

from .run_memory_eval import LOCOMO_INSTRUCTION, LONGMEM_INSTRUCTION, QA_EVIDENCE, event_rows


SEARCH_CALLS = 4
QA_PROMPT_SHA256 = "59503d1dfa8af9df7588f53fdbdeba678db754d2e591424a4ac1ffb9777b8d2e"
INSTRUCTIONS = {"locomo": LOCOMO_INSTRUCTION, "longmemeval": LONGMEM_INSTRUCTION}
TOOLS = ("read_session", "session_search")
REPLAY_FIELDS = ("verified", "recorded_requests_checked", "tool_results_replayed", "projection_sha256")


async def answer(rt, sid, dataset, question, cutoff, question_date=None):
    """Return the raw final answer and exportable metadata for a fresh, cutoff-frozen session.

    The caller creates the session with the same history cutoff and owns its checkpoint.
    The provider must apply the frozen benchmark's generation settings.
    """
    instruction = INSTRUCTIONS[dataset]
    if sha256(QA_EVIDENCE.encode()).hexdigest() != QA_PROMPT_SHA256:
        raise RuntimeError("The frozen shared QA prompt changed.")
    opening = question
    if question_date:
        day = calendar_date(question_date)
        opening += f"\nQuestion date: {display_date(day) if day else question_date}"

    started = perf_counter()
    with rt.claim(sid, opening, memory_qa=SEARCH_CALLS, question_date=question_date,
                  history_cutoff=cutoff) as engine:
        if rt.store.events(sid):
            raise ValueError("Holdout QA requires a fresh session.")
        profile = rt.memory.initial_prefix(sid)
        prefix = static_prefix(profile) + "\n\n" + QA_EVIDENCE + "\n" + instruction
        rt.store.append_many(sid, [("system/message", {"slot": "SYSTEM_STATIC", "content": prefix,
                                                      "observation_sources": profile["observation_sources"]})])
        status = await engine.run(sid, opening)

    events = read_session_events(rt.store.path, sid)
    steps = event_rows(events, "step/start")
    if any(step["request"]["messages"][0]["content"] != prefix for step in steps):
        raise RuntimeError("The QA system prefix changed after session startup.")
    messages = event_rows(events, "assistant/message")
    errors = Counter(row["error"]["kind"] for row in event_rows(events, "assistant/attempt") if "error" in row)
    calls = Counter(row["name"] for row in event_rows(events, "tool/call"))
    qa_ms = round((perf_counter() - started) * 1000, 3)
    verified = replay(events)
    return messages[-1]["message"]["content"] if status == "completed" else "", {
        "status": status,
        "error": next(iter(errors), status) if status != "completed" else None,
        "qa_steps": len(steps),
        "qa_errors": dict(errors),
        "qa_ms": qa_ms,
        "tools": {name: calls[name] for name in TOOLS},
        "recall": {"context_steps": 0, "pre_refusal_rescues": sum(
            row.get("reason") == MEMORY_QA_RESCUE for row in event_rows(events, "user/message"))},
        "prefix_chars": {tag: len(body) for tag, body in profile.items() if isinstance(body, str)},
        "replay": {key: verified[key] for key in REPLAY_FIELDS},
    }
