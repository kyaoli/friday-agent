"""Run the economical Route 2 smoke suite over pinned, locally cached data."""

import argparse
import asyncio
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from friday_agent.context import static_prefix
from friday_agent.memory_time import calendar_date, display_date, timestamp
from friday_agent.runtime import Runtime

from . import locomo_data, longmemeval_data, score
from .live_budget import DEFAULT_LEDGER, HARD_LIMIT, BudgetProvider, check_live_config, live_provider, totals


SEARCH_CALLS = 2
MEMORY_CALL_LIMIT = 35
LONGMEM_SESSIONS = 4
LOCOMO_COUNTS = {1: 2, 2: 2, 3: 1, 4: 2, 5: 1}
LONGMEM_CATEGORIES = (
    "single-session-user", "multi-session", "temporal-reasoning", "knowledge-update", "abstention",
)
SELECTION = {
    "locomo": "Full conv-26. Seeded Dev per-category selection plus one category-3 source question outside Holdout.",
    "longmemeval": "Outside Holdout, four whole sessions per question, retaining all official evidence and seeded "
                   "distractors. Seeded question selection within the shortest quartile of eligible slices per category.",
}
QA_EVIDENCE = (
    "Read <observational-memory> first and answer in one call when it provides clear evidence. "
    "Match the exact subject and the scope of the question, including the role or job title, team, organization, "
    "item, time period and specific event or trip when specified. Follow explicit aliases and clearly linked references. "
    "Verify qualifiers that identify the subject, such as who held a role and when. A conflicting qualifier "
    "invalidates that candidate, even if you could explain the mismatch in the answer. "
    "The speaker label names the author of the quote. First-person claims refer to that speaker and "
    "second-person claims refer to the addressee. Keep facts, counts and reactions with their actual subjects. "
    "For comparisons, ordering and calculations, require direct evidence for every required subject or operand "
    "in the asked scenario. An illustrative estimate answers a specific question only when the history explicitly "
    "ties it to the same scenario and every needed option. "
    "As of Question date, prefer the latest confirmed value for the same subject over initial states and plans. "
    "For dates, use the session where the matching event is dated. Express a relative date as its stated offset "
    "before or after the source date, preserving week or weekend granularity. Deduplicate events before counting. "
    "If the log hints at an answer but lacks detail, use read_session with its source label for long lists, "
    "assistant details or exact wording. Otherwise session_search for distinctive words likely to occur in the raw text. "
    "A person's name may appear only as the speaker label. If an initial search finds nothing and the log has a "
    "plausible clue, check its source or try an alternate evidence term. Reply exactly UNKNOWN if unsupported after searching. "
    "Give only the requested fact or concise list. Use the source terms for names, activities and items. "
    "For recommendations, use one to three concise personalized sentences grounded in verified preferences."
)
LOCOMO_INSTRUCTION = (
    "Answer the question from the supplied conversation evidence. Use the shortest exact answer "
    "supported. Resolve relative dates using the timestamp. If the evidence does not support "
    "the answer for the specified person, reply exactly UNKNOWN. No explanation."
    " Return only the requested phrase or a comma-separated list, omitting explanations and "
    "details that the question does not request. Write calendar days as <Month D, YYYY> and months as "
    "<Month YYYY>. For an event recalled as an offset from the conversation, keep the stated time unit and "
    "anchor the <offset> to the utterance date. Give just the calendar month or day when the evidence "
    "specifies that precision. Output plain text without the placeholder brackets."
)
LONGMEM_INSTRUCTION = (
    "Give a concise direct answer. For a first-person question, use the user's own history. For a current "
    "personal fact, report the latest supported value as of the question date, with its observation date if "
    "needed. For a request for advice, identify the user's relevant interests, resources and preparations by "
    "name and suggest how to use them. If current availability or location is missing, still give suitable "
    "types of options and how to find or verify them using the known preferences."
)


@dataclass
class History:
    id: str
    dataset: str
    sessions: list
    questions: list
    cutoff: str


def load_histories(cache):
    samples, manifest = locomo_data.load_samples(cache, download=False)
    sample = samples["conv-26"]
    conversation = sample["conversation"]
    sessions = []
    for n in range(1, 1 + sum(isinstance(v, list) for v in conversation.values())):
        name = f"session_{n}"
        messages = [
            {"role": "user" if m["speaker"] == conversation["speaker_a"] else "assistant",
             "content": m["text"], "speaker": m["speaker"], "dialogue_id": m["dia_id"],
             "caption": m.get("blip_caption") or ""}
            for m in conversation[name]
        ]
        sessions.append((name, conversation[f"{name}_date_time"], messages))
    questions = []
    held_out = {r["index"] for r in locomo_data.read_manifest("holdout")["questions"]
                if r["sample_id"] == "conv-26"}
    for category, count in LOCOMO_COUNTS.items():
        if category == 3:
            candidates = [i for i, q in enumerate(sample["qa"]) if q["category"] == 3 and i not in held_out]
        else:
            candidates = [r["index"] for r in manifest["questions"] if r["category"] == category]
        if len(candidates) < count:
            raise ValueError(f"Insufficient LoCoMo questions in category {category}.")
        candidates.sort(key=lambda i: locomo_data.order_key("economical", i))
        for index in candidates[:count]:
            item = sample["qa"][index]
            questions.append({"id": index, "category": item["category"],
                              "question": item["question"], "answer": item.get("answer", "")})
    yield History("conv-26", "locomo", sessions, questions, max(timestamp(s[1]) for s in sessions).isoformat())

    held_out = {r["question_id"] for r in longmemeval_data.read_manifest("holdout")["questions"]}
    dataset = longmemeval_data.read_dataset(cache / "longmemeval", download=False)
    for category in LONGMEM_CATEGORIES:
        candidates = []
        for q in dataset:
            qid = q["question_id"]
            if qid in held_out or longmemeval_data.category(q) != category:
                continue
            if len(q["answer_session_ids"]) >= LONGMEM_SESSIONS:
                continue
            selected = longmemeval_data.slice_sessions(q, limit=LONGMEM_SESSIONS)
            if sum(s["evidence"] for s in selected) == LONGMEM_SESSIONS:
                continue
            sessions = [(s["session_id"], s["date"], q["haystack_sessions"][s["index"]]) for s in selected]
            cutoff = timestamp(q["question_date"])
            if any(timestamp(date) > cutoff for _, date, _ in sessions):
                continue
            size = sum(len(m["content"].encode()) for _, _, messages in sessions for m in messages)
            candidates.append((size, qid, sessions, q, cutoff.isoformat()))
        # Choose from the shorter quartile using a fixed seed and metadata alone.
        short = sorted(candidates)[:max(1, len(candidates) // 4)]
        _, qid, sessions, q, cutoff = min(
            short, key=lambda c: longmemeval_data.order_key("economical", c[1]))
        question = {"id": qid, "category": category, "question": q["question"], "answer": q["answer"],
                    "date": q["question_date"]}
        yield History(qid, "longmemeval", sessions, [question], cutoff)


def import_history(rt, history):
    with closing(rt.store._connect()) as db, db:
        db.execute("BEGIN IMMEDIATE")
        for number, (source_id, date, messages) in enumerate(history.sessions, 1):
            sid = rt.store.create_session_in(db)["id"]
            turn, records = 0, []
            observed = timestamp(date).isoformat()
            for m in messages:
                role = m["role"]
                if role not in {"user", "assistant"}:
                    raise ValueError("Unsupported historical role.")
                if role == "user" or not turn:
                    turn += 1
                data = {"turn": turn, "history": {
                    "display_at": date, "observed_at": observed,
                    "source_session_id": source_id, "session_label": f"s{number}",
                    "speaker": m.get("speaker", role.title()), "dialogue_id": m.get("dialogue_id", ""),
                    "caption": m.get("caption", ""),
                }}
                if role == "user":
                    data["content"] = m["content"]
                else:
                    data["message"] = {"role": role, "content": m["content"]}
                records.append((f"{role}/message", data))
            rt.store.append_in(db, sid, records)
    return rt.memory.index_history()


def describe(rt, history, indexed):
    return {"history_id": history.id, "dataset": history.dataset, "sessions": len(history.sessions),
            "messages": sum(len(s[2]) for s in history.sessions), "indexed_messages": indexed,
            "observer_batches_planned": rt.memory.pending_batches(history_cutoff=history.cutoff),
            "questions": [{"id": q["id"], "category": q["category"]} for q in history.questions]}


def plan(histories):
    with TemporaryDirectory(prefix="friday-memory-plan-") as tmp:
        descriptions = []
        for n, history in enumerate(histories):
            rt = Runtime(Path(tmp) / str(n), workspace=Path(tmp) / "workspace")
            descriptions.append(describe(rt, history, import_history(rt, history)))
        return descriptions


def event_rows(events, name):
    return [e["data"] for e in events if e["type"] == name]


def abstention_category(category):
    return category in {5, "abstention"}


async def answer(rt, history, question):
    from friday_agent.replay import read_session_events, replay

    sid = rt.store.create_session(history_cutoff=history.cutoff)["id"]
    profile = rt.memory.initial_prefix(sid)
    suffix = LOCOMO_INSTRUCTION if history.dataset == "locomo" else LONGMEM_INSTRUCTION
    prefix = static_prefix(profile) + "\n\n" + QA_EVIDENCE + "\n" + suffix
    rt.store.append_many(sid, [("system/message", {"slot": "SYSTEM_STATIC", "content": prefix,
                                                  "observation_sources": profile["observation_sources"]})])
    prompt = question["question"]
    date = question.get("date")
    if date:
        prompt += f"\nQuestion date: {display_date(calendar_date(date))}"
    status = await rt.run_turn(sid, prompt, memory_qa=SEARCH_CALLS, question_date=date,
                               history_cutoff=history.cutoff)
    events = read_session_events(rt.store.path, sid)
    verified = replay(events)
    steps = event_rows(events, "step/start")
    if any(s["request"]["messages"][0]["content"] != prefix for s in steps):
        raise ValueError("Benchmark system prefix changed during QA.")
    final = event_rows(events, "assistant/message")
    prediction = final[-1]["message"]["content"] if status == "completed" else ""
    unknown = prediction.strip() == "UNKNOWN"
    expected_unknown = abstention_category(question["category"])
    f1, exact = score.answer_score(score.words(prediction), score.words(str(question["answer"])),
                                   unknown, 5 if expected_unknown else 0, status != "completed")
    attempts = event_rows(events, "assistant/attempt")
    calls = Counter(e["name"] for e in event_rows(events, "tool/call"))
    return {"id": question["id"], "category": question["category"], "status": status,
            "strict_unknown": unknown, "expected_unknown": expected_unknown,
            "token_f1": None if expected_unknown else f1, "exact_match": None if expected_unknown else bool(exact),
            "strict_abstention": bool(exact) if expected_unknown else None,
            "requests": len(steps), "tools": {name: calls[name] for name in ("read_session", "session_search")},
            "usage": score.usage([(e.get("usage") or {}) for e in final + attempts]),
            "replay": {key: verified[key] for key in (
                "verified", "recorded_requests_checked", "tool_results_replayed", "projection_sha256",
            )}}


def observer_summary(receipts):
    return {kind: {"receipts": len(rows), "errors": dict(Counter(r["error"] for r in rows if r.get("error"))),
                   "usage": score.usage([r.get("usage") or {} for r in rows])}
            for kind in ("observer", "reflector") if (rows := [r for r in receipts if r["kind"] == kind])}


def summarize(histories):
    result = {}
    for dataset in ("locomo", "longmemeval"):
        rows = [q for history in histories if history["dataset"] == dataset for q in history["results"]]
        expected = [q for history in histories if history["dataset"] == dataset for q in history["questions"]]
        answerable = [q for q in rows if not q["expected_unknown"]]
        result[dataset] = {"expected": len(expected), "recorded": len(rows),
                           "completed": sum(q["status"] == "completed" for q in rows),
                           "answerable_n": sum(not abstention_category(q["category"]) for q in expected),
                           "strict_abstention_correct": sum(q["strict_abstention"] is True for q in rows),
                           "strict_abstention_n": sum(abstention_category(q["category"]) for q in expected),
                           "answerable_false_abstention": sum(q["strict_unknown"] for q in answerable),
                           "answerable_f1": mean(q["token_f1"] for q in answerable) if answerable else None,
                           "answerable_exact": sum(q["exact_match"] for q in answerable)}
        if dataset == "locomo":
            result[dataset]["score"] = score.avg(
                q["strict_abstention"] if q["expected_unknown"] else q["token_f1"] for q in rows)
            result[dataset]["exact_match"] = score.avg(
                q["strict_abstention"] if q["expected_unknown"] else q["exact_match"] for q in rows)
    return result


def write_output(path, report):
    target = path.with_name(path.name + ".tmp")
    target.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    target.replace(path)


async def evaluate(histories, state, output, provider, *, memory_calls=None):
    def checkpoint():
        report["ledger"] = {phase: totals(provider.ledger, phase)
                            for phase in ("memory/observer", "memory/reflector", "memory/qa", "")}
        report["ceiling_reached"] = report["ledger"][""]["calls"] >= provider.limit
        report["summary"] = summarize(report["histories"])
        write_output(output, report)

    report = {"schema": 1, "global_call_ceiling": HARD_LIMIT, "admission_ceiling": provider.limit,
              "memory_call_ceiling": provider.limit if memory_calls is None else memory_calls,
              "selection": SELECTION,
              "search_calls_per_question": SEARCH_CALLS, "longmemeval_sessions_per_question": LONGMEM_SESSIONS,
              "data_sha256": {"locomo": locomo_data.read_manifest()["sha256"],
                              "longmemeval": longmemeval_data.SHA256},
              "scoring": "offline-token-overlap-and-exact-UNKNOWN", "histories": []}
    for history in histories:
        rt = Runtime(state / history.id, provider=provider, observer_provider=provider,
                     workspace=state / "workspaces" / history.id)
        result = {**describe(rt, history, import_history(rt, history)), "results": []}
        report["histories"].append(result)
        try:
            provider.phase = "memory/observer"
            await rt.memory.observe(provider, history_cutoff=history.cutoff)
            provider.phase = "memory/reflector"
            await rt.memory.reflect(provider)
            result["build"] = "completed"
        except Exception as exc:
            result["build"] = "failed"
            result["build_error"] = type(exc).__name__
        result["observation"] = observer_summary(rt.memory.receipts())
        prefix = rt.memory.current_prefix()
        result["observation_chars"] = len(prefix["observational-memory"])
        result["observation_sources"] = len(prefix["observation_sources"])
        checkpoint()
        for question in history.questions:
            provider.phase = "memory/qa"
            try:
                row = await answer(rt, history, question)
            except Exception as exc:
                row = {"id": question["id"], "category": question["category"], "status": "error",
                       "error": type(exc).__name__, "strict_unknown": False,
                       "expected_unknown": abstention_category(question["category"]),
                       "token_f1": 0.0, "exact_match": False, "strict_abstention": False}
            result["results"].append(row)
            checkpoint()
    return report


async def run(args, histories):
    provider = BudgetProvider(live_provider(), args.ledger, limit=args.limit)
    try:
        other_calls = totals(args.ledger)["calls"] - totals(args.ledger, "memory/")["calls"]
        provider.limit = min(provider.limit, other_calls + args.memory_calls)
        return await evaluate(histories, args.state, args.output, provider, memory_calls=args.memory_calls)
    finally:
        await provider.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=locomo_data.DATA_DIR)
    parser.add_argument("--plan", action="store_true", help="inspect dataset selection and batches offline")
    parser.add_argument("--state", type=Path, help="fresh private ledger and workspace directory")
    parser.add_argument("--output", type=Path, help="sanitized report path")
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    parser.add_argument("--limit", type=int, default=HARD_LIMIT, help="shared ledger ceiling including other suites")
    parser.add_argument("--memory-calls", type=int, default=MEMORY_CALL_LIMIT,
                        help="maximum total Memory API calls in the shared ledger")
    args = parser.parse_args()
    if not args.plan:
        if args.state is None or args.output is None:
            parser.error("live evaluation requires --state and --output")
        if not 1 <= args.limit <= HARD_LIMIT or not 1 <= args.memory_calls <= HARD_LIMIT:
            parser.error("call ceilings must be within the shared API call budget")
        check_live_config(parser)
    try:
        histories = list(load_histories(args.cache))
    except FileNotFoundError as exc:
        parser.error(f"Missing dataset: {exc.filename}. Populate the pinned evaluation cache or pass --cache.")
    if args.plan:
        print(json.dumps({"selection": SELECTION, "histories": plan(histories)}, indent=2))
        return
    if args.output.exists():
        parser.error("choose a fresh report path")
    args.state.mkdir(parents=True, mode=0o700, exist_ok=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = asyncio.run(run(args, histories))
    print(json.dumps(report["summary"], indent=2))
    return int(not all(h["build"] == "completed" and all(r["status"] == "completed" for r in h["results"])
                       for h in report["histories"]))


if __name__ == "__main__":
    raise SystemExit(main())
