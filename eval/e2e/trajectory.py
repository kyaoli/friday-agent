"""Analyze tool behavior in a saved Friday sessions.sqlite3 without rerunning tools or models."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from itertools import groupby
import json
from pathlib import Path
import sqlite3

from friday_agent.replay import read_session_events, replay


def sessions(path):
    """Read each session from its own snapshot in a closed Friday ledger."""
    path = Path(path).resolve()
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        return {
            sid: read_session_events(path, sid)
            for (sid,) in db.execute("SELECT id FROM sessions ORDER BY id")
        }


def actions(events):
    """Pair committed calls with their results, including synthetic unknowns after repair."""
    calls = {}
    for e in events:
        data = e["data"]
        if e["type"] == "tool/call":
            calls[data["turn"], data["step"], data["call_id"]] = data
        elif e["type"] == "tool/result":
            call = calls[data["turn"], data["step"], data["call_id"]]
            try:
                args = json.loads(call["arguments"])
            except ValueError:
                args = call["arguments"]
            yield dict(
                seq=e["seq"],
                name=call["name"],
                args=args,
                status=data["status"],
                turn=data["turn"],
                step=data["step"],
                content=data["content"],
            )


def metrics(traces):
    """Count within-session repeats and immediate successors, including queued calls."""
    counts = Counter()
    post = Counter()
    for trace in traces.values():
        seen = set()
        for i, a in enumerate(trace):
            counts["tools"] += 1
            counts[a["status"]] += 1
            signature = a["name"], json.dumps(a["args"], sort_keys=True)
            if signature in seen:
                counts["repeat"] += 1
                if a["status"] != "completed":
                    counts["repeat_unsuccessful"] += 1
            seen.add(signature)
            if a["status"] == "completed":
                continue
            if i + 1 == len(trace):
                post["no_further_tool"] += 1
            else:
                b = trace[i + 1]
                if (a["turn"], a["step"]) == (b["turn"], b["step"]):
                    post["already_queued"] += 1
                elif b["name"] != a["name"]:
                    post["switch_tool"] += 1
                else:
                    post["retry_same" if b["args"] == a["args"] else "change_args"] += 1
    return dict(counts), dict(post)


def answer_of(events):
    if not events or events[-1]["type"] != "turn/end" or events[-1]["data"]["status"] != "completed":
        return ""
    for e in reversed(events):
        if e["type"] == "assistant/message":
            msg = e["data"]["message"]
            return "" if msg.get("tool_calls") else (msg.get("content") or "").strip()
        if e["type"] == "turn/start":
            break
    return ""


def reactions(events):
    """Skip queued calls; only follow a restart across an interrupted turn boundary."""
    ends = {e["data"]["turn"]: e["data"]["status"] for e in events if e["type"] == "turn/end"}
    batches = [list(group) for _, group in groupby(actions(events), key=lambda a: (a["turn"], a["step"]))]
    for i, batch in enumerate(batches):
        turn = batch[0]["turn"]
        last = turn + 1 if ends.get(turn) == "interrupted" else turn
        later = batches[i + 1][0] if i + 1 < len(batches) and batches[i + 1][0]["turn"] <= last else None
        for a in batch:
            if a["status"] == "completed":
                continue
            if later is None:
                reaction = "answer" if ends.get(last) == "completed" else "no_answer"
            elif a["name"] != later["name"]:
                reaction = "switch"
            elif a["args"] != later["args"]:
                reaction = "change_args"
            else:
                reaction = "retry_same"
            yield dict(seq=a["seq"], status=a["status"], reaction=reaction,
                       next_seq=later["seq"] if later else None,
                       next_status=later["status"] if later else None)


def analyze(path):
    histories = sessions(path)
    outcomes = defaultdict(Counter)
    for events in histories.values():
        replay(events)
        for row in reactions(events):
            outcomes[row["status"]][row["reaction"]] += 1
    tools, immediate = metrics({sid: list(actions(events)) for sid, events in histories.items()})
    return dict(sessions=len(histories), tools=tools, immediate=immediate, next_decision=outcomes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path)
    print(json.dumps(analyze(parser.parse_args().ledger), indent=2))
