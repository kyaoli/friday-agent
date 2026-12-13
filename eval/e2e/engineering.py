"""One frozen round of paired engineering tasks, with independent artifact and process checks."""
import asyncio
from itertools import combinations
import json
import os
import shutil
import subprocess
from time import monotonic

from . import context_team, issues, isolated, paired, recovery, relay
from ..live_budget import LIVE_MODEL, live_provider, totals

GROUPS = {"issues": issues.IDS, "documents": context_team.LONG, "team": context_team.TEAM,
          "recovery": recovery.IDS}
TASKS = {task: group for group, ids in GROUPS.items() for task in ids}
RULES = ("\n\nStay in this workspace. Do not install packages or use the network. "
         "You have at most 20 model calls in total, including subagents, restarts and your "
         "final answer. Finish with a brief summary of the result.")


class EngineeringProvider(paired.PairedProvider):
    phase_limit = 20


def suite(task):
    return {"issues": issues, "documents": context_team, "team": context_team,
            "recovery": recovery}[TASKS[task]]


def freeze(root):
    repo = paired.snapshot(root)
    (root / ".gitignore").write_text("/*\n!/.gitignore\n!/report.json\n!/plan.json\n")
    prompts = {}
    for task in TASKS:
        source = root / "inputs" / task
        source.mkdir(parents=True)
        prompts[task] = suite(task).prepare(task, source) + RULES
        for arm in paired.ARMS:
            shutil.copytree(source, root / task / arm / "workspace")
    paired.save(root / "prompts.json", prompts)
    paired.save(root / "plan.json", dict(suite="engineering", tasks=TASKS,
                sources={**issues.SOURCES, **context_team.SOURCES}, recovery=recovery.CASES,
                model=LIVE_MODEL, temperature=0, thinking=False, nanobot="0.4.2", arms=paired.ARMS,
                timeout=paired.TIMEOUT, parallel_pairs=paired.PAIRS_IN_FLIGHT,
                calls_per_arm=EngineeringProvider.phase_limit, ceiling=EngineeringProvider.ceiling,
                git_base=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()))
    return prompts


def parallel(arm, state):
    # Both arms: completed, distinct delegated prompts with overlapping execution intervals.
    if arm == "nanobot":
        trace = state / "result/children.json"
        if not trace.exists():
            return False
        spans = [(t["id"], t["task"].strip(), t["running_at"], t["finished_at"])
                 for t in json.loads(trace.read_text()) if t["state"] == "done" and t["replies"]
                 and t["running_at"] is not None and t["finished_at"] is not None]
    else:
        store = paired.Store(state / "sessions.sqlite3")
        spans = []
        for session in store.list_sessions():
            sid = session["id"]
            if not sid.startswith("sub_"):
                continue
            events = paired.read_session_events(store.path, sid)
            prompt = next((e["data"]["content"] for e in events if e["type"] == "user/message"), "")
            starts = {e["data"]["turn"]: e["ts"] for e in events if e["type"] == "turn/start"}
            for e in events:
                if e["type"] == "turn/end" and e["data"]["status"] == "completed":
                    spans.append((sid, prompt.strip(), starts[e["data"]["turn"]], e["ts"]))
    return any(a[0] != b[0] and a[1] != b[1] and max(a[2], b[2]) < min(a[3], b[3])
               for a, b in combinations(spans, 2))


def process_checks(task, arm, directory):
    state = directory / "state"
    if task in context_team.TEAM:
        return {"parallel": parallel(arm, state)}
    if task in recovery.IDS:
        path = state / "interrupted.json"
        previous = json.loads(path.read_text()) if path.exists() else []
        rows = recovery.journal(directory / "workspace")
        return {"interrupted": bool(previous) and previous[-1][0] == recovery.CASES[task][2],
                "preserved_at_restart": bool(previous) and previous == rows[:len(previous)],
                "restarted": (state / "restarted.json").exists()}
    return {}


async def execute(provider, task, arm, workspace, state, prompt, errors):
    if arm == "friday" and task not in recovery.IDS:
        return await paired.friday(provider, workspace, state, prompt)
    async with relay.endpoint(provider, errors) as socket:
        if task in recovery.IDS:
            evidence = {}
            result = await recovery.interrupt(task, arm, workspace, state, prompt, socket,
                                              provider.phase_limit, evidence)
            if evidence.get("restarted"):
                paired.save(state / "restarted.json", result)
            return result
        return await isolated.launch(workspace, state, prompt, socket, limit=provider.phase_limit)


async def attempt(root, task, arm, prompt):
    directory = root / task / arm
    state = directory / "state"
    workspace = directory / "workspace"
    state.mkdir()
    ledger = root / "calls.sqlite3"
    provider = EngineeringProvider(live_provider(), ledger, task, arm)
    errors = []
    start = monotonic()
    try:
        async with asyncio.timeout(paired.TIMEOUT):
            result = await execute(provider, task, arm, workspace, state, prompt, errors)
    except Exception as exc:
        result = {"completed": False, "status": type(exc).__name__, "tools": None}
    finally:
        elapsed = round(monotonic() - start, 3)
        await provider.close()
    if arm == "friday":
        result.update(paired.audit_friday(state))
    usage = totals(ledger, provider.phase)
    startup = round(provider.first_request - start, 3) if provider.first_request is not None else None
    checks = await asyncio.to_thread(suite(task).grade, task, workspace)
    process = process_checks(task, arm, directory)
    artifact = all(checks.values())
    passed = artifact and result["completed"] and all(process.values())
    row = dict(task=task, arm=arm, category=TASKS[task], **result, seconds=elapsed, startup=startup,
               usage=usage, cache_hits=provider.cache_hits, checks=checks, process=process,
               relay_errors=errors, artifact=artifact, passed=passed)
    paired.save(directory / "score.json", row)
    print(task, arm, result["status"], artifact, process, usage["calls"], elapsed, flush=True)
    return row


def categories(rows):
    return {group: paired.summary([r for r in rows if r["category"] == group]) for group in GROUPS}


async def run(root):
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    os.environ.update(FRIDAY_MCP_CONFIG="", FRIDAY_OBSERVER="0",
                      FRIDAY_BWRAP_UNSHARE_NET="1", PYTHON_DOTENV_DISABLED="1")
    prompts = freeze(root)
    slots = asyncio.Semaphore(paired.PAIRS_IN_FLIGHT)

    async def pair(index, task):
        async with slots:
            order = paired.ARMS if index % 2 == 0 else paired.ARMS[::-1]
            return await asyncio.gather(*(attempt(root, task, arm, prompts[task]) for arm in order))

    pairs = await asyncio.gather(*(pair(i, task) for i, task in enumerate(TASKS)))
    rows = [row for group in pairs for row in group]
    report = dict(rows=rows, summary=paired.summary(rows), categories=categories(rows),
                  ledger=totals(root / "calls.sqlite3"))
    paired.save(root / "report.json", report)
    print(json.dumps(report["summary"], indent=2))
    return 0
