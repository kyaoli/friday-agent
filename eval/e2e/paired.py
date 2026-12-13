"""Frozen, single-pass comparison of Friday and the official nanobot agent."""

import asyncio
from collections import Counter
import json
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
from time import monotonic

from friday_agent.replay import read_session_events, replay
from friday_agent.runtime import Runtime
from friday_agent.store import Store
from ..live_budget import BudgetProvider, LIVE_MODEL, live_provider, totals
from . import exercises, isolated, relay

ARMS = ("friday", "nanobot")
TIMEOUT = 300
PAIRS_IN_FLIGHT = 4
RULES = ("\n\nWork only in this directory. Do not install packages, use the network, edit tests, "
         "or use external files. You have at most 10 model calls including the final response. "
         "Finish with a brief summary of changes and test results.")


class PairedProvider(BudgetProvider):
    """One atomic ledger for both arms, including nested calls and retries."""
    ceiling = 800
    phase_limit = 10

    def __init__(self, base, ledger, task, arm):
        super().__init__(base, ledger, limit=self.ceiling)
        self.phase = f"paired/{task}/{arm}"
        self.cache_hits = 0
        self.first_request = None
        self.trace = ledger.parent / task / arm / "requests.jsonl"

    async def stream(self, request):
        if self.first_request is None:
            self.first_request = monotonic()
        with self.trace.open("a") as stream:
            print(json.dumps(request), file=stream)
        async for chunk in super().stream(request):
            usage = chunk.get("usage") or {}
            self.cache_hits += usage.get("prompt_cache_hit_tokens",
                                         (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)) or 0
            yield chunk


async def friday(provider, workspace, state, prompt, *, resume=False):
    runtime = Runtime(state, provider=provider, workspace=workspace, sandbox="bubblewrap",
                      approval="never", model=LIVE_MODEL)
    runtime.observe_at_end = False
    if resume:
        sid, = (s["id"] for s in runtime.store.list_sessions() if not s["id"].startswith("sub_"))
    else:
        sid = runtime.store.create_session()["id"]
    with runtime.claim(sid, prompt, team_step_limit=provider.phase_limit) as engine:
        engine.max_steps = provider.phase_limit
        engine.max_attempts = 1
        engine.model_timeout = 120
        status = await engine.run(sid, prompt)
    last = next((e["data"]["message"] for e in reversed(runtime.store.events(sid))
                 if e["type"] == "assistant/message"), {})
    answered = bool((last.get("content") or "").strip()) and not last.get("tool_calls")
    return {"completed": status == "completed" and answered, "status": status}


def audit_friday(state):
    store = Store(state / "sessions.sqlite3")
    sessions = store.list_sessions()
    verified = tools = 0
    for session in sessions:
        events = read_session_events(store.path, session["id"])
        tools += sum(e["type"] == "tool/call" for e in events)
        try:
            verified += int(replay(events)["verified"])
        except ValueError:
            pass
    return {"tools": tools, "sessions": len(sessions), "verified": verified}


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


async def attempt(root, task, arm, prompt):
    directory = root / task / arm
    state = directory / "state"
    workspace = directory / "workspace"
    state.mkdir()
    ledger = root / "calls.sqlite3"
    provider = PairedProvider(live_provider(), ledger, task, arm)
    errors = []
    start = monotonic()
    try:
        async with asyncio.timeout(TIMEOUT):
            if arm == "friday":
                result = await friday(provider, workspace, state, prompt)
            else:
                async with relay.endpoint(provider, errors) as socket:
                    result = await isolated.launch(workspace, state, prompt, socket)
    except Exception as exc:
        result = {"completed": False, "status": type(exc).__name__, "tools": None}
    finally:
        elapsed = round(monotonic() - start, 3)
        await provider.close()
    if arm == "friday":
        result.update(audit_friday(state))
    usage = totals(ledger, provider.phase)
    startup = round(provider.first_request - start, 3) if provider.first_request is not None else None
    checks = await asyncio.to_thread(exercises.grade, task, workspace)
    artifact = all(checks.values())
    row = dict(task=task, arm=arm, difficulty=exercises.DIFFICULTY[task], **result,
               seconds=elapsed, startup=startup, usage=usage, cache_hits=provider.cache_hits, checks=checks,
               relay_errors=errors, artifact=artifact, passed=artifact and result["completed"])
    save(directory / "score.json", row)
    print(task, arm, result["status"], checks, usage["calls"], elapsed, flush=True)
    return row


def summary(rows):
    out = {}
    for arm in ARMS:
        group = [r for r in rows if r["arm"] == arm]
        usage = Counter()
        for row in group:
            usage.update(row["usage"])
        out[arm] = dict(n=len(group), usage=dict(usage),
                        seconds=round(sum(r["seconds"] for r in group), 3),
                        post_start_seconds=round(sum(r["seconds"] - r["startup"] for r in group), 3)
                        if all(r.get("startup") is not None for r in group) else None,
                        median_seconds=median(r["seconds"] for r in group),
                        **{k: sum(r.get(k) or 0 for r in group) for k in
                           ("completed", "artifact", "passed", "tools", "sessions", "verified", "cache_hits")})
    by_id = {(r["task"], r["arm"]): r for r in rows}
    ids = list(dict.fromkeys(r["task"] for r in rows))
    if len(by_id) != len(rows) or len(rows) != len(ids) * 2:
        raise ValueError("Pairs missing or duplicated")
    for key in ("passed", "artifact"):
        pair = {"both": [], "friday": [], "nanobot": [], "neither": []}
        for task in ids:
            won = [arm for arm in ARMS if by_id[task, arm][key]]
            label = "both" if len(won) == 2 else won[0] if won else "neither"
            pair[label].append(task)
        out[key] = pair
    return out


def snapshot(root):
    # Copy the effective source (including uncommitted files), not user configs or traces.
    repo = Path(__file__).resolve().parents[2]
    for name in ("src", "eval", "tests"):
        shutil.copytree(repo / name, root / "snapshot" / name,
                        ignore=shutil.ignore_patterns("__pycache__", "results", "*.pyc"), symlinks=True)
    for name in ("uv.lock", "pyproject.toml"):
        shutil.copy2(repo / name, root / "snapshot" / name)
    sdk = isolated.SDK
    if not (sdk / "nanobot_ai-0.4.2.dist-info").is_dir():
        raise RuntimeError("Install nanobot-ai 0.4.2 in the benchmark SDK directory before running")
    (root / "snapshot" / "nanobot-packages.txt").write_text(
        "\n".join(sorted(path.name for path in sdk.glob("*.dist-info"))) + "\n")
    return repo


def freeze(root):
    repo = snapshot(root)
    prompts = {}
    for task in exercises.IDS:
        for arm in ARMS:
            workspace = root / task / arm / "workspace"
            workspace.mkdir(parents=True)
            prompt = exercises.prepare(task, workspace) + RULES
            if prompts.setdefault(task, prompt) != prompt:
                raise ValueError("Inputs differ")
    save(root / "prompts.json", prompts)
    save(root / "plan.json", dict(source=exercises.SOURCE, tasks=exercises.DIFFICULTY,
         model=LIVE_MODEL, temperature=0, thinking=False, nanobot="0.4.2", arms=ARMS, timeout=TIMEOUT,
         parallel_pairs=PAIRS_IN_FLIGHT, calls_per_arm=PairedProvider.phase_limit,
         ceiling=PairedProvider.ceiling, git_base=subprocess.check_output(
             ["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()))
    return prompts


async def run(root):
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    os.environ.update(FRIDAY_MCP_CONFIG="", FRIDAY_OBSERVER="0",
                      FRIDAY_BWRAP_UNSHARE_NET="1", PYTHON_DOTENV_DISABLED="1")
    prompts = freeze(root)
    slots = asyncio.Semaphore(PAIRS_IN_FLIGHT)

    async def pair(index, task):
        async with slots:
            order = ARMS if index % 2 == 0 else ARMS[::-1]
            return await asyncio.gather(*(attempt(root, task, arm, prompts[task]) for arm in order))

    pairs = await asyncio.gather(*(pair(i, task) for i, task in enumerate(exercises.IDS)))
    rows = [row for group in pairs for row in group]
    report = dict(rows=rows, summary=summary(rows), ledger=totals(root / "calls.sqlite3"))
    save(root / "report.json", report)
    print(json.dumps(report["summary"], indent=2))
    return 0
