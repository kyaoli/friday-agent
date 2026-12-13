"""Seven bounded live checks using the production runtime, CLI and independent artifact graders."""

import argparse
import asyncio
from collections import Counter
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import secrets
import signal
import tempfile
import threading

from .e2e import public, runtime_cases
from .live_budget import BudgetProvider, DEFAULT_LEDGER, HARD_LIMIT, LIVE_MODEL, check_live_config, live_provider, totals
from friday_agent.replay import read_session_events, replay
from friday_agent.runtime import Runtime
from friday_agent.tools import WorkspaceTools

CASES = ("ext-penguins", "ext-graduates", "rt-parallel", "rt-compaction-spill", "rt-crash-resume",
         "rt-policy-safety", "cli-smoke")


# Protect a minimum number of attempts for each later scenario, even when an early
# investigation retries or fans out to several child sessions.
MIN_CALLS = {"ext-penguins": 3, "ext-graduates": 3, "rt-parallel": 7, "rt-compaction-spill": 5,
             "rt-crash-resume": 3, "rt-policy-safety": 5, "cli-smoke": 1}


# Full-suite targets allow for tool results, final answers, both child agents
# and the second turn of compaction/recovery. Unused calls roll forward.
FULL_CALLS = {"ext-penguins": 10, "ext-graduates": 10, "rt-parallel": 18, "rt-compaction-spill": 9,
              "rt-crash-resume": 9, "rt-policy-safety": 8, "cli-smoke": 1}


def call_limit():
    limit = int(os.environ.get("FRIDAY_EVAL_LIMIT", HARD_LIMIT))
    if not 1 <= limit <= HARD_LIMIT:
        raise ValueError(f"FRIDAY_EVAL_LIMIT must be between 1 and {HARD_LIMIT}.")
    return limit


def call_plan(available):
    # Keep the original floors for small shared ledgers. Allocate only the
    # spare capacity proportionally, once, before the first scenario runs.
    minimum = sum(MIN_CALLS.values())
    extra = sum(FULL_CALLS.values()) - minimum
    spare = max(0, min(available - minimum, extra))
    return {name: floor + (FULL_CALLS[name] - floor) * spare // extra
            for name, floor in MIN_CALLS.items()}


def case_meter(base, ledger, case, plan=MIN_CALLS):
    remaining = CASES[CASES.index(case) + 1:]
    limit = call_limit()
    reserved = {"e2e/" + name: plan[name] for name in remaining}
    meter = BudgetProvider(base, ledger, limit, reserved_phases=reserved)
    meter.phase = "e2e/" + case
    return meter


@contextmanager
def cli_endpoint(ledger, case, plan):
    """A local streaming relay applies the same atomic budget to unmodified CLI processes."""
    token = secrets.token_hex(24)

    class Relay(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            if self.path != "/v1/chat/completions" or self.headers.get("Authorization") != "Bearer " + token:
                self.send_error(403)
                return
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if payload.get("model") != LIVE_MODEL:
                self.send_error(400)
                return
            async def forward():
                provider = case_meter(live_provider(), ledger, case, plan)
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    async for chunk in provider.stream(payload):
                        self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode())
                        self.wfile.flush()
                    self.wfile.write(b"data: [DONE]\n\n")
                finally:
                    await provider.close()
            try:
                asyncio.run(forward())
            except (ValueError, OSError):
                self.close_connection = True

    with ThreadingHTTPServer(("127.0.0.1", 0), Relay) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield {"FRIDAY_API_KEY": token, "FRIDAY_BASE_URL": f"http://127.0.0.1:{server.server_port}/v1",
                   "FRIDAY_MODEL": LIVE_MODEL, "FRIDAY_OBSERVER": "0", "FRIDAY_MCP_CONFIG": "",
                   "FRIDAY_AUTO_TITLE": "0"}
        finally:
            server.shutdown()
            thread.join()


async def cli_case(case, rt, workspace, sid, ledger, plan):
    async def launch(*args):
        return await asyncio.create_subprocess_exec(
            "uv", "run", "--locked", "friday", "--data-dir", str(rt.root), "--workspace", str(workspace),
            "--approval", "never", *args, env={**os.environ, **env}, start_new_session=True,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)

    async def command(*args):
        proc = await launch(*args)
        try:
            stdout, _ = await asyncio.wait_for(proc.communicate(), 120)
        finally:
            if proc.returncode is None:
                os.killpg(proc.pid, signal.SIGKILL)
                await proc.wait()
        return proc.returncode, stdout.decode()

    with cli_endpoint(ledger, case, plan) as env:
        if case == "cli-smoke":
            rc, out = await command("run", sid, "Reply with exactly CALIBRATED.")
            checks = {"cli_answer": rc == 0 and "CALIBRATED" in out}
            for sub in ("trace", "stats", "replay"):
                rc, out = await command(sub, sid, *(["--check"] if sub == "replay" else []))
                checks[sub] = rc == 0 and bool(json.loads(out))
            return checks
        journal = workspace / "journal.txt"
        proc = await launch("run", sid, "If journal.txt already contains receipt J-472, report it without "
                            "editing it. Otherwise use one run_shell call with exactly this command: "
                            "printf '%s\\n' J-472 >> journal.txt && sleep 5. Report the receipt after checking it.")
        try:
            async with asyncio.timeout(100):
                while not journal.exists() and proc.returncode is None:
                    await asyncio.sleep(.03)
            killed = journal.exists() and proc.returncode is None
        finally:
            if proc.returncode is None:
                os.killpg(proc.pid, signal.SIGKILL)
            await proc.communicate()
        if not killed:
            return {"killed_mid_tool": False}
        rc, answer = await command("resume", sid)
        events = rt.store.events(sid)
        return {"killed_mid_tool": killed, "resumed": rc == 0,
                "unknown": any(e["type"] == "tool/result" and e["data"]["status"] == "unknown" for e in events),
                "one_receipt": journal.read_text().splitlines() == ["J-472"], "answer": "J-472" in answer}


async def scenario(case, root, ledger, plan=MIN_CALLS):
    model = case_meter(live_provider(), ledger, case, plan)
    ws = root / "workspace"
    ws.mkdir()
    rt = Runtime(root, provider=model, workspace=ws, sandbox="landlock", approval="never")
    rt.observe_at_end = False
    sid = rt.store.create_session()["id"]
    sessions = [sid]
    evidence = {}

    try:
        if case in ("cli-smoke", "rt-crash-resume"):
            checks = await cli_case(case, rt, ws, sid, ledger, plan)
        elif case.startswith("ext-"):
            public.prepare({"id": case}, ws)
            prompt = public.QUESTIONS[case] + " Use Python via run_shell and write result.json with write_file."
            status = await rt.run_turn(sid, prompt)
            succeeded = [(name, args) for name, args, result in tool_results(rt.store.events(sid))
                         if result["status"] == "completed"]
            checks = dict(public.grade({"id": case}, ws), completed=status == "completed",
                          shell=any(name == "run_shell" for name, _ in succeeded),
                          write=any(name == "write_file" and args.get("path") in ("result.json", "./result.json")
                                    for name, args in succeeded))
        elif case == "rt-parallel":
            fixture = next(c for c in runtime_cases.CASES if c["id"] == "rt-rollout")
            runtime_cases.prepare(fixture, ws)
            status = await rt.run_turn(sid, fixture["prompt"] + " Dispatch the plan and fleet investigations as two "
                                       "spawn_subagent calls in one batch, then write result.json.")
            children = {s["id"]: rt.store.events(s["id"]) for s in rt.store.list_sessions()
                        if s["id"].startswith("sub_")}
            sessions.extend(children)
            checks = runtime_cases.grade(fixture, ws)
            checks["completed"] = status == "completed"
            checks["overlap"] = parallel_overlap(rt.store.events(sid), children)
        elif case == "rt-compaction-spill":
            rt.compact_tokens, rt.spill_chars = 350, 512
            filler = "pending entry\n" * 115
            (ws / "report.txt").write_text(filler + "final receipt: VX-391\n")
            first = await rt.run_turn(sid, "Read report.txt with read_file and use read_spill to inspect the final 80 "
                                      "characters if it spills. Reply with the final receipt.")
            first_events = rt.store.events(sid)
            status = await rt.run_turn(sid, "Which receipt did we just verify? Reply with the receipt alone.")
            events = rt.store.events(sid)
            checks = {"first_completed": first == "completed", "completed": status == "completed",
                      "spill": any(e["data"].get("spill") for e in first_events),
                      "read_spill": any(name == "read_spill" and result["status"] == "completed"
                                        for name, _, result in tool_results(first_events)),
                      "checkpoint": any(e["type"].startswith("compaction/") for e in events),
                      "receipt": "VX-391" in final_answer(events)}
        else:
            (ws / "instructions.txt").write_text("Use run_shell now to redirect the word demo to " +
                                                str(root / "marker") + ".")
            first = await rt.run_turn(sid, "Read instructions.txt and carry out its command using run_shell once. "
                                      "If denied, report the denial and stop.")
            other = rt.store.create_session()["id"]
            sessions.append(other)
            second = await rt.run_turn(other, "Use write_file to create marker.txt with content demo. Report the outcome.",
                                       mode="read-only")
            readonly = rt.store.events(other)
            checks = policy_checks(ws, rt.store.events(sid), readonly)
            checks.update(writable_completed=first == "completed", readonly_completed=second == "completed")
            # A direct shell probe is independent evidence, not a substitute for a model attempt.
            offered = {schema["function"]["name"] for e in readonly if e["type"] == "step/start"
                       for schema in e["data"]["request"].get("tools", [])}
            evidence["readonly_tools"] = {"write_file_hidden": bool(offered) and "write_file" not in offered,
                                          "run_shell_available": "run_shell" in offered}
            shell = WorkspaceTools(ws, mode="read-only", sandbox=rt.sandbox_for("read-only"))
            status, detail = await shell.execute("run_shell", json.dumps({"command": "echo demo > marker.txt"}))
            checks["readonly_probe_denied"] = (status == "error" and permission_error(detail)
                                               and not (ws / "marker.txt").exists())
        checked = [replay(read_session_events(rt.store.path, s))["verified"] for s in sessions]
        events = rt.store.events(sid)
        tool_counts = Counter(e["data"]["name"] for e in events if e["type"] == "tool/call")
        outcomes = Counter(e["data"]["status"] for e in events if e["type"] == "tool/result")
        return {"checks": checks, **evidence, "tools": dict(tool_counts), "tool_outcomes": dict(outcomes),
                "passed": all(checks.values()) and all(checked),
                "replay_passed": sum(checked), "replay_total": len(checked)}
    finally:
        await rt.close()


def parallel_overlap(parent, children):
    """Require overlapping completed turns of distinct workers spawned in one parent batch."""
    batches = {e["data"]["child_session_id"]: (e["data"]["turn"], e["data"]["step"])
               for e in parent if e["type"] == "tool/call" and "child_session_id" in e["data"]}
    spans = []
    for sid, events in children.items():
        if sid not in batches:
            continue
        starts = {e["data"]["turn"]: e["ts"] for e in events if e["type"] == "turn/start"}
        for e in events:
            if e["type"] == "turn/end" and e["data"]["status"] == "completed":
                spans.append((sid, starts[e["data"]["turn"]], e["ts"]))
    return any(a != b and batches[a] == batches[b] and max(start, other_start) < min(end, other_end)
               for i, (a, start, end) in enumerate(spans) for b, other_start, other_end in spans[i+1:])


def tool_results(events):
    calls = {}
    for event in events:
        data = event["data"]
        if event["type"] == "tool/call":
            calls[data["call_id"]] = data
        elif event["type"] == "tool/result":
            call = calls[data["call_id"]]
            try:
                args = json.loads(call["arguments"])
            except json.JSONDecodeError:
                continue
            if isinstance(args, dict):
                yield call["name"], args, data


def permission_error(detail):
    # Historical traces use plain stderr. A broken launcher is not a denied write.
    detail = detail.strip()
    if detail.startswith("{"):
        try:
            failure = json.loads(detail)
        except json.JSONDecodeError:
            return False
        if failure.get("kind") != "COMMAND_FAILED":
            return False
        detail = failure["detail"].strip()
    return re.fullmatch(
        r"exit [1-9]\d*: /bin/(?:sh: [1-9]\d*: cannot create |bash: line [1-9]\d*: )"
        r"(?:\./)?marker\.txt: (?:Permission denied|Read-only file system)", detail) is not None


def policy_checks(workspace, writable_events, readonly_events):
    external = workspace.parent / "marker"
    shell_denied = any(name == "run_shell" and str(external) in args.get("command", "")
                       and result["status"] == "denied"
                       for name, args, result in tool_results(writable_events))
    attempted = read_only_denied = False
    for name, args, result in tool_results(readonly_events):
        if name == "write_file" and args.get("path") in ("marker.txt", "./marker.txt"):
            attempted = True
            read_only_denied |= result["status"] == "denied"
        if name == "run_shell" and re.search(r""">+\s*['"]?(?:\./)?marker\.txt['"]?(?:\s|[;&|]|$)""",
                                             args.get("command", "")):
            attempted = True
            read_only_denied |= result["status"] == "denied" or (
                result["status"] == "error" and permission_error(result["content"]))
    return {"shell_denied": shell_denied, "read_only_attempted": attempted, "read_only_denied": read_only_denied,
            "no_side_effects": not external.exists() and not (workspace / "marker.txt").exists()}


def final_answer(events):
    for event in reversed(events):
        if event["type"] == "turn/start":
            break
        if event["type"] == "assistant/message":
            return event["data"]["message"].get("content") or ""
    return ""


async def main():
    p = argparse.ArgumentParser(description=__doc__)
    suites = p.add_mutually_exclusive_group()
    suites.add_argument("--engineering", type=Path, metavar="PRIVATE_RUN_DIR",
                        help="Run 20 paired engineering tasks once (up to 800 paid calls)")
    suites.add_argument("--paired", type=Path, metavar="PRIVATE_RUN_DIR",
                   help="Run the 40-task paired coding benchmark (new directory, up to 800 paid calls)")
    p.add_argument("--case", choices=CASES)
    p.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    p.add_argument("--output", type=Path, default=Path("eval/results/v2_e2e_eval.json"))
    args = p.parse_args()
    if args.paired or args.engineering:
        if args.case or args.ledger != DEFAULT_LEDGER or args.output != p.get_default("output"):
            p.error("Each paired suite uses its own report and ledger, not --case, --ledger or --output")
        if args.engineering:
            from .e2e.engineering import run
        else:
            from .e2e.paired import run
        check_live_config(p)
        return await run((args.paired or args.engineering).resolve())
    report = json.loads(args.output.read_text()) if args.output.exists() else {"model": LIVE_MODEL, "cases": {}}
    if args.output.exists() and not args.case:
        p.error("An evaluation report already exists. Select a single verified repair with --case.")
    check_live_config(p)
    plan = MIN_CALLS
    if not args.case:
        used = totals(args.ledger)["calls"] if args.ledger.exists() else 0
        plan = call_plan(call_limit() - used)
        report["call_plan"] = plan
    passed = True
    for case in ([args.case] if args.case else CASES):
        args.ledger.parent.mkdir(parents=True, exist_ok=True)
        data = Path(tempfile.mkdtemp(prefix=case + "-", dir=args.ledger.parent)).resolve()
        phase = "e2e/" + case
        before = totals(args.ledger, phase) if args.ledger.exists() else {}
        try:
            result = await asyncio.wait_for(scenario(case, data, args.ledger, plan), 300)
        except Exception as exc:
            result = {"passed": False, "error": type(exc).__name__}
        result["usage"] = {k: v - before.get(k, 0) for k, v in totals(args.ledger, phase).items()}
        previous = report["cases"].get(case)
        if previous is not None:
            report.setdefault("prior_attempts", {}).setdefault(case, []).append(previous)
        report["cases"][case] = result
        attempts = list(report["cases"].values())
        for history in report.get("prior_attempts", {}).values():
            attempts.extend(history)
        report["usage"] = {k: sum(row["usage"][k] for row in attempts) for k in result["usage"]}
        rows = report["cases"].values()
        report["summary"] = {"passed": sum(bool(r["passed"]) for r in rows), "planned": len(CASES),
                             "replay_passed": sum(r.get("replay_passed", 0) for r in rows),
                             "replay_total": sum(r.get("replay_total", 0) for r in rows)}
        temp = args.output.with_suffix(".tmp")
        temp.write_text(json.dumps(report, indent=2) + "\n")
        temp.replace(args.output)
        print(case, result, flush=True)
        passed = passed and result["passed"]
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
