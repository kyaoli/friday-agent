"""Interactive and scriptable Friday entry points."""

import argparse
import asyncio
import json
import os
from pathlib import Path
import sqlite3
import sys

from dotenv import dotenv_values

from .projections import stats, trajectory
from .replay import read_session_events, replay
from .runtime import Runtime
from .store import BusyError

MODES = ("read-only", "workspace-write", "full-access")
HELP = "/help  /new  /sessions  /mode <mode>  /compact  /trace  /stats  /replay  /observe  /quit"


def parser():
    p = argparse.ArgumentParser(prog="friday", description="Local event-sourced agent")
    p.add_argument("--data-dir", type=Path)
    p.add_argument("--workspace", type=Path, help="default is a private workspace per session")
    p.add_argument("--mode", choices=MODES, default="workspace-write")
    p.add_argument("--approval", choices=("ask", "never"), default="ask")
    p.add_argument("--sandbox", choices=("landlock", "none"), default="landlock")
    p.add_argument("--model")
    p.add_argument("--theme", choices=("auto", "light", "dark"))
    p.add_argument("--plain", action="store_true", help="use the line-oriented chat interface")
    commands = p.add_subparsers(dest="command")
    commands.add_parser("new")
    commands.add_parser("list")
    for name in ("chat", "observe"):
        cmd = commands.add_parser(name)
        cmd.add_argument("session", nargs="?")
        if name == "chat":
            cmd.add_argument("--theme", choices=("auto", "light", "dark"), default=argparse.SUPPRESS)
            cmd.add_argument("--plain", action="store_true", default=argparse.SUPPRESS)
    for name in ("resume", "trace", "stats", "compact", "replay"):
        cmd = commands.add_parser(name)
        cmd.add_argument("session")
        if name == "replay":
            cmd.add_argument("--check", action="store_true")
    cmd = commands.add_parser("run")
    group = cmd.add_mutually_exclusive_group()
    group.add_argument("--new", action="store_true")
    group.add_argument("-s", "--session")
    cmd.add_argument("words", nargs="+", metavar="PROMPT")
    cron = commands.add_parser("cron").add_subparsers(dest="action", required=True)
    cmd = cron.add_parser("add")
    cmd.add_argument("session")
    cmd.add_argument("prompt")
    schedule = cmd.add_mutually_exclusive_group(required=True)
    schedule.add_argument("--delay", type=float, metavar="SECONDS")
    schedule.add_argument("--cron", metavar="EXPRESSION")
    cron.add_parser("delete").add_argument("job")
    for name in ("list", "tick", "serve"):
        cron.add_parser(name)
    return p


def show(value):
    print(json.dumps(value, ensure_ascii=False, indent=2))


def confirm(name, arguments, reason):
    if not sys.stdin.isatty():
        return False
    print(f"[approval] {name} {arguments}\n{reason}", file=sys.stderr)
    try:
        return input("Allow this action? [y/N] ").strip().lower() in {"y", "yes"}
    except (EOFError, KeyboardInterrupt):
        return False


async def emit(frame):
    if frame["type"] == "delta":
        print(frame["text"], end="", flush=True)
    elif frame["type"] == "event":
        event = frame["event"]
        data = event["data"]
        if event["type"] == "tool/call":
            print(f"\n[tool] {data['name']}", file=sys.stderr, flush=True)
        elif event["type"] == "tool/result" and data.get("status") == "denied":
            print(f"[denied] {data['content']}", file=sys.stderr, flush=True)


async def stream(rt, sid, prompt, mode):
    print(f"[session] {sid}", file=sys.stderr, flush=True)
    status = await rt.run_turn(sid, prompt, mode=mode, emit=emit)
    print()
    if status != "completed":
        print(f"[{status}]", file=sys.stderr)
    return int(status != "completed")


async def chat(rt, sid, mode):
    sid = sid or rt.store.create_session()["id"]
    rt.store.events(sid)
    print(f"Friday · {sid} · {mode}\n{HELP}")
    while True:
        try:
            line = input("friday> ").strip()
        except (KeyboardInterrupt, EOFError):
            print()
            return 0
        if not line:
            continue
        cmd, _, arg = line.partition(" ")
        try:
            if not line.startswith("/"):
                await stream(rt, sid, line, mode)
            elif cmd == "/quit":
                return 0
            elif cmd == "/help":
                print(HELP)
            elif cmd == "/new":
                sid = rt.store.create_session()["id"]
                print(sid)
            elif cmd == "/sessions":
                show(rt.store.list_sessions())
            elif cmd == "/mode":
                if arg in MODES:
                    mode = arg
                print(f"Mode {mode}. Choices: {', '.join(MODES)}")
            elif cmd == "/observe":
                show(await rt.observe(sid))
            elif cmd == "/compact":
                show(await rt.compact_async(sid))
            elif cmd in ("/trace", "/stats", "/replay"):
                show({"/trace": trajectory, "/stats": stats, "/replay": replay}[cmd](rt.store.events(sid)))
            else:
                print(HELP)
        except (ValueError, KeyError, BusyError, OSError) as exc:
            print(str(exc), file=sys.stderr)


async def dispatch(args):
    command = args.command or "chat"
    if command in {"trace", "stats", "replay"}:
        directory = (args.data_dir or os.getenv("FRIDAY_DATA_DIR") or
                     dotenv_values(Path.cwd() / ".env", interpolate=False).get("FRIDAY_DATA_DIR") or ".friday")
        events = read_session_events(Path(directory) / "sessions.sqlite3", args.session)
        result = {"trace": trajectory, "stats": stats, "replay": replay}[command](events)
        if command == "replay" and args.check:
            keys = ("verified", "event_count", "recorded_requests_checked", "tool_results_replayed", "projection_sha256")
            show({key: result[key] for key in keys})
            return int(not result["verified"])
        show(result)
        return 0
    ui = None
    if (command == "chat" and not getattr(args, "plain", False) and sys.stdin.isatty() and sys.stdout.isatty()
            and os.environ.get("TERM", "").strip().lower() not in {"", "dumb"}):
        from .tui.app import TuiController
        ui = TuiController(theme=getattr(args, "theme", None))
    rt = Runtime(args.data_dir, workspace=args.workspace, mode=args.mode, approval=args.approval,
                 sandbox=args.sandbox, model=args.model, handler=ui.confirm if ui else confirm)
    try:
        if command == "new":
            print(rt.store.create_session()["id"])
        elif command == "list":
            show(rt.store.list_sessions())
        elif command == "chat":
            if ui:
                return await ui.run(rt, getattr(args, "session", None), args.mode)
            return await chat(rt, getattr(args, "session", None), args.mode)
        elif command in {"run", "resume"}:
            sid = args.session
            prompt = None
            if command == "run":
                words = list(args.words)
                if not sid and not args.new and words[0] in {s["id"] for s in rt.store.list_sessions()}:
                    sid = words.pop(0)
                prompt = " ".join(words).strip()
                if not prompt:
                    raise ValueError("Supply a prompt.")
                sid = sid or rt.store.create_session()["id"]
            return await stream(rt, sid, prompt, args.mode)
        elif command == "observe":
            show(await rt.observe(args.session))
        elif command == "compact":
            show(await rt.compact_async(args.session))
        elif args.action == "add":
            print(rt.cron.add(args.session, args.prompt, delay=args.delay, cron=args.cron))
        elif args.action == "delete":
            return int(not rt.cron.delete(args.job))
        elif args.action == "list":
            show(rt.cron.list())
        elif args.action == "tick":
            print(await rt.cron.tick())
        else:
            await rt.cron.serve()
        return 0
    finally:
        await rt.close()


def main():
    try:
        sys.exit(asyncio.run(dispatch(parser().parse_args())))
    except (ValueError, KeyError, BusyError, sqlite3.Error, OSError) as exc:
        print(f"friday: {exc}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(130)


if __name__ == "__main__":
    main()
