"""Run one unmodified nanobot-ai 0.4.2 AgentLoop inside the benchmark sandbox."""

import asyncio
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
from time import monotonic
from itertools import combinations

from nanobot.agent.hook import AgentHook
from nanobot.agent.loop import AgentLoop
from nanobot.bus.queue import MessageBus
from nanobot.bus.runtime_events import SubagentTaskChanged
from nanobot.runtime_admission import RuntimeBusyError
from nanobot.config.schema import ToolsConfig
from nanobot.providers.openai_compat_provider import OpenAICompatProvider


class Outcome(AgentHook):
    status = "incomplete"
    tools = 0
    answer = ""
    response = ""

    async def before_model_request(self):
        self.response = ""

    def finalize_content(self, context, content):
        # The SDK also sets max_iterations after a successful no-tools final
        # response. Its synthetic limit message never passes this hook.
        reply = context.response
        if reply.finish_reason == "stop" and not reply.has_tool_calls and content:
            self.response = content.strip()
        return content

    async def after_run(self, context):
        self.status = context.stop_reason or "incomplete"
        self.tools += len(context.tool_events)
        self.answer = context.final_content or ""


async def coordinated(loop, prompt, trace):
    """Keep native background delivery alive across direct and system turns."""
    running = {}

    def observe(event):
        status = loop.subagents.check(event.task_id, event.context.session_key)
        if status.state == "running":
            # The SDK's started_at includes slot queueing. Count only admitted work.
            running.setdefault(event.task_id, monotonic())

    loop.bus.subscribe(observe, SubagentTaskChanged)
    consumer = asyncio.create_task(loop.run())
    try:
        await asyncio.sleep(0)  # run() enables background delivery in the SDK's request context.
        await loop.process_direct(prompt)
        while not consumer.done():
            try:
                with loop.maintenance():  # refuses while any child, inbound or parent turn is pending
                    break
            except RuntimeBusyError:
                await asyncio.sleep(0.025)
        if consumer.done():
            await consumer
            raise RuntimeError("SDK message loop stopped before idle")
        tasks = []
        for key, status in loop.subagents.runtime_statuses().items():
            _, session = loop.subagents.read_session(key, status.owner)
            tasks.append({
                "id": key, "task": status.task_description, "state": status.state,
                "running_at": running.get(key), "finished_at": status.finished_at,
                "replies": sum(m["role"] == "assistant" for m in session.messages),
                "tools": sum(len(m.get("tool_calls") or []) for m in session.messages),
            })
        trace.write_text(json.dumps(tasks, ensure_ascii=False, indent=2))
        done = [t for t in tasks if t["state"] == "done" and t["running_at"] is not None
                and t["finished_at"] is not None and t["replies"] > 0]
        parallel = any(
            a["task"].strip() != b["task"].strip()
            and max(a["running_at"], b["running_at"]) < min(a["finished_at"], b["finished_at"])
            for a, b in combinations(done, 2)
        )
        return {"parallel": parallel, "child_tools": sum(t["tools"] for t in tasks)}
    finally:
        consumer.cancel()
        await asyncio.gather(consumer, return_exceptions=True)


async def main(workspace: Path, base_url: str, result: Path, limit: int = 10):
    if version("nanobot-ai") != "0.4.2":
        raise RuntimeError("Expected nanobot-ai==0.4.2")
    os.environ["TIKTOKEN_CACHE_DIR"] = "/sdk/tiktoken_cache"
    provider = OpenAICompatProvider(api_key="local-meter", api_base=base_url, default_model="deepseek-flash")
    tools = ToolsConfig(restrict_to_workspace=True)
    tools.web.enable = False
    outcome = Outcome()
    # The native runner reserves a separate no-tool finalization after max_iterations.
    loop = AgentLoop(bus=MessageBus(), provider=provider, workspace=workspace, max_iterations=limit - 1,
                     restrict_to_workspace=True, tools_config=tools, hooks=[outcome])
    extra = {}
    try:
        if limit == 10:
            await loop.process_direct(sys.stdin.read())
        else:
            extra = await coordinated(loop, sys.stdin.read(), result.with_name("children.json"))
    finally:
        await loop.aclose()
    result.with_name("final.json").write_text(json.dumps({
        "answer": outcome.answer, "response": outcome.response, "status": outcome.status,
    }, ensure_ascii=False))
    result.write_text(json.dumps({
        "completed": (outcome.status in {"completed", "max_iterations"}
                      and bool(outcome.response) and outcome.answer.strip().endswith(outcome.response)),
        "tools": outcome.tools + extra.pop("child_tools", 0),
        **extra,
        "status": outcome.status,
    }))


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), *map(int, sys.argv[4:])))
