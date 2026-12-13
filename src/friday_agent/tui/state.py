"""Transcript projection. Only committed records advance the sequence cursor."""

from collections import deque
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Block:
    kind: str
    title: str
    text: str = ""
    status: str = ""
    output: str = ""
    child: str = ""
    spill: str = ""
    rows: tuple[tuple[str, ...], ...] = ()
    columns: tuple[str, ...] = ()
    seq: int = 0


class Transcript:
    def __init__(self, sid, limit=100):
        self.sid = sid
        self.limit = limit
        self.blocks = deque()
        self.tools = {}
        self.seq = 0
        self.cleared_at = 0
        self.missing_records = False
        self.draft = ""
        self.activity = "Ready"
        self.trimmed = False

    def clear(self):
        self.cleared_at = self.seq
        self.missing_records = False
        self.blocks.clear()
        self.tools.clear()
        self.draft = ""
        self.trimmed = False

    def append(self, block):
        if len(self.blocks) >= self.limit:
            removed = self.blocks.popleft()
            if removed.kind == "tool":
                self.tools = {k: v for k, v in self.tools.items() if v is not removed}
            self.trimmed = True
        self.blocks.append(block)

    def feed(self, frame):
        if frame["type"] == "delta":
            self.draft += frame["text"]
            self.activity = "Responding"
        elif frame["type"] == "event":
            self.record(frame["event"])

    def reconcile(self, events):
        if self.missing_records:
            # Runtime can repair a previous turn before publishing the next opening.
            # Keep local command output while replaying the complete committed prefix.
            local = [block for block in self.blocks if not block.seq]
            self.blocks.clear()
            self.tools.clear()
            self.seq = self.cleared_at
            self.trimmed = False
            self.missing_records = False
            for block in local:
                self.append(block)
        for event in events:
            self.record(event)

    def record(self, event):
        seq = event["seq"]
        if seq <= self.seq:
            return
        if seq != self.seq + 1:
            self.missing_records = True
        self.seq = seq
        kind, data = event["type"], event["data"]
        if kind in ("turn/start", "step/start"):
            self.draft = ""
            self.activity = "Thinking"
        elif kind == "user/message":
            if data.get("source") == "host":
                self.append(Block("note", "Host", data["content"], seq=seq))
            elif self.sid.startswith("sub_"):
                self.append(Block("note", "Task", data["content"], seq=seq))
            else:
                self.append(Block("user", "You", data["content"], seq=seq))
        elif kind == "agent/message_received":
            self.append(Block("note", f"{data['sender']} · {data['kind']}", data["content"], seq=seq))
        elif kind == "assistant/attempt":
            self.draft = ""
            self.activity = data["status"].capitalize()
            self.append(Block("note", "Model attempt", self.activity, seq=seq))
        elif kind == "assistant/message":
            self.draft = ""
            if content := data["message"].get("content"):
                self.append(Block("assistant", "Friday", content, seq=seq))
        elif kind in ("tool/call", "tool/result"):
            key = (self.sid, data["turn"], data["step"], data["call_id"])
            if kind == "tool/call":
                block = Block("tool", data["name"], data["arguments"], "pending",
                              child=data.get("child_session_id", ""), seq=seq)
                self.append(block)
                self.tools[key] = block
                self.activity = "Waiting for agents" if data["name"] == "wait_agent" else "Tools"
            else:
                previous = self.tools.pop(key, None)
                block = replace(previous or Block("tool", data["call_id"]), status=data["status"],
                                output=data["content"], spill=(data.get("spill") or {}).get("handle", ""), seq=seq)
                if previous is None:
                    self.append(block)
                else:
                    self.blocks[self.blocks.index(previous)] = block
        elif kind == "turn/end":
            self.draft = ""
            self.activity = data["status"].capitalize()
            if data["status"] != "completed":
                message = self.activity
                if data["status"] == "timeout":
                    message = ("Turn time limit reached. Review the unfinished actions with the parent agent."
                               if self.sid.startswith("sub_") else
                               "Turn time limit reached. Check /trace for unfinished actions, then /continue to resume.")
                self.append(Block("note", "Turn ended", message, seq=seq))
        elif kind in ("mcp/discovery", "compaction/micro", "compaction/summary", "cron/notification"):
            self.append(Block("note", kind, str(data.get("status") or data.get("trigger") or ""), seq=seq))

