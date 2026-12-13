import asyncio
from dataclasses import dataclass, field
from time import monotonic


@dataclass
class Agent:
    sid: str
    name: str
    parent: str = ""
    depth: int = 0
    status: str = "idle"
    steps: int = 30
    timeout: float = 900
    activation: str = ""
    task: asyncio.Task | None = None
    activity: str = ""
    started: float = 0
    elapsed: float = 0
    wake: asyncio.Event = field(default_factory=asyncio.Event)
    held: bool = False

    def info(self):
        return {"agent_id": self.sid, "name": self.name, "parent": self.parent,
                "status": self.status, "activity": self.activity,
                "elapsed": round(monotonic() - self.started if self.started else self.elapsed, 2)}
