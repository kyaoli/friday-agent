"""The model selects work, never execution privileges or sender identity."""

import re

from ..tools import _tool

NAME = {"type": "string", "pattern": "^[a-z][a-z0-9_-]{0,31}$"}
TEXT = {"type": "string", "minLength": 1, "maxLength": 8000}
SCHEMAS = [
    _tool("spawn_subagent",
          "Start an asynchronous worker in this workspace with your permissions. Returns its name immediately. "
          "Assign disjoint files; read existing files before editing. Serialize overlapping shell writes. "
          "Fresh needs a self-contained task; fork also sees completed turns. Work independently, then "
          "wait_agent for results and verify before answering. Completion is delivered automatically.",
          {"name": NAME, "task": TEXT, "context": {"type": "string", "enum": ["fresh", "fork"]},
           "max_steps": {"type": "integer", "minimum": 1, "maximum": 30},
           "timeout_seconds": {"type": "number", "minimum": 0.05, "maximum": 900}}, ["task"]),
    _tool("list_agents", "List agents, parents and state in this team.", {}, []),
    _tool("send_message", "Send to root or a teammate by name. Delivered before the next model step. "
          "Sending to an idle worker starts another turn. Do not send acknowledgements in a loop.",
          {"target": NAME, "message": TEXT}, ["target", "message"]),
    _tool("wait_agent", "Wait for inbox activity or optional target to stop. Timeout does not cancel work.",
          {"target": NAME, "timeout_seconds": {"type": "number", "minimum": 0.05, "maximum": 900}}, []),
    _tool("interrupt_agent", "Cancel a descendant's current task and its active descendants.",
          {"target": NAME}, ["target"]),
    _tool("close_agent", "Permanently retire a descendant and its subtree, cancelling active work.",
          {"target": NAME}, ["target"]),
]
BY_NAME = {s["function"]["name"]: s["function"]["parameters"] for s in SCHEMAS}


def validate(name, params):
    schema = BY_NAME[name]
    fields = schema["properties"]
    if params.keys() - fields.keys() or not set(schema.get("required", [])) <= params.keys():
        raise ValueError("Unexpected or missing agent argument.")
    for key, value in params.items():
        field = fields[key]
        if field["type"] == "string":
            valid = (isinstance(value, str) and value.strip() and len(value) <= 8000
                     and ("pattern" not in field or re.fullmatch(field["pattern"], value))
                     and ("enum" not in field or value in field["enum"]))
        else:
            valid = (type(value) in (int, float) and field["minimum"] <= value <= field["maximum"]
                     and (field["type"] != "integer" or type(value) is int))
        if not valid:
            raise ValueError(f"Invalid {key}.")
