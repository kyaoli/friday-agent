"""Agent identity is fixed when the parent commits a tool declaration."""

import json
from uuid import NAMESPACE_URL, uuid5


def child_session_id(parent_id: str, turn: int, step: int, call_id: str) -> str:
    identity = json.dumps([parent_id, turn, step, call_id], ensure_ascii=True)
    return "sub_" + uuid5(NAMESPACE_URL, identity).hex
