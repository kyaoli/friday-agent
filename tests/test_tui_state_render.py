from prompt_toolkit.formatted_text import fragment_list_to_text
from prompt_toolkit.utils import get_cwidth

from friday_agent.tui.render import clean, render
from friday_agent.tui.state import Block, Transcript


def test_reconcile_stream_retries_tools_and_history():
    state = Transcript("session", limit=5)
    events = []

    def record(kind, **data):
        events.append({"type": kind, "seq": len(events) + 1, "data": {"turn": 1, "step": 1, **data}})
        state.feed({"type": "event", "event": events[-1]})

    record("turn/start")
    record("user/message", content="query")
    state.feed({"type": "delta", "text": "partial"})
    record("assistant/attempt", status="retrying")
    assert not state.draft
    state.feed({"type": "delta", "text": "wrong draft"})
    record("assistant/message", message={"content": "canonical"})
    assert not state.draft and state.blocks[-1].text == "canonical"
    record("tool/call", call_id="abc", name="spawn_subagent", arguments="{}", child_session_id="child")
    assert ("session", 1, 1, "abc") in state.tools
    record("tool/result", call_id="abc", content="refused", status="denied", spill={"handle": "recorded"})
    card = state.blocks[-1]
    assert card.status == "denied" and card.child == "child" and card.spill == "recorded"
    assert len(fragment_list_to_text(render(card, 34)).splitlines()) == 1
    assert "/switch child" in fragment_list_to_text(render(card, 34, True))
    record("approval/request")
    record("future/event")
    before = list(state.blocks)
    state.reconcile(events)
    assert list(state.blocks) == before
    for i in range(8):
        record("user/message", content=str(i))
    assert state.trimmed and len(state.blocks) == 5 and not state.tools


def test_literal_controls_and_narrow_markdown():
    nasty = "\x1b]52;c;clipboard\x07\x1b[2J\x9b31m\x00hello\x1bPprivate\x1b\\"
    assert clean(nasty) == "hello"
    for kind in ("assistant", "user", "tool"):
        block = Block(kind, "Friday", f"漢字 e\u0301 {nasty}\n```py\nprint(1)\n```", "pending")
        value = fragment_list_to_text(render(block, 12, True))
        assert all(x not in value for x in ("\x1b", "\x9b", "clipboard", "private"))
        assert max(get_cwidth(line) for line in value.splitlines()) <= 12



def test_reconcile_unpublished_repair_before_next_turn():
    state = Transcript("a")
    events = [
        {"seq": 1, "type": "user/message", "data": {"content": "original"}},
        {"seq": 2, "type": "turn/end", "data": {"status": "interrupted"}},
        {"seq": 3, "type": "turn/start", "data": {}},
    ]
    state.record(events[0])
    state.clear()
    state.record(events[2])
    state.reconcile(events)
    assert [b.text for b in state.blocks] == ["Interrupted"]
    assert not state.missing_records


def test_terminal_palette_and_cached_fragments(monkeypatch):
    from friday_agent.tui.theme import resolve, LIGHT, DARK, TERMINAL
    from friday_agent.tui.layout import settled_lines
    for value, expected in [("0;15", LIGHT), ("1;7", LIGHT), ("15;0", DARK), ("15;8", DARK),
                            ("invalid", TERMINAL)]:
        monkeypatch.setenv("COLORFGBG", value)
        assert resolve("auto") == expected
    monkeypatch.delenv("COLORFGBG")
    assert resolve("auto") == TERMINAL
    block = Block("assistant", "Friday", "## Heading\n\n```python\nprint(4)\n```", seq=3)
    assert settled_lines(block, 40, False, LIGHT) != settled_lines(block, 40, False, DARK)
    assert all("#" not in style for style, _ in render(block, 40, palette=TERMINAL))
    assert ("ansimagenta bold", "◆ Friday") in render(block, 40, palette=TERMINAL)


def test_preference_precedence(tmp_path, monkeypatch):
    from friday_agent.tui.theme import preference, save
    monkeypatch.delenv("FRIDAY_THEME", raising=False)
    assert preference(tmp_path, None) == "auto"
    monkeypatch.setenv("FRIDAY_THEME", "dark")
    assert preference(tmp_path, None) == "dark"
    save(tmp_path, "light")
    assert preference(tmp_path, None) == "light"
    assert preference(tmp_path, "auto") == "auto"
