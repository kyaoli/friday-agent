"""Terminal layout and input bindings. All output passes through one renderer."""

from base64 import b64encode
from dataclasses import replace
from functools import lru_cache, partial
from time import monotonic

from prompt_toolkit.application import Application
from prompt_toolkit.auto_suggest import AutoSuggestFromHistory
from prompt_toolkit.completion import CompleteEvent
from prompt_toolkit.utils import get_cwidth
from prompt_toolkit.filters import Condition
from prompt_toolkit.formatted_text.utils import split_lines
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.layout import (
    ConditionalContainer, FormattedTextControl, Dimension,
    HSplit, Layout, VSplit, Window,
)
from prompt_toolkit.layout.controls import UIContent, UIControl
from prompt_toolkit.layout.menus import CompletionsMenu
from prompt_toolkit.layout.processors import AfterInput, ConditionalProcessor
from prompt_toolkit.mouse_events import MouseButton, MouseEventType
from prompt_toolkit.styles import DynamicStyle
from prompt_toolkit.widgets import TextArea
from rich.text import Text
from rich.panel import Panel

from .commands import DEFINITIONS, SlashCompleter
from .render import clean, fragments, render
from .state import Block


@lru_cache(maxsize=128)
def settled_lines(block, width, expanded, palette):
    return list(split_lines(render(block, width, expanded, palette)))


class Viewport(UIControl):
    def __init__(self, ui, modal=False):
        self.ui = ui
        self.modal = modal
        self.height = 1
        self.maximum = 0
        self.visible = []
        self.drag = None

    def is_focusable(self):
        return self.modal

    def mouse_handler(self, event):
        if self.modal or event.button != MouseButton.LEFT:
            return NotImplemented
        point = (event.position.y, event.position.x)
        if event.event_type == MouseEventType.MOUSE_DOWN:
            self.drag = (point, point)
        elif self.drag and event.event_type == MouseEventType.MOUSE_MOVE:
            self.drag = (self.drag[0], point)
        elif self.drag and event.event_type == MouseEventType.MOUSE_UP:
            anchor, _ = self.drag
            self.drag = None
            if anchor != point:
                _, text = self.selection(anchor, point)
                if text.strip():
                    # OSC 52 targets the terminal's clipboard, including over SSH.
                    output = self.ui.application.output
                    payload = b64encode(text.encode()).decode("ascii")
                    output.write_raw(f"\x1b]52;c;{payload}\x07")
                    output.flush()
                    self.ui.notice("Copy sent to terminal · F4 for native selection")
        else:
            return NotImplemented

    def selection(self, anchor, point):
        (top, left), (bottom, right) = sorted((anchor, point))
        lines = self.visible.copy()
        selected = []
        for row in range(top, bottom + 1):
            # prompt_toolkit has already converted terminal cells to character indices.
            chars = [(style, c) for style, text in lines[row] for c in text]
            start = left if row == top else 0
            stop = right + 1 if row == bottom else len(chars)
            chunk = chars[start:stop]
            selected.append("".join(c for _, c in chunk).rstrip())
            chars[start:stop] = [(style + " reverse", c) for style, c in chunk]
            lines[row] = chars
        return lines, "\n".join(selected)

    def create_content(self, width, height):
        # Keep the text under the pointer stable during streamed replies.
        if self.drag and self.size == (width, height) and not self.ui.approval:
            lines = self.visible if self.drag[0] == self.drag[1] else self.selection(*self.drag)[0]
            return UIContent(get_line=lines.__getitem__, line_count=len(lines), show_cursor=False)
        self.drag = None
        self.size = (width, height)
        ui = self.ui
        lines = []
        if self.modal and ui.approval:
            pending = ui.approval
            # Keep controls visible as escaped text so the exact command can be reviewed.
            arguments = "".join(c if c.isprintable() or c == "\n" else ascii(c)[1:-1] for c in pending.arguments)
            for value in (pending.name, pending.reason, arguments):
                lines.extend(split_lines(fragments(Text(clean(value)), max(1, width), ui.palette)))
        elif not self.modal:
            state = ui.inspecting or ui.state
            if not state.seq and not state.blocks and not state.draft:
                welcome = Text("Session  " + state.sid[:10] + "\n", style=ui.palette.fg)
                welcome.append(f"{clean(ui.rt.model)}  ·  {ui.effective_mode}  ·  {ui.theme_choice}", ui.palette.accent)
                welcome.append("\nShift+Tab mode · / commands · F3 theme · Ctrl+O tools · F2 header", ui.palette.muted)
                card = Panel(welcome, title="Friday", title_align="left", border_style=ui.palette.border,
                             expand=False, padding=(0, 1))
                lines.extend(split_lines(fragments(card, width, ui.palette)))
            if state.trimmed:
                lines.append([("class:muted", "/older to load previous messages")])
            for block in state.blocks:
                expanded = ui.expanded and block.kind == "tool"
                if expanded and block.spill.startswith("spill_"):
                    path = ui.rt.root / "spills" / state.sid / block.spill
                    block = replace(block, spill=str(path))
                lines.extend(settled_lines(block, max(1, width), expanded, ui.palette))
                lines.append([])
            if state.draft:
                draft = Block("assistant", "Friday", state.draft)
                lines.extend(split_lines(render(draft, max(1, width), palette=ui.palette)))
        self.height = max(1, height)
        self.maximum = max(0, len(lines) - self.height)
        start = self.start
        visible = lines[start:start + self.height] or [[]]
        self.visible = visible
        return UIContent(get_line=visible.__getitem__, line_count=len(visible), show_cursor=False)

    @property
    def start(self):
        # Several wheel ticks can arrive before the next render.
        offset = self.ui.modal_scroll if self.modal else self.ui.scroll
        return self.maximum if offset is None else min(self.maximum, offset)

    def move(self, lines):
        self.drag = None
        target = max(0, min(self.maximum, self.start + lines))
        if self.modal:
            self.ui.modal_scroll = target
        else:
            self.ui.scroll = None if target == self.maximum else target


def build(ui, history):
    kb = KeyBindings()
    pending = Condition(lambda: ui.approval is not None)
    transcript = Viewport(ui)
    modal = Viewport(ui, modal=True)
    ui.modal = Window(modal, height=Dimension(min=1, max=9))

    def width():
        return ui.application.output.get_size().columns if ui.application else 80

    def input_height():
        available = max(1, width())
        rows = 0
        for index, line in enumerate(ui.editor.text.split("\n")):
            cells = get_cwidth(line.expandtabs(4)) + (2 if index == 0 else 0)
            rows += max(1, (cells + available - 1) // available)
        return min(8, rows)

    completer = SlashCompleter(ui)

    def prompt_hint():
        if ui.inspecting:
            hint = "PgUp/PgDn scroll · Ctrl+O tool details"
        elif ui.state.sid.startswith("sub_"):
            hint = "Agent history · /resume to switch sessions"
        elif len(ui.agents) > 1:
            hint = "/agents list · /agent NAME inspect · /stop NAME interrupt"
        else:
            hint = "Ask Friday anything · / commands · Shift+Tab mode · F3 theme"
        return [("class:muted", hint)]

    placeholder = ConditionalProcessor(
        AfterInput(prompt_hint),
        Condition(lambda: not ui.editor.text and not ui.approval))
    ui.editor = TextArea(multiline=True, wrap_lines=True, prompt=[("class:header", "❯ ")], history=history,
                         completer=completer, complete_while_typing=True, auto_suggest=AutoSuggestFromHistory(),
                         input_processors=[placeholder], height=input_height, style="class:editor")
    buffer = ui.editor.buffer

    def bar(text, style="muted"):
        return Window(FormattedTextControl(text), height=1, style="class:" + style, wrap_lines=False)

    def active_agents():
        if ui.approval or ui.inspecting or not ui.task or ui.operation != "Turn":
            return []
        return [a for a in ui.agents if a["agent_id"] != ui.state.sid
                and a["status"] in ("queued", "running", "waiting")]

    def agent_lines():
        rows = active_agents()
        parts = []
        for index, agent in enumerate(rows[:3]):
            if index:
                parts.append(("", "\n"))
            marker = "●" if agent["status"] == "running" else "○"
            label = clean(agent["name"])
            elapsed = agent["elapsed"] + monotonic() - ui.agents_updated
            parts.append(("class:header", f"  {marker} {label}  "))
            parts.append(("", f"{agent['status']}  {elapsed:.0f}s  "))
            if index == 2 and len(rows) > 3:
                parts.append(("class:muted", f"+{len(rows)-3} · /agents"))
            else:
                parts.append(("class:muted", " ".join(clean(agent["activity"]).split())))
        return parts

    def activity():
        if ui.select_text:
            return "  Drag to select text · F4 to restore wheel scrolling"
        if ui.feedback_until > monotonic():
            return "  " + clean(ui.feedback)
        if ui.inspecting:
            return f"  Esc to return · {clean(ui.inspection_name)} · transcript snapshot"
        if ui.scroll is not None:
            return "  ↑ Scrolled · PgDn to jump to bottom"
        if not ui.task:
            return "  Alt+Enter newline  ·  Drag to copy  ·  F4 native selection  ·  Ctrl+O tools"
        elapsed = max(0, monotonic() - ui.started)
        spinner = "◐◓◑◒"[int(elapsed * 6) % 4]
        label = ui.state.activity if ui.operation == "Turn" else ui.operation
        return f"  {spinner} {clean(label)}  {elapsed:.0f}s  ·  Ctrl+C cancel"

    def footer():
        if ui.inspecting or ui.state.sid.startswith("sub_"):
            sid = (ui.inspecting or ui.state).sid
            return [("class:header", " Agent history  "), ("", sid)]
        mode = ui.effective_mode
        pill = " " + mode + " "
        turns = ui.totals["turns"]
        fields = ["⇧Tab", ui.state.sid[:10], "sandbox " + ui.sandbox_label, "approval " + ui.approval_label,
                  clean(ui.rt.model), ui.state.activity if ui.task else "Idle", "1 turn" if turns == 1 else f"{turns} turns"]
        if ui.totals["usage_samples"]:
            fields.append(f"{ui.totals['total_tokens']} tokens")
        while fields and get_cwidth(pill + "  " + " · ".join(fields)) > width():
            fields.pop()
        return [("class:mode." + mode, pill), ("", "  " + " · ".join(fields))]

    def decisions():
        allow = ui.approval.allow
        return [("class:approval" if allow else "class:approval.selected", "  Deny  "),
                ("class:approval.selected" if allow else "class:approval", "  Allow  "),
                ("class:muted", "   ← → select · Enter confirm · y/n · PgUp/PgDn inspect")]

    def accept_candidate(execute_exact):
        state = buffer.complete_state
        original = state.original_document if state else buffer.document
        line = original.text
        cmd, space, arg = line.partition(" ")
        definition = DEFINITIONS.get(cmd)
        choice = state.current_completion if state else None
        needs_name = cmd in ("/resume", "/switch", "/agent", "/stop")
        complete_line = definition and not needs_name and (not space or arg in completer.arguments(cmd))
        if needs_name and not space and choice is None:
            buffer.insert_text(" ")
            buffer.start_completion()
            return
        if execute_exact and needs_name and (arg or choice):
            ui.submit()
            return
        if execute_exact and complete_line and (choice is None or buffer.text == line):
            ui.submit()
            return
        if choice is None:
            choice = next(completer.get_completions(original, CompleteEvent()), None)
        if choice is None:
            if execute_exact:
                ui.submit()
            return
        buffer.apply_completion(choice)
        if choice.text in DEFINITIONS and DEFINITIONS[choice.text].args:
            buffer.insert_text(" ")
            buffer.start_completion()

    @kb.add("enter", filter=~pending)
    def enter(event):
        accept_candidate(True)

    @kb.add("escape", "enter", filter=~pending)
    def newline(event):
        buffer.insert_text("\n")

    @kb.add("tab", filter=~pending)
    def complete(event):
        accept_candidate(False)

    menu_open = Condition(lambda: bool(buffer.complete_state and buffer.complete_state.completions))

    @kb.add("escape", filter=menu_open & ~pending)
    def dismiss(event):
        buffer.cancel_completion()

    @kb.add("escape", filter=~menu_open & ~pending & Condition(lambda: bool(ui.inspecting)))
    def dismiss_agent(event):
        ui.dismiss_inspection()

    @kb.add("up", filter=menu_open & ~pending)
    @kb.add("down", filter=menu_open & ~pending)
    def navigate(event):
        if event.key_sequence[-1].key == "up":
            buffer.complete_previous()
        else:
            buffer.complete_next()

    @kb.add("s-tab", filter=~pending)
    def mode(event):
        ui.cycle_mode()

    @kb.add("f3", filter=~pending)
    @kb.add("c-t", filter=~pending & Condition(lambda: not buffer.text))
    def theme(event):
        ui.change_theme("toggle")

    @kb.add("c-c", eager=True)
    def cancel(event):
        ui.cancel()

    @kb.add("c-d", eager=True)
    def eof(event):
        if not ui.editor.text:
            ui.exit()
        elif not ui.approval:
            ui.editor.buffer.delete()

    def wheel(up):
        (modal if ui.approval else transcript).move(-3 if up else 3)

    def mouse_handler(control, original, event):
        if transcript.drag and (control is not transcript or event.button != MouseButton.LEFT):
            transcript.drag = None
            ui.invalidate()
        if event.event_type in (MouseEventType.SCROLL_UP, MouseEventType.SCROLL_DOWN):
            wheel(event.event_type == MouseEventType.SCROLL_UP)
        elif not ui.approval:
            return original(event)
        else:
            return NotImplemented

    @kb.add("<scroll-up>")
    @kb.add("<scroll-down>")
    def scroll_without_position(event):
        wheel(event.key_sequence[-1].key == "<scroll-up>")

    @kb.add("pageup")
    @kb.add("pagedown")
    def page(event):
        view = modal if ui.approval else transcript
        down = event.key_sequence[-1].key == "pagedown"
        view.move(view.maximum if down and not ui.approval else (1 if down else -1) * max(1, view.height - 1))

    @kb.add("c-up")
    @kb.add("c-down")
    def scroll_line(event):
        (modal if ui.approval else transcript).move(-1 if event.key_sequence[-1].key == "c-up" else 1)

    @kb.add("c-o", filter=~pending)
    def details(event):
        ui.expanded = not ui.expanded

    @kb.add("f4")
    def toggle_selection(event):
        transcript.drag = None
        ui.select_text = not ui.select_text

    @kb.add("f2", filter=~pending)
    def header(event):
        ui.header = not ui.header

    @kb.add("left", filter=pending)
    @kb.add("right", filter=pending)
    @kb.add("tab", filter=pending)
    def choose(event):
        key = event.key_sequence[-1].key
        ui.approval.allow = not ui.approval.allow if key == "c-i" else key == "right"

    @kb.add("y", filter=pending)
    @kb.add("n", filter=pending)
    @kb.add("escape", filter=pending, eager=True)
    @kb.add("enter", filter=pending)
    def resolve(event):
        key = event.key_sequence[-1].key
        ui.decide(ui.approval, key == "y" or (key == "c-m" and ui.approval.allow))

    @kb.add("<bracketed-paste>", filter=pending)
    def ignore_paste(event):
        pass

    def edge(left, right, label=""):
        return left + label + "─" * max(0, width() - get_cwidth(left + label + right)) + right

    pane = ConditionalContainer(HSplit([bar(lambda: edge("╭─ ", "╮", "⚠ Approval Required "), "approval"),
                                        VSplit([Window(width=1, char="│", style="class:approval"),
                                                HSplit([ui.modal, bar(decisions)]),
                                                Window(width=1, char="│", style="class:approval")]),
                                        bar(lambda: edge("╰", "╯"), "approval")]), pending)
    def header_text():
        if ui.inspecting:
            return "  FRIDAY   ·   " + clean(ui.inspection_name)
        path = clean(ui.rt.workspace)
        title = clean(ui.sessions[ui.state.sid].title or "New session")
        label = f"  FRIDAY   ·   {path}"
        if get_cwidth(label) > width():
            label = "  FRIDAY   ·   …/" + clean(ui.rt.workspace.name)
        return f"{label}   ·   {title}"

    root = HSplit([
        ConditionalContainer(bar(header_text, "header"), Condition(lambda: ui.header)),
        Window(transcript),
        ConditionalContainer(Window(FormattedTextControl(agent_lines), wrap_lines=False,
                                    height=lambda: min(3, len(active_agents()))),
                             Condition(lambda: bool(active_agents()))),
        pane, bar(activity),
        Window(height=1, char="─", style="class:input-rule"), ui.editor,
        Window(height=1, char="─", style="class:input-rule"),
        CompletionsMenu(max_height=10, scroll_offset=1, extra_filter=~pending),
        bar(footer, "footer"),
    ])
    layout = Layout(root, focused_element=ui.editor)
    for control in layout.find_all_controls():
        control.mouse_handler = partial(mouse_handler, control, control.mouse_handler)
    app = Application(layout=layout, key_bindings=kb,
                      full_screen=True, mouse_support=Condition(lambda: not ui.select_text),
                      input=ui.input, output=ui.output,
                      min_redraw_interval=0.05, style=DynamicStyle(lambda: ui.palette.style))
    app.timeoutlen = 0.25
    return app
