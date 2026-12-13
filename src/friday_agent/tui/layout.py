"""Terminal layout and input bindings. All output passes through one renderer."""

from dataclasses import replace
from functools import lru_cache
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
        self.start = 0
        self.height = 1
        self.maximum = 0

    def is_focusable(self):
        return self.modal

    def create_content(self, width, height):
        ui = self.ui
        lines = []
        if self.modal and ui.approval:
            pending = ui.approval
            # Keep controls visible as escaped text so the exact command can be reviewed.
            arguments = "".join(c if c.isprintable() or c == "\n" else ascii(c)[1:-1] for c in pending.arguments)
            for value in (pending.name, pending.reason, arguments):
                lines.extend(split_lines(fragments(Text(clean(value)), max(1, width), ui.palette)))
        elif not self.modal:
            if not ui.state.seq and not ui.state.blocks and not ui.state.draft:
                welcome = Text(clean(ui.rt.workspace_for(ui.state.sid)) + "\n", style=ui.palette.fg)
                welcome.append(f"{clean(ui.rt.model)}  ·  {ui.effective_mode}  ·  {ui.theme_choice}", ui.palette.accent)
                welcome.append("\nShift+Tab mode · / commands · F3 theme · Ctrl+O tools · F2 header", ui.palette.muted)
                card = Panel(welcome, title="Friday", title_align="left", border_style=ui.palette.border,
                             expand=False, padding=(0, 1))
                lines.extend(split_lines(fragments(card, width, ui.palette)))
            if ui.state.trimmed:
                lines.append([("class:muted", "/older to load previous messages")])
            for block in ui.state.blocks:
                expanded = ui.expanded and block.kind == "tool"
                if expanded and block.spill.startswith("spill_"):
                    path = ui.rt.root / "spills" / ui.state.sid / block.spill
                    block = replace(block, spill=str(path))
                lines.extend(settled_lines(block, max(1, width), expanded, ui.palette))
                lines.append([])
            if ui.state.draft:
                draft = Block("assistant", "Friday", ui.state.draft)
                lines.extend(split_lines(render(draft, max(1, width), palette=ui.palette)))
        self.height = max(1, height)
        self.maximum = max(0, len(lines) - self.height)
        offset = ui.modal_scroll if self.modal else ui.scroll
        self.start = min(self.maximum, offset) if offset is not None else self.maximum
        visible = lines[self.start:self.start + self.height] or [[]]
        return UIContent(get_line=lambda n: visible[n], line_count=len(visible), show_cursor=False)

    def move(self, lines):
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
    placeholder = ConditionalProcessor(
        AfterInput([("class:muted", "Ask Friday anything · / commands · Shift+Tab mode · F3 theme")]),
        Condition(lambda: not ui.editor.text and not ui.approval))
    ui.editor = TextArea(multiline=True, wrap_lines=True, prompt=[("class:header", "❯ ")], history=history,
                         completer=completer, complete_while_typing=True, auto_suggest=AutoSuggestFromHistory(),
                         input_processors=[placeholder], height=input_height, style="class:editor")
    buffer = ui.editor.buffer

    def bar(text, style="muted"):
        return Window(FormattedTextControl(text), height=1, style="class:" + style, wrap_lines=False)

    def activity():
        if ui.feedback_until > monotonic():
            return "  " + clean(ui.feedback)
        if ui.scroll is not None:
            return "  ↑ Scrolled · PgDn to jump to bottom"
        if not ui.task:
            return "  Alt+Enter newline  ·  Ctrl+O tool details"
        elapsed = max(0, monotonic() - ui.started)
        spinner = "◐◓◑◒"[int(elapsed * 6) % 4]
        label = ui.state.activity if ui.operation == "Turn" else ui.operation
        return f"  {spinner} {clean(label)}  {elapsed:.0f}s  ·  Ctrl+C cancel"

    def footer():
        mode = ui.effective_mode
        pill = " " + mode + " "
        fields = ["⇧Tab", ui.state.sid[:10], "sandbox " + ui.rt.sandbox, "approval " + ui.rt.policy.approval,
                  clean(ui.rt.model), ui.state.activity if ui.task else "Idle", f"{ui.totals['turns']} turns"]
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
        complete_line = definition and ((not space and definition.args != "ID") or arg in completer.arguments(cmd))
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
    root = HSplit([
        ConditionalContainer(bar("  FRIDAY   /   Agent workspace", "header"), Condition(lambda: ui.header)),
        Window(transcript), pane, bar(activity),
        Window(height=1, char="─", style="class:input-rule"), ui.editor,
        Window(height=1, char="─", style="class:input-rule"),
        CompletionsMenu(max_height=10, scroll_offset=1, extra_filter=~pending),
        bar(footer, "footer"),
    ])
    app = Application(layout=Layout(root, focused_element=ui.editor), key_bindings=kb,
                      full_screen=True, mouse_support=False, input=ui.input, output=ui.output,
                      min_redraw_interval=0.05, style=DynamicStyle(lambda: ui.palette.style))
    app.timeoutlen = 0.25
    return app
