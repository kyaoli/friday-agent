"""Render into styled text fragments. Only prompt_toolkit writes to the terminal."""

from functools import lru_cache
import json
import re

from rich.color import ColorType
from rich.theme import Theme
from rich.console import Console, Group
from rich.markdown import Markdown
from rich.table import Table
from rich.text import Text

from .state import Block
from .theme import ANSI, TERMINAL

# Consume complete (and unterminated) terminal control strings before filtering C0/C1.
_CONTROLS = re.compile(
    r"(?:\x1b\]|\x9d)[^\x07\x1b\x9c]*(?:\x07|\x1b\\|\x9c)?"
    r"|(?:\x1b[P^_X]|[\x90\x98\x9e\x9f])[^\x1b\x9c]*(?:\x1b\\|\x9c)?"
    r"|(?:\x1b\[|\x9b)[0-?]*[ -/]*[@-~]?"
    r"|\x1b[ -/]*[@-~]|[\x00-\x08\x0b-\x1f\x7f-\x9f]"
)
def clean(value):
    return _CONTROLS.sub("", str(value)).expandtabs(4)


@lru_cache(maxsize=128)
def _style(style, adaptive):
    if not style:
        return ""
    parts = []
    for prefix, color in (("", style.color), ("bg:", style.bgcolor)):
        if color is None:
            continue
        if color.type == ColorType.DEFAULT:
            value = "ansidefault"
        elif color.type == ColorType.STANDARD:
            value = "ansi" + ANSI[color.number]
        elif adaptive:
            # Pygments emits RGB for syntax. Follow the terminal's default pair.
            value = "ansidefault"
        else:
            value = color.get_truecolor().hex
        parts.append(prefix + value)
    for attr in ("bold", "italic", "underline"):
        if getattr(style, attr):
            parts.append(attr)
    return " ".join(parts)


@lru_cache(maxsize=3)
def markdown_theme(p):
    styles = {f"markdown.h{i}": "bold " + p.accent for i in range(1, 7)}
    styles.update({"markdown.link": p.border, "markdown.link_url": "underline " + p.border,
                   "markdown.block_quote": p.muted, "markdown.code": f"{p.accent} on {p.tool}",
                   "markdown.code_block": p.fg, "markdown.table.border": p.border,
                   "markdown.table.header": p.accent, "markdown.item.number": p.border})
    return Theme(styles)


def fragments(value, width, palette=TERMINAL):
    console = Console(width=max(1, width), color_system="truecolor", theme=markdown_theme(palette), highlight=False)
    result = []
    for segment in console.render(value, console.options):
        if not segment.control:
            result.append((_style(segment.style, palette == TERMINAL), segment.text))
    if result and result[-1][1].endswith("\n"):
        style, text = result[-1]
        result[-1] = (style, text[:-1])
    return result


@lru_cache(maxsize=256)
def _settled(block, width, expanded, palette):
    return _render(block, width, expanded, palette)


@lru_cache(maxsize=1)
def _draft(block, width, expanded, palette):
    return _render(block, width, expanded, palette)


def render(block: Block, width: int, expanded=False, palette=TERMINAL):
    cached = _draft if block.kind == "assistant" and not block.seq else _settled
    return cached(block, width, expanded, palette)


def _render(block, width, expanded, palette):
    title = clean(block.title)
    if block.kind == "tool":
        icon = {"pending": "○", "completed": "✓", "denied": "⊘"}.get(block.status, "!")
        color, surface = {
            "completed": (palette.success, palette.tool_ok), "pending": (palette.muted, palette.tool),
            "denied": (palette.warning, palette.tool_bad),
        }.get(block.status, (palette.error, palette.tool_bad))
        heading = Text.assemble(("│ ", palette.muted), (icon + " " + clean(block.status), color), "  ", (title, "bold"))
        heading.style = f"{palette.fg} on {surface}"
        preview = " ".join(clean(block.text[:300]).split())
        if not expanded:
            heading.append("  " + preview, style=palette.muted)
            heading.overflow = "ellipsis"
            heading.no_wrap = True
            return fragments(heading, width, palette)
        try:
            args = json.dumps(json.loads(block.text), ensure_ascii=False, indent=2)
        except (ValueError, RecursionError):
            args = block.text
        lines = [heading, Text("Arguments", style=palette.muted), Text(clean(args))]
        if block.output:
            lines.extend([Text("Output", style=palette.muted), Text(clean(block.output[:8192]))])
        if block.child:
            lines.append(Text("Child · /resume " + clean(block.child), style=palette.accent))
        if block.spill:
            lines.append(Text("Stored output · " + clean(block.spill), style=palette.muted))
        return fragments(Group(*lines), width, palette)
    heading = Text(title, style="bold " + (palette.accent if block.kind == "assistant" else palette.muted))
    if block.kind == "user":
        heading = Text("┃ You ", style=f"bold {palette.border} on {palette.user}")
    elif block.kind == "assistant":
        heading = Text("◆ Friday", style="bold " + palette.accent)
    if block.columns and width < 32:
        lines = [Text(" · ".join(clean(cell) for cell in row)) for row in block.rows]
        body = Group(*lines)
    elif block.columns:
        table = Table(box=None, padding=(0, 1), collapse_padding=True, header_style=palette.accent)
        for name in block.columns:
            table.add_column(name, overflow="fold")
        for row in block.rows:
            table.add_row(*(Text(clean(cell)) for cell in row))
        body = table
    elif block.kind == "assistant":
        body = Markdown(clean(block.text), hyperlinks=False, code_theme=palette.syntax)
    else:
        body = Text(clean(block.text))
    return fragments(Group(heading, body), width, palette)

