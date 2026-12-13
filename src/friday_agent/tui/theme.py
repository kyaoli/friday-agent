"""Terminal palettes and private, atomic UI preferences."""

from dataclasses import dataclass
from functools import cached_property
import json
import os
from pathlib import Path
import tempfile

from prompt_toolkit.styles import Style

CHOICES = ("auto", "light", "dark")
ANSI = ("black", "red", "green", "yellow", "blue", "magenta", "cyan", "white",
        "brightblack", "brightred", "brightgreen", "brightyellow", "brightblue",
        "brightmagenta", "brightcyan", "brightwhite")


@dataclass(frozen=True)
class Palette:
    name: str
    canvas: str
    fg: str
    muted: str
    accent: str
    border: str
    success: str
    warning: str
    error: str
    user: str
    tool: str
    tool_ok: str
    tool_bad: str
    menu: str
    selected: str
    selection_fg: str
    footer: str
    footer_fg: str
    syntax: str

    @cached_property
    def style(self):
        def pt(color):
            return color if color.startswith("#") else "ansi" + color.replace("_", "")

        def pair(fg, bg):
            return f"{pt(fg)} bg:{pt(bg)}"

        menu = pair(self.fg, self.menu)
        current = pair(self.selection_fg, self.selected) + " bold"
        badge = " bold reverse" if self.name == "terminal" else " bold"
        if self.name == "terminal":
            current += " reverse"
        return Style.from_dict({
            "": pair(self.fg, self.canvas), "editor": pt(self.fg),
            "header": "bold " + pt(self.accent), "input-rule": pt(self.border),
            "muted": pt(self.muted), "auto-suggestion": pt(self.muted),
            "approval": pt(self.warning), "footer": pair(self.footer_fg, self.footer),
            "mode.read-only": pair(self.success, self.tool_ok) + badge,
            "mode.workspace-write": pair(self.border, self.user) + badge,
            "mode.full-access": pair(self.warning, self.tool_bad) + badge,
            "approval.selected": pair(self.warning, self.tool) + badge,
            "completion-menu": menu, "completion-menu.completion": menu,
            "completion-menu.completion.current": current,
            "completion-menu.meta.completion": pair(self.muted, self.menu),
            "completion-menu.meta.completion.current": current,
            "scrollbar.background": pair(self.muted, self.menu), "scrollbar.button": pt(self.border),
        })


LIGHT = Palette(
    name="light", canvas="#ffffff", fg="#2d3139", muted="#68707d", accent="#8b35b8", border="#2563eb",
    success="#057a55", warning="#b45309", error="#c82333", user="#e6ebf7", tool="#eef1f4",
    tool_ok="#e5f3eb", tool_bad="#fbeaec", menu="#eef1f7", selected="#d9e2f8", selection_fg="#1d4ed8",
    footer="#e5e9f2", footer_fg="#333b48", syntax="friendly",
)
DARK = Palette(
    name="dark", canvas="#171a21", fg="#e4e6eb", muted="#9ca3af", accent="#c084fc", border="#7aa2f7",
    success="#4ade80", warning="#f5b951", error="#f87171", user="#242a46", tool="#252b35",
    tool_ok="#1b332b", tool_bad="#38262d", menu="#1c222e", selected="#2d3a54", selection_fg="#c084fc",
    footer="#1a212c", footer_fg="#cbd5e1", syntax="monokai",
)
TERMINAL = Palette(
    name="terminal", canvas="default", fg="default", muted="bright_black", accent="magenta",
    border="blue", success="green", warning="yellow", error="red", user="default", tool="default",
    tool_ok="default", tool_bad="default", menu="default", selected="default", selection_fg="default",
    footer="default", footer_fg="default", syntax="default",
)


def resolve(choice):
    if choice == "auto":
        slots = os.environ.get("COLORFGBG", "").split(";")
        if len(slots) < 2 or not slots[-1].isascii() or not slots[-1].isdigit():
            return TERMINAL
        bg = int(slots[-1])
        return LIGHT if bg >= 7 and bg != 8 else DARK
    return {"light": LIGHT, "dark": DARK}[choice]


def preference(root, flag):
    if flag in CHOICES:
        return flag
    try:
        data = json.loads((root / "ui.json").read_text())
        if isinstance(data, dict) and data.get("theme") in CHOICES:
            return data["theme"]
    except (OSError, ValueError):
        pass
    env = os.getenv("FRIDAY_THEME")
    return env if env in CHOICES else "auto"


def save(root, choice):
    with tempfile.NamedTemporaryFile(mode="w", dir=root, prefix=".ui-", delete=False) as temp:
        path = Path(temp.name)
        try:
            json.dump({"theme": choice}, temp)
            temp.flush()
            os.replace(path, root / "ui.json")
        finally:
            path.unlink(missing_ok=True)
