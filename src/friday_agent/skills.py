"""List installed skill headers and load an individual document by name."""

from contextlib import contextmanager
import os
from pathlib import Path
import re
import stat

import yaml

from .tools import FILE_FLAGS, LIMIT, open_directory


@contextmanager
def _open_skill(path):
    with open_directory(path.parent) as directory:
        fd = os.open(path.name, FILE_FLAGS, dir_fd=directory)
    with os.fdopen(fd, "r", encoding="utf-8") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > LIMIT:
            raise ValueError("Expected a single-link SKILL.md of at most 64 KiB.")
        yield stream


def _metadata(path):
    with _open_skill(path) as stream:
        if stream.readline(5).rstrip("\r\n") != "---":
            raise ValueError("Skill requires YAML frontmatter.")
        header = []
        remaining = 8192
        while remaining > 0:
            line = stream.readline(remaining)
            if line.rstrip("\r\n") == "---":
                break
            if not line:
                raise ValueError("Unterminated skill frontmatter.")
            header.append(line)
            remaining -= len(line)
        else:
            raise ValueError("Skill frontmatter exceeds 8 KiB.")
    meta = yaml.safe_load("".join(header))
    if not isinstance(meta, dict):
        raise ValueError("Invalid skill metadata.")
    name, description = meta.get("name"), meta.get("description")
    if (not isinstance(name, str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]*", name)
            or not isinstance(description, str) or not description.strip()):
        raise ValueError("Expected a skill name and a nonempty description.")
    return name, " ".join(description.split())


class SkillLibrary:
    def __init__(self, root: Path | None = None, *, extra_roots=()):
        root = Path(root) if root is not None else Path(__file__).with_name("builtin_skills")
        self._files: dict[str, Path] = {}
        self.metadata: dict[str, str] = {}
        self.invalid = []
        for directory in (root, *extra_roots):
            # The first root wins. A workspace cannot change a bundled or user skill.
            local_names = set()
            base = Path(directory).absolute()
            paths = sorted(base.glob("*/SKILL.md"))
            for scope in sorted(base.glob("@*")):
                if not scope.is_symlink() and scope.is_dir():
                    paths.extend(sorted(scope.glob("*/SKILL.md")))
            for path in paths:
                if path.is_symlink() or path.parent.is_symlink() or not path.is_file():
                    continue
                try:
                    name, description = _metadata(path)
                except (OSError, ValueError, yaml.YAMLError):
                    self.invalid.append(f"{path.relative_to(base)}: check file access and YAML name/description")
                    continue
                if name in local_names:
                    self.invalid.append(f"{path.relative_to(base)}: duplicate skill name")
                    continue
                local_names.add(name)
                if name not in self._files:
                    self._files[name] = path
                    self.metadata[name] = description

    def load(self, name: str) -> str:
        if not isinstance(name, str) or name not in self._files:
            raise ValueError("Unknown skill. Select a name from the skill catalog.")
        try:
            with _open_skill(self._files[name]) as stream:
                body = stream.read(LIMIT + 1)
                if len(body.encode()) > LIMIT:
                    raise ValueError("Skill body exceeds 64 KiB.")
                return body
        except OSError:
            raise ValueError("Skill document is unavailable.") from None

    @property
    def catalog(self) -> str:
        lines = [f"- {name}: {description}" for name, description in self.metadata.items()]
        lines.extend(f"Skipped {problem}" for problem in self.invalid)
        return "\n".join(lines)
