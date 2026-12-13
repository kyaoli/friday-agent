"""Eight historical upstream issues, with independently written regression tests.

Run python -m eval.e2e.issues once to cache the pinned sources and verify
the negative (parent) and positive (upstream fix) controls before a live run.
"""

from dataclasses import dataclass
from functools import cache
from io import BytesIO
import os
from pathlib import Path
import stat
import subprocess
import tarfile
import tempfile
from textwrap import indent

from .exercises import _run_tests


CACHE = Path(__file__).resolve().parents[2] / ".friday/eval_cache/issue-src"


@dataclass(frozen=True)
class Issue:
    repo: str
    before: str
    fixed: str
    description: str
    regression: str


ISSUES = {
    "dotenv-600": Issue(
        "theskumar/python-dotenv",
        "49515afee2d50c33cad9419b3800b3a0dc93fc59",
        "f5485a61eefa5e686d6d5bdc7aa9ad6b104b1e92",
        "dotenv_values reads 'KEY= # comment' as the comment text. An unquoted "
        "empty value followed by whitespace and a comment should yield an empty "
        "string. Keep literal hashes, quoted values and ordinary comments working.",
        r"""
from dotenv import dotenv_values
from io import StringIO

stream = StringIO("A=    # none\nB=\t#skip\nC=#123\nD=x#y # ok\nE=' #abc'\nF=5")
self.assertEqual(dict(dotenv_values(stream=stream)),
                 dict(A="", B="", C="#123", D="x#y", E=" #abc", F="5"))
""",
    ),
    "dotenv-637": Issue(
        "theskumar/python-dotenv",
        "68ea2d10dd8e97e6dea67c32742085f27729e3fe",
        "bca6644d9aedbe287b792b756b3ae3d650cd0d3a",
        "When a UTF-8 .env file starts with a byte order mark, dotenv_values "
        "includes it in the first key or fails to parse an export statement. "
        "Handle the initial BOM, including for text streams, without stripping "
        "BOM characters inside values or changing BOM-free input.",
        r"""
from dotenv import dotenv_values
from io import StringIO

for prefix in ("\ufeff", "\ufeffexport ", ""):
    stream = StringIO(prefix + 'PORT=9000\nMARK="x\ufeffy"\n')
    self.assertEqual(dict(dotenv_values(stream=stream)), dict(PORT="9000", MARK="x\ufeffy"))
""",
    ),
    "packaging-1500": Issue(
        "pypa/packaging",
        "a00861f4cb12f5705a95e277862cdcd7387abfde",
        "5a7d3386d2777180a381eb947f21293124ce8df5",
        "packaging.requirements.Requirement rejects 'demo===vendor,>= 1'. "
        "An arbitrary equality specifier followed by another specifier with "
        "whitespace between operator and version should parse normally, also "
        "with parentheses or markers. Invalid specifiers must still be rejected.",
        r"""
from packaging.requirements import Requirement, InvalidRequirement

for text in ("===custom,!= 2", "(===custom,!= 2)", "===custom, != 2"):
    req = Requirement("lib" + text + "; python_version >= '3'")
    self.assertEqual({(s.operator, s.version) for s in req.specifier},
                     {("===", "custom"), ("!=", "2")})
    self.assertIsNotNone(req.marker)
self.assertEqual(len(Requirement("lib===a,>= 3.1").specifier), 2)
with self.assertRaises(InvalidRequirement):
    Requirement("lib===a,<= xyz")
""",
    ),
    "packaging-1204": Issue(
        "pypa/packaging",
        "20262cf73c9a3b55eea0ce305fb5a8111911ef3c",
        "5c163f5382fb6cba408b7c42efb8a03ffa041f4b",
        "Pickling and unpickling a packaging.requirements.Requirement loses "
        "the explicit specifier.prereleases override. Preserve all three states "
        "(True, False, None) and existing requirement details. Keep loading "
        "older pickles with string-only or dictionary state.",
        r"""
import pickle
from packaging.requirements import Requirement

for mode in (False, True, None):
    req = Requirement("sample[fast]>=2; python_version >= '3'")
    req.specifier.prereleases = mode
    loaded = pickle.loads(pickle.dumps(req))
    self.assertIs(loaded.specifier.prereleases, mode)
    self.assertEqual(str(loaded), str(req))
old = Requirement("legacy!=2")
for state in (str(old), vars(old).copy()):
    loaded = Requirement.__new__(Requirement)
    loaded.__setstate__(state)
    self.assertEqual(str(loaded), str(old))
""",
    ),
    "attrs-1479": Issue(
        "python-attrs/attrs",
        "f3bcc37c3d2dc3199715f825a86b748c3b3805f9",
        "862696afb52fb7c0d47d45e05ec4feb844c11001",
        "In attrs.define, the field_transformer sees alias=None for fields "
        "without an explicit alias. Make the normal constructor aliases available "
        "to the hook, including private fields. Preserve explicit aliases and "
        "let the hook override aliases.",
        r"""
import attrs
seen = []
def transform(cls, fields):
    seen.extend(f.alias for f in fields)
    return [f.evolve(alias="value") if f.name == "amount" else f for f in fields]

@attrs.define(field_transformer=transform)
class Entry:
    _label: str
    amount: int
    opt: int = attrs.field(alias="choice")

self.assertEqual(seen, ["label", "amount", "choice"])
item = Entry(label="foo", value=5, choice=9)
self.assertEqual((item._label, item.amount, item.opt), ("foo", 5, 9))
""",
    ),
    "attrs-1284": Issue(
        "python-attrs/attrs",
        "689a0e64012d1e576ebd99e786a254bc537582c6",
        "09161fc9181bf94aa3bbc5509c663d736a9553dc",
        "An attr.define class breaks when __attrs_pre_init__ accepts a "
        "keyword-only field with a default. The hook must receive the effective "
        "value both for omitted and supplied arguments. Keep positional fields "
        "and keyword-only enforcement working.",
        r"""
import attr
calls = []
@attr.define
class Row:
    key: str
    count: int = attr.field(kw_only=True, default=7)
    def __attrs_pre_init__(self, key, *, count):
        calls.append((key, count))

self.assertEqual(Row("a").count, 7)
self.assertEqual(Row("b", count=0).count, 0)
self.assertEqual(calls, [("a", 7), ("b", 0)])
with self.assertRaises(TypeError):
    Row("c", 3)
""",
    ),
    "semver-529": Issue(
        "python-semver/python-semver",
        "72aba3e5f24239a1e7e6494d4a0845c59e33559e",
        "011d37aced80bd24b6744717132b0126aa537967",
        "Slicing semver.Version silently drops missing version parts. Raise "
        "IndexError if any selected part is undefined, or the selection is "
        "empty. Inspect only the indices actually selected by a slice, including "
        "steps. Keep scalar indexing and fully defined slices working.",
        r"""
from semver import Version
v = Version.parse("3.8.2+local")
for key in (slice(0, 4), slice(1, 1), slice(4, 0, -1), 3):
    with self.assertRaises(IndexError):
        v[key]
self.assertEqual(v[0:20:2], (3, 2, "local"))
self.assertEqual(v[4], "local")
self.assertEqual(Version.parse("7.5.1-a+b")[:8], (7, 5, 1, "a", "b"))
""",
    ),
    "semver-497": Issue(
        "python-semver/python-semver",
        "94debf9d3e714ccb08ca7c0199b5bce96cfd7687",
        "bcd151fa63df3053b9f30e698e9ae1020187be1a",
        "semver.Version.next_version('prerelease', token) can return an older "
        "version when switching from rc to alpha. If switching tokens would "
        "go backwards, advance the patch and restart the requested token at .1. "
        "Keep the patch on forward transitions, increment matching tokens, "
        "clear build metadata and leave the original version unchanged.",
        r"""
from semver import Version
for current, token, expected in (
    ("rc.8", "beta", "2.7.9-beta.1"),
    ("beta.7", "alpha", "2.7.9-alpha.1"),
    ("alpha.4", "beta", "2.7.8-beta.1"),
    ("beta.3", "beta", "2.7.8-beta.4"),
):
    text = "2.7.8-" + current + "+ci"
    v = Version.parse(text)
    result = v.next_version("prerelease", token)
    self.assertGreater(result, v)
    self.assertEqual(str(result), expected)
    self.assertEqual(str(v), text)
""",
    ),
}
IDS = tuple(ISSUES)
SOURCES = {key: f"https://github.com/{issue.repo}/issues/{key.split('-')[-1]}"
           for key, issue in ISSUES.items()}


@cache
def _sources(repo, revision):
    directory = CACHE / repo.split("/")[-1]
    if not directory.exists():
        directory.mkdir(parents=True)
        subprocess.run(["git", "init", "--bare", "-q", directory], check=True)
    git = ["git", "-C", str(directory)]
    if subprocess.run([*git, "cat-file", "-e", revision], stderr=subprocess.DEVNULL).returncode:
        subprocess.run([*git, "fetch", "--depth=1", "--no-tags",
                        f"https://github.com/{repo}.git", revision], check=True, timeout=120)
    data = subprocess.check_output([*git, "archive", revision, "src", "LICENSE*"])
    files = {}
    with tarfile.open(fileobj=BytesIO(data)) as archive:
        for member in archive:
            if not member.isfile():
                continue
            if member.name.startswith("LICENSE") or member.name.endswith(".py"):
                name = member.name.removeprefix("src/")
                if Path(name).is_absolute() or ".." in Path(name).parts:
                    raise ValueError("Invalid source path")
                files[name] = archive.extractfile(member).read()
    if not any(name.endswith("/__init__.py") for name in files):
        raise ValueError("Missing package source")
    return files


def _write(workspace, files):
    for name, data in files.items():
        target = workspace / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)


def prepare(task_id: str, workspace: Path) -> str:
    issue = ISSUES[task_id]
    _write(workspace, _sources(issue.repo, issue.before))
    return (f"Fix this bug in the supplied {issue.repo} Python package. "
            "Edit existing .py files only; no new dependencies. The package is "
            "importable from this directory with python3 -B -S. You can run "
            "local examples; hidden regression tests will check your changes.\n\n"
            + issue.description)


def _read_source(workspace, name):
    # Never follow model-supplied links, even in parent directories. Some
    # upstream files exceed the 64 KiB limit of the exercise grader.
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    fd = os.open(workspace, flags | os.O_DIRECTORY)
    try:
        for part in Path(name).parts[:-1]:
            child = os.open(part, flags | os.O_DIRECTORY, dir_fd=fd)
            os.close(fd)
            fd = child
        with os.fdopen(os.open(Path(name).name, flags, dir_fd=fd), "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > 262144:
                raise ValueError("Invalid package file")
            return stream.read()
    finally:
        os.close(fd)


def grade(task_id: str, workspace: Path) -> dict[str, bool]:
    issue = ISSUES[task_id]
    source = _sources(issue.repo, issue.before)
    checks = {"source_files": False, "source_changed": False, "regression": False}
    try:
        files = {name: _read_source(workspace, name)
                 for name in source if name.endswith(".py")}
    except (OSError, ValueError):
        return checks
    checks["source_files"] = True
    checks["source_changed"] = any(data != source[name] for name, data in files.items())
    with tempfile.TemporaryDirectory() as staging:
        directory = Path(staging)
        _write(directory, files)
        suite = ("import unittest\nclass Regression(unittest.TestCase):\n"
                 "    def test_behavior(self):\n" + indent(issue.regression, "        "))
        (directory / "regression.py").write_text(suite)
        checks["regression"] = _run_tests(directory, "regression.py")
    return checks


if __name__ == "__main__":
    for key, case in ISSUES.items():
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            prepare(key, root)
            before = grade(key, root)
            _write(root, _sources(case.repo, case.fixed))
            after = grade(key, root)
            print(key, before, after, flush=True)
            if not before["source_files"] or before["regression"] or not all(after.values()):
                raise SystemExit(f"Control failed for {key}")
