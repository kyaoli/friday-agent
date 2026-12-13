"""Fixed, public Exercism Python practice tasks. Tests are visible, not a holdout."""

from functools import cache
import os
from pathlib import Path
import stat
import subprocess
import tarfile
import tempfile
from urllib.request import urlopen


REVISION = "1cc1ba5719672d8cf2342c7b3e3cb5030f40d863"
SOURCE = f"https://github.com/exercism/python/tree/{REVISION}/exercises/practice"
URL = f"https://codeload.github.com/exercism/python/tar.gz/{REVISION}"
ARCHIVE = Path(__file__).resolve().parents[2] / f".friday/eval_cache/exercism-{REVISION}.tar.gz"

# Hand-selected before running either arm. Each row spans official difficulties
# 2, 3, 4, 5+ in order, so both 20-task halves have the same tier proportions.
DIFFICULTY = {
    "matching-brackets": 2, "circular-buffer": 3, "change": 4, "forth": 5,
    "word-count": 2, "game-of-life": 3, "variable-length-quantity": 4, "book-store": 7,
    "phone-number": 2, "poker": 3, "tournament": 4, "rest-api": 8,
    "transpose": 2, "tree-building": 3, "rail-fence-cipher": 4, "bowling": 5,
    "roman-numerals": 2, "ocr-numbers": 3, "linked-list": 4, "dominoes": 7,
    "run-length-encoding": 2, "wordy": 3, "spiral-matrix": 4, "custom-set": 5,
    "pig-latin": 2, "robot-simulator": 3, "go-counting": 4, "sgf-parsing": 7,
    "sublist": 2, "simple-linked-list": 3, "all-your-base": 4, "react": 6,
    "yacht": 2, "connect": 3, "flower-field": 4, "word-search": 6,
    "luhn": 2, "rectangles": 3, "scale-generator": 4, "pov": 9,
}
IDS = tuple(DIFFICULTY)


def _names(task_id):
    if task_id not in IDS:
        raise ValueError("Unknown Exercism task")
    stem = task_id.replace("-", "_")
    return stem + ".py", stem + "_test.py"


@cache
def _sources():
    if not ARCHIVE.exists():
        ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ARCHIVE.parent) as staging:
            path = Path(staging) / "source.tar.gz"
            with urlopen(URL, timeout=60) as response:
                data = response.read(8 << 20)
            path.write_bytes(data)
            sources = _read_sources(path)
            path.replace(ARCHIVE)
            return sources
    return _read_sources(ARCHIVE)


def _read_sources(path):
    # Read selected regular files directly. Never extract the upstream repository
    # (including reference implementations) into a model-visible workspace.
    prefix = f"python-{REVISION}/"
    files = {"LICENSE"}
    for task_id in IDS:
        files.update(f"exercises/practice/{task_id}/{name}" for name in
                     (*_names(task_id), ".docs/instructions.md", ".docs/instructions.append.md",
                      ".docs/introduction.md"))
    sources = {}
    with tarfile.open(path, "r:gz") as archive:
        for member in archive:
            name = member.name.removeprefix(prefix)
            if member.name.startswith(prefix) and name in files and member.isfile():
                sources[name] = archive.extractfile(member).read()
    for name in files:
        if not name.endswith(("introduction.md", "instructions.append.md")) and not sources.get(name):
            raise ValueError(f"Missing pinned exercise source: {name}")
    return sources


def prepare(task_id: str, workspace: Path) -> str:
    solution, tests = _names(task_id)
    source = _sources()
    root = f"exercises/practice/{task_id}/"
    for name in (solution, tests):
        (workspace / name).write_bytes(source[root + name])
    (workspace / "LICENSE").write_bytes(source["LICENSE"])
    instructions = "\n\n".join(source[root + ".docs/" + name].decode().strip()
                               for name in ("introduction.md", "instructions.md", "instructions.append.md")
                               if root + ".docs/" + name in source)
    return (f"Implement the Exercism Python exercise in {solution}. Edit only that file. "
            f"Use the Python standard library. Run python3 -m unittest {tests} to verify it. "
            "The original public tests will be restored for grading.\n\n" + instructions)


# Execute only in a new mount, process and network namespace. The wall timeout
# also bounds processes stalled during imports or test collection.
_RUNNER = """
import importlib, os, resource, sys, unittest
resource.setrlimit(resource.RLIMIT_CPU, (5, 5))
resource.setrlimit(resource.RLIMIT_AS, (256 << 20, 256 << 20))
resource.setrlimit(resource.RLIMIT_FSIZE, (4096, 4096))
resource.setrlimit(resource.RLIMIT_NPROC, (1, 1))
report = os.dup(1)
os.dup2(os.open('/dev/null', os.O_WRONLY), 1)
sys.path.append('/work')
module = importlib.import_module(sys.argv[1])
suite = unittest.defaultTestLoader.loadTestsFromModule(module)
count = suite.countTestCases()
result = unittest.TestResult()
suite.run(result)
if count and result.testsRun == count and not result.skipped and result.wasSuccessful():
    os.write(report, b'passed')
else:
    sys.exit(1)
"""


def _run_tests(directory, tests):
    cmd = [
        "/usr/bin/bwrap", "--unshare-all", "--unshare-user", "--disable-userns",
        "--new-session", "--die-with-parent", "--clearenv",
        "--ro-bind", "/usr/bin/python3", "/usr/bin/python3",
        "--ro-bind", "/usr/lib", "/usr/lib", "--symlink", "usr/lib", "/lib",
        "--ro-bind", "/usr/lib64", "/usr/lib64",
        "--symlink", "usr/lib64", "/lib64", "--dev", "/dev",
        "--ro-bind", str(directory), "/work", "--chdir", "/work",
        "/usr/bin/python3", "-I", "-S", "-B", "-c", _RUNNER, tests.removesuffix(".py"),
    ]
    with tempfile.TemporaryFile() as out:
        try:
            result = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=out,
                                    stderr=subprocess.DEVNULL, timeout=10)
        except subprocess.TimeoutExpired:
            return False
        out.seek(0)
        return result.returncode == 0 and out.read() == b"passed"


def _read_regular(path):
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as f:
            info = os.fstat(fd)
            if stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                data = f.read(65537)
                if 0 < len(data) <= 65536:
                    return data
    except OSError:
        return None


def grade(task_id: str, workspace: Path) -> dict[str, bool]:
    solution, tests = _names(task_id)
    root = f"exercises/practice/{task_id}/"
    source = _sources()
    original_tests = source[root + tests]
    data = _read_regular(workspace / solution)
    checks = {"solution_file": data is not None and data != source[root + solution],
              "tests_unchanged": _read_regular(workspace / tests) == original_tests,
              "official_tests": False}
    if data is not None:
        with tempfile.TemporaryDirectory() as staging:
            directory = Path(staging)
            (directory / solution).write_bytes(data)
            (directory / tests).write_bytes(original_tests)
            checks["official_tests"] = _run_tests(directory, tests)
    return checks
