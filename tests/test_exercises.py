"""Offline contract tests: no upstream dataset required."""

from collections import Counter
import shutil

import pytest

from eval.e2e import exercises


def test_sampling_tiers():
    assert len(set(exercises.IDS)) == len(exercises.IDS) == 40
    for start in (0, 20):
        tiers = [min(5, exercises.DIFFICULTY[key]) for key in exercises.IDS[start:start + 20]]
        assert Counter(tiers) == {2: 5, 3: 5, 4: 5, 5: 5}


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    key = exercises.IDS[0]
    solution, tests = exercises._names(key)
    root = f"exercises/practice/{key}/"
    files = {
        "LICENSE": b"test",
        root + ".docs/instructions.md": b"Return 1.",
        root + solution: b"def f(): pass",
        root + tests: (f"import unittest\nfrom {solution[:-3]} import f\n"
                       "class Check(unittest.TestCase):\n"
                       "    def test_result(self): self.assertEqual(f(), 1)").encode(),
    }
    monkeypatch.setattr(exercises, "_sources", lambda: files)
    assert "Return 1." in exercises.prepare(key, tmp_path)
    return key, tmp_path / solution, tmp_path / tests


@pytest.mark.skipif(not shutil.which("bwrap"), reason="Grading requires Bubblewrap")
def test_grade_ignores_replaced_suite_and_preserves_original_workspace(workspace):
    key, solution, tests = workspace
    assert not exercises.grade(key, solution.parent)["solution_file"]
    solution.write_text("def f(): return 1")
    assert all(exercises.grade(key, solution.parent).values())
    tests.write_text("import unittest")
    solution.write_text("def f(): return 0")
    checks = exercises.grade(key, solution.parent)
    assert not checks["tests_unchanged"] and not checks["official_tests"]
    assert tests.read_text() == "import unittest"
    solution.write_text("import os; os._exit(0)")
    assert not exercises.grade(key, solution.parent)["official_tests"]


def test_grade_rejects_solution_symlink(workspace):
    key, solution, tests = workspace
    solution.unlink()
    solution.symlink_to(tests)
    assert not exercises.grade(key, solution.parent)["solution_file"]
