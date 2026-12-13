"""Offline contract tests. Run python -m eval.e2e.issues for the upstream pairs."""

import re
import shutil

import pytest

from eval.e2e import issues


def test_issue_inventory():
    assert len(issues.IDS) == len(set(issues.SOURCES)) == 8
    for key in issues.IDS:
        issue = issues.ISSUES[key]
        assert re.fullmatch(r"[a-z]+-\d+", key)
        assert issues.SOURCES[key] == f"https://github.com/{issue.repo}/issues/{key.split('-')[1]}"
        assert issue.before != issue.fixed
        assert all(re.fullmatch("[0-9a-f]{40}", rev) for rev in (issue.before, issue.fixed))


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    key = "sample-42"
    issue = issues.Issue("org/sample", "before", "after", "Return one.",
                         "import sample\nself.assertEqual(sample.f(), 1)")
    monkeypatch.setitem(issues.ISSUES, key, issue)
    files = {"sample/__init__.py": b"def f(): return 2", "LICENSE": b"license"}
    monkeypatch.setattr(issues, "_sources", lambda repo, revision: files)
    assert "Return one." in issues.prepare(key, tmp_path)
    assert not (tmp_path / "regression.py").exists()
    return key, tmp_path / "sample" / "__init__.py"


@pytest.mark.skipif(not shutil.which("bwrap"), reason="Grading requires Bubblewrap")
def test_regression_ignores_model_suite(workspace, tmp_path):
    key, source = workspace
    fake = tmp_path / "regression.py"
    fake.write_text("raise RuntimeError()")
    assert not issues.grade(key, tmp_path)["regression"]
    source.write_text("def f(): return 1")
    assert all(issues.grade(key, tmp_path).values())
    assert fake.read_text() == "raise RuntimeError()"
    source.write_text("import os; os._exit(0)")
    assert not issues.grade(key, tmp_path)["regression"]


@pytest.mark.parametrize("link", ["file", "directory", "hard"])
def test_reject_linked_sources(workspace, tmp_path, link):
    key, source = workspace
    other = tmp_path / "other"
    if link == "directory":
        source.parent.rename(other)
        source.parent.symlink_to(other)
    elif link == "file":
        source.rename(other)
        source.symlink_to(other)
    else:
        other.hardlink_to(source)
    assert not issues.grade(key, tmp_path)["source_files"]
