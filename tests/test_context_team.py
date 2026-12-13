"""Offline artifact contracts; no network or provider access."""

import json

import pytest

from eval.e2e import context_team as suite


def test_context_team_inventory():
    assert len(suite.LONG) == len(suite.TEAM) == 4
    assert len(suite.SOURCES) == 8
    assert set(suite.LONG + suite.TEAM) == suite.SOURCES.keys() == suite.EXPECTED.keys() == suite.QUESTIONS.keys()
    assert sum(size for size, _ in suite.PY_FILES.values()) == 803361


@pytest.mark.parametrize("task", suite.LONG + suite.TEAM)
def test_grade_checks_each_field_and_rejects_links(task, tmp_path):
    target = tmp_path / "result.json"
    expected = suite.EXPECTED[task]
    assert not all(suite.grade(task, tmp_path).values())
    target.write_text(json.dumps(expected))
    assert all(suite.grade(task, tmp_path).values())
    for key in expected:
        target.write_text(json.dumps({**expected, key: None}))
        assert not suite.grade(task, tmp_path)[f"field_{key}"]
    target.write_text(json.dumps(expected))
    other = tmp_path / "other"
    target.rename(other)
    target.symlink_to(other)
    assert not all(suite.grade(task, tmp_path).values())
    assert json.loads(other.read_text()) == expected


@pytest.mark.parametrize("task", suite.LONG + suite.TEAM)
def test_prompt_and_staging(task, tmp_path, monkeypatch):
    def local_source(source, cache):
        assert cache == suite.CACHE
        if task in suite.LONG:
            assert source["revision"] == suite.CPYTHON
            return source["filename"].encode()
        assert source["revision"] == suite.public.FIVE_REV
        return b"year,year_id,title\n1990,2004,first\n2009,2010,second\n2010,2005,excluded\n"

    monkeypatch.setattr(suite.public, "source_bytes", local_source)
    prompt = suite.prepare(task, tmp_path)
    assert all(key in prompt for key in suite.EXPECTED[task])
    assert not (tmp_path / "result.json").exists()
    files = sorted(f for f in tmp_path.rglob("*") if f.is_file())
    if task in suite.LONG:
        assert {str(f.relative_to(tmp_path)) for f in files} == suite.PY_FILES.keys()
        assert "1-based" in prompt
    else:
        assert "in parallel" in prompt and "native subagents" in prompt
        assert len(files) == 2
        assert all(f.name in prompt for f in files)
        if task in ("team-movies", "team-basketball"):
            assert [f.read_text().splitlines()[1:] for f in files] == [
                ["1990,2004,first"], ["2009,2010,second"],
            ]
