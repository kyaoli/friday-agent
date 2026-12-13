"""A judge interruption after a completed QA turn must never redispatch that question."""

import json

import pytest

from eval import run_holdout_eval as runner
from eval.holdout_meter import HoldoutBudget
from test_engine import reply, usage
from test_holdout_meter import ScriptedDeepSeek


async def test_resume_from_private_qa_checkpoint(tmp_path, monkeypatch):
    qa = ScriptedDeepSeek([*reply("cobalt"), usage()])
    grade = ScriptedDeepSeek([*reply("yes"), usage()])
    providers = iter((qa, grade, grade))
    monkeypatch.setattr(runner, "live_provider", lambda: next(providers))
    question = {"question_id": "fixture", "question": "Which color?", "answer": "cobalt",
                "question_type": "single-session-user", "question_date": "2025-01-01",
                "haystack_sessions": [[{"role": "user", "content": "I chose cobalt."}]]}
    case = {"category": "single-session-user", "sessions": [{"index": 0, "date": "2025-01-01", "evidence": True}]}
    root = tmp_path / "fixture"
    budget = HoldoutBudget(tmp_path / "spend.sqlite3")
    args = ("longmemeval", "fixture", case, question, root, {"latest_observed_at": "2025-01-01", "calls": []}, budget)
    judge = runner.judge

    async def interrupted(*args):
        raise OSError("Synthetic checkpoint interruption")

    monkeypatch.setattr(runner, "judge", interrupted)
    with pytest.raises(OSError):
        await runner.run_question(*args)
    monkeypatch.setattr(runner, "judge", judge)
    await runner.run_question(*args)
    await runner.run_question(*args)
    result = json.loads((root / "questions/fixture/result.json").read_text())
    assert result["status"] == "completed" and result["judge"]["label"] == "yes"
    assert result["replay"]["verified"]
    assert len(qa.requests) == len(grade.requests) == 1
    assert "cobalt" not in json.dumps(result)
