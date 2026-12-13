"""Verify the frozen benchmark adapters with synthetic questions and scripted providers."""

from hashlib import sha256
import json

import pytest

from eval import holdout_qa, longmemeval_judge, score
from friday_agent.context import static_prefix
from friday_agent.provider import StreamFailure
from friday_agent.runtime import Runtime
from test_engine import ScriptedProvider, chunk, reply, tool
from test_v2_memory import user, write_history


QUESTION = "What color?"
CUTOFF = "2025-03-05T23:59:59.999999+00:00"
FIXTURE_PREFIX = {
    "agents-md": "Synthetic standing rule. 中文\n",
    "observational-memory": "Synthetic observation.",
    "observation_sources": [],
}


class FixtureProvider(ScriptedProvider):
    model = "deepseek-flash"


def test_static_prefix_uses_the_frozen_observational_header():
    # main at 446fca4 selects OBS_SYSTEM_STATIC for an observational profile.
    empty_profile = {"agents-md": "", "observational-memory": "", "observation_sources": []}
    digest = sha256(static_prefix(empty_profile).encode()).hexdigest()
    assert digest == "344a7bdda590ce65e0b28fac9f86894e1682bac958197316be4b36d3d3d80b2c"


@pytest.mark.parametrize(
    ("dataset", "date", "prefix_sha", "request_sha"),
    [
        ("locomo", None,
         "f37f059ccfe5a1e83a8cb84e8c022a11f43c6a0a32a79b661b504d520d048422",
         "c600596a6e6ab13bfe5bf52cd166e442ef65c5cb892baf19e2dee4ea524dcdc1"),
        ("longmemeval", "2025/03/05 (Wrong weekday) 09:12",
         "114a496d7b9978319e0fe548a95d579c52c5efdf6a0fc5de1e960bd2fa974a78",
         "03055481d3f8dda22054d32ee6524064986f8a659209a761b52dddfa84f4b7f0"),
    ],
)
async def test_frozen_prefix_and_initial_request(dataset, date, prefix_sha, request_sha, tmp_path, monkeypatch):
    # Golden digests from running main at 446fca4 with this same synthetic prefix and question.
    provider = FixtureProvider(reply("Cobalt"))
    rt = Runtime(tmp_path, provider=provider)
    sid = rt.store.create_session(history_cutoff=CUTOFF)["id"]
    monkeypatch.setattr(rt.memory, "initial_prefix", lambda _: FIXTURE_PREFIX)

    answer, metadata = await holdout_qa.answer(rt, sid, dataset, QUESTION, CUTOFF, question_date=date)
    request, = provider.requests
    assert sha256(holdout_qa.QA_EVIDENCE.encode()).hexdigest() == holdout_qa.QA_PROMPT_SHA256
    assert sha256(request["messages"][0]["content"].encode()).hexdigest() == prefix_sha
    assert sha256(json.dumps(request, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest() == request_sha
    assert answer == "Cobalt"
    assert metadata["status"] == "completed" and metadata["error"] is None
    assert metadata["qa_steps"] == metadata["replay"]["recorded_requests_checked"] == 1
    assert metadata["replay"]["verified"] and metadata["replay"]["tool_results_replayed"] == 0
    serialized = json.dumps(metadata, ensure_ascii=False)
    assert not any(text in serialized for text in (QUESTION, answer, sid, FIXTURE_PREFIX["observational-memory"]))


async def test_four_retrieval_calls_replay_and_locomo_scoring(tmp_path, monkeypatch):
    queries = ("cobalt pigment", "color choice", "blue sample", "dark dye")
    searches = [
        [chunk({"tool_calls": [tool(0, call_id=f"search-{i}", name="session_search",
                                    arguments=json.dumps({"query": query}))]}, finish="tool_calls")]
        for i, query in enumerate(queries)
    ]
    provider = FixtureProvider(*searches, reply("cobalt"))
    rt = Runtime(tmp_path, provider=provider)
    write_history(rt, 4, user("The cobalt pigment is in the cupboard."))
    write_history(rt, 6, user("The cobalt pigment has been moved to the garage."))
    rt.memory.index_history()
    sid = rt.store.create_session(history_cutoff=CUTOFF)["id"]
    answer, metadata = await holdout_qa.answer(rt, sid, "locomo", QUESTION, CUTOFF)

    assert metadata["replay"]["verified"]
    assert metadata["qa_steps"] == metadata["replay"]["recorded_requests_checked"] == 5
    assert metadata["tools"] == {"read_session": 0, "session_search": 4}
    assert metadata["replay"]["tool_results_replayed"] == 4
    assert all("tools" in request for request in provider.requests[:4])
    assert "tools" not in provider.requests[4]
    assert all(request["messages"][0] == provider.requests[0]["messages"][0] for request in provider.requests)
    tool_results = [msg["content"] for msg in provider.requests[4]["messages"] if msg["role"] == "tool"]
    assert any("cupboard" in result for result in tool_results)
    assert not any("garage" in result for result in tool_results)
    assert not any(query in json.dumps(metadata) for query in queries)

    monkeypatch.setattr(score, "read_manifest", lambda _: {
        "sample_id": "fixture", "questions": [{"index": 0, "category": 1}],
    })
    row = {
        **metadata, "id": 0, "category": 1, "prediction": score.fingerprints(answer),
        "gold": score.fingerprints("cobalt"), "refusal": answer.strip() == "UNKNOWN",
        "usage": {}, "recall_ms": None, "gate_ms": None, "source": None, "allow": None,
    }
    arm = {"questions": [row], "active": 0, "value_gates": [], "profile_chars": 0, "build_usage": []}
    result = score.memory({"friday_v2": arm}, split="holdout")["friday_v2"]
    assert result["score"] == result["em"] == 1


async def test_failed_qa_returns_an_empty_answer_and_error_kind(tmp_path):
    provider = FixtureProvider([chunk({"content": "Private partial response"}),
                                StreamFailure("budget_exhausted", "Private provider error")])
    rt = Runtime(tmp_path, provider=provider)
    sid = rt.store.create_session(history_cutoff=CUTOFF)["id"]
    answer, metadata = await holdout_qa.answer(rt, sid, "locomo", QUESTION, CUTOFF)

    assert answer == "" and metadata["status"] == "failed"
    assert metadata["error"] == "budget_exhausted" and metadata["qa_errors"] == {"budget_exhausted": 1}
    assert metadata["replay"]["verified"] and len(provider.requests) == 1
    assert "Private" not in json.dumps(metadata)


@pytest.mark.parametrize(
    ("kind", "abstention", "prompt_sha"),
    [
        ("single-session-user", False, "478accddd0d25a0e8a4c66077532905219da571748ad0f8774d4dc2f57f9a80f"),
        ("single-session-assistant", False, "478accddd0d25a0e8a4c66077532905219da571748ad0f8774d4dc2f57f9a80f"),
        ("multi-session", False, "478accddd0d25a0e8a4c66077532905219da571748ad0f8774d4dc2f57f9a80f"),
        ("temporal-reasoning", False, "45bf5051d55631f83e51e694641562915a9f7f4556df33481395c8b64dc024e0"),
        ("knowledge-update", False, "d2985d622d189c1ce84c8f15f427be7e48b312b4392ed39b3a2e339a7cfa9cb8"),
        ("single-session-preference", False, "09e8ab814d61cc036c2e52f284940bdb2bddc5f5dc4fef2d2ab1f589a7f34826"),
        ("single-session-user", True, "5e894f202c191e1343443bc83ab6fdd6b8221785ceb36af505a873c0b9bbb613"),
    ],
)
async def test_official_judge_templates_and_label_rule(kind, abstention, prompt_sha):
    question = {
        "question_id": "fixture_abs" if abstention else "fixture",
        "question_type": kind,
        "question": QUESTION,
        "answer": "Cobalt",
    }
    provider = FixtureProvider(reply(" Yes, private rationale. "))
    row = await longmemeval_judge.judge(provider, question, "")
    assert row == {"label": "yes", "output_shape": "other", "error": None, "prompt_sha256": prompt_sha}
    request, = provider.requests
    assert {key: value for key, value in request.items() if key != "messages"} == {
        "model": "deepseek-flash", "max_tokens": 10, "stream": True, "stream_options": {"include_usage": True},
    }
    assert request["messages"][0]["role"] == "user"


@pytest.mark.parametrize("finish", ["no", "timeout", "budget_exhausted"])
async def test_official_judge_retries(finish, monkeypatch):
    delays = []

    async def delay(seconds):
        delays.append(seconds)

    monkeypatch.setattr(longmemeval_judge.asyncio, "sleep", delay)
    transient = [TimeoutError("Private provider detail")]
    length = [chunk({"content": "Private partial label"}, finish="length")]
    terminal = [StreamFailure("budget_exhausted", "Private budget detail")]
    pushes = [length, transient, reply(" nO ")] if finish == "no" else (
        [transient] * 3 if finish == "timeout" else [terminal]
    )
    provider = FixtureProvider(*pushes)
    question = {"question_id": "fixture", "question_type": "multi-session", "question": QUESTION, "answer": "Cobalt"}
    row = await longmemeval_judge.judge(provider, question, "unknown")

    if finish == "no":
        assert [req["max_tokens"] for req in provider.requests] == [10, 32, 32]
        assert {key: row[key] for key in ("label", "output_shape", "error")} == {
            "label": "no", "output_shape": "no", "error": None,
        }
    else:
        assert row == {"label": None, "output_shape": None, "error": finish}
        assert [req["max_tokens"] for req in provider.requests] == ([10] * 3 if finish == "timeout" else [10])
    assert delays == ([0.25, 0.5] if finish != "budget_exhausted" else [])
