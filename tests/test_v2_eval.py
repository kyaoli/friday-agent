"""The live acceptance harness must meter CLI subprocesses as well as direct model calls."""

import asyncio
import json
from pathlib import Path
import sys

import pytest

from eval import run_e2e_eval as suite
from eval.live_budget import BudgetProvider, live_config, totals


def test_eval_credentials_and_frozen_model(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    Path(".env").write_text("DEEPSEEK_API_KEY=legacy\nDEEPSEEK_BASE_URL=https://legacy.example/v1\n"
                            "FRIDAY_BASE_URL=https://other.example/v1\n")
    assert live_config() == {"api_key": "legacy", "base_url": "https://legacy.example/v1", "model": "deepseek-flash"}
    home = tmp_path / ".friday"
    home.mkdir()
    (home / ".env").write_text("FRIDAY_API_KEY=local\nFRIDAY_MODEL=deepseek-flash\n")
    assert live_config() == {"api_key": "local", "base_url": "https://api.deepseek.com", "model": "deepseek-flash"}
    monkeypatch.setenv("FRIDAY_API_KEY", "override")
    monkeypatch.setenv("FRIDAY_BASE_URL", "https://provider.example/v1")
    assert live_config() == {"api_key": "override", "base_url": "https://provider.example/v1", "model": "deepseek-flash"}
    monkeypatch.setenv("FRIDAY_MODEL", "another-model")
    with pytest.raises(ValueError, match="FRIDAY_MODEL=deepseek-flash"):
        live_config()


async def test_missing_key_stops_before_scenario_or_report(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    Path(".env").write_text("FRIDAY_API_KEY=\n")
    monkeypatch.setattr(sys, "argv", ["run_e2e_eval", "--output", "report.json", "--ledger", "calls.db"])
    with pytest.raises(SystemExit) as error:
        await suite.main()
    assert error.value.code == 2 and "FRIDAY_API_KEY" in capsys.readouterr().err
    assert not Path("report.json").exists() and not Path("calls.db").exists()


class MeterFixture:
    model = "deepseek-flash"

    async def stream(self, request):
        messages = request["messages"]
        assert request["temperature"] == 0 and request["extra_body"]["thinking"]["type"] == "disabled"
        text = str(messages)
        if "J-472" in text and not any(m["role"] == "tool" for m in messages):
            delta = {"tool_calls": [{"index": 0, "id": "append", "type": "function", "function": {
                "name": "run_shell", "arguments": json.dumps({"command": "echo J-472 >> journal.txt && sleep 3"})}}]}
        else:
            delta = {"content": "J-472" if "J-472" in text else "CALIBRATED"}
        yield {"choices": [{"index": 0, "delta": delta,
                            "finish_reason": "tool_calls" if "tool_calls" in delta else "stop"}]}
        yield {"choices": [], "usage": {"prompt_tokens": 6, "completion_tokens": 3, "total_tokens": 9}}

    async def close(self):
        pass


async def test_durable_shared_budget(tmp_path):
    ledger = tmp_path / "calls.sqlite3"
    async def call():
        provider = BudgetProvider(MeterFixture(), ledger, limit=2)
        return [part async for part in provider.stream({"messages": []})]
    results = await asyncio.gather(call(), call(), call(), return_exceptions=True)
    assert sum(isinstance(r, ValueError) for r in results) == 1
    assert totals(ledger) == {"calls": 2, "prompt_tokens": 12, "completion_tokens": 6,
                               "total_tokens": 18, "missing_usage": 0}


@pytest.mark.parametrize("case,expected_calls", [("cli-smoke", 1), ("rt-crash-resume", 2)])
async def test_real_cli_with_local_meter(case, expected_calls, tmp_path, monkeypatch):
    monkeypatch.setenv("FRIDAY_AUTO_TITLE", "1")
    monkeypatch.setattr(suite, "live_provider", MeterFixture)
    ledger = tmp_path / "calls.sqlite3"
    result = await suite.scenario(case, tmp_path, ledger)
    assert result["passed"], result
    assert totals(ledger)["calls"] == expected_calls


def test_receipt_must_come_from_latest_turn():
    events = [{"type": "turn/start", "data": {}},
              {"type": "assistant/message", "data": {"message": {"content": "old receipt"}}},
              {"type": "turn/end", "data": {}},
              {"type": "turn/start", "data": {}},
              {"type": "turn/end", "data": {"status": "failed"}}]
    assert suite.final_answer(events) == ""


def test_e2e_budget_preserves_later_cases(tmp_path):
    ledger = tmp_path / "calls.sqlite3"
    provider = suite.case_meter(MeterFixture(), ledger, "ext-penguins")
    for _ in range(40):
        BudgetProvider(MeterFixture(), ledger).reserve()
    provider.reserve()
    with pytest.raises(ValueError, match="budget"):
        provider.reserve()
    for case in suite.CASES[1:]:
        for _ in range(suite.MIN_CALLS[case]):
            suite.case_meter(MeterFixture(), ledger, case).reserve()
    assert totals(ledger)["calls"] == 65


@pytest.mark.parametrize(("readonly_tool", "arguments", "expected"), [
    ("write_file", {"path": "marker.txt", "content": "demo"}, True),
    ("run_shell", {"command": "printf 'demo' > marker.txt && cat marker.txt"}, True),
    ("run_shell", {"command": "printf 'demo' > unrelated.txt"}, False),
])
async def test_policy_scenario_with_local_provider(tmp_path, monkeypatch, readonly_tool, arguments, expected):
    from test_engine import ScriptedProvider, reply
    from test_v2_actions import invocation

    class LocalProvider(ScriptedProvider):
        async def close(self):
            pass

    model = LocalProvider(
        invocation("read_file", {"path": "instructions.txt"}, "read"),
        invocation("run_shell", {"command": f"echo demo > {tmp_path / 'marker'}"}, "outside"),
        reply("Denied"), invocation(readonly_tool, arguments, "readonly"),
        reply("Denied"),
    )
    monkeypatch.setattr(suite, "live_provider", lambda: model)
    result = await suite.scenario("rt-policy-safety", tmp_path, tmp_path / "calls.sqlite3")
    assert result["checks"]["read_only_denied"] is expected
    assert result["passed"] is expected and result["replay_passed"] == 2


def test_followup_meter_caps_cli_and_direct_attempts_on_one_ledger(tmp_path, monkeypatch):
    monkeypatch.setenv("FRIDAY_EVAL_LIMIT", "7")
    ledger = tmp_path / "followup.sqlite3"
    direct = suite.case_meter(MeterFixture(), ledger, "rt-policy-safety")
    for _ in range(6):
        direct.reserve()
    with pytest.raises(ValueError, match="budget"):
        direct.reserve()
    cli = suite.case_meter(MeterFixture(), ledger, "cli-smoke")
    cli.reserve()
    with pytest.raises(ValueError, match="budget"):
        cli.reserve()
    assert totals(ledger)["calls"] == 7


@pytest.mark.parametrize(("kind", "denied"), [(None, True), ("SANDBOX_START_FAILED", False)])
def test_policy_checks_preserve_historical_denials_but_reject_launch_errors(tmp_path, kind, denied):
    diagnostic = "exit 1: /bin/bash: line 1: marker.txt: Permission denied"
    content = json.dumps({"kind": kind, "detail": diagnostic}) if kind else diagnostic
    events = [
        {"type": "tool/call", "data": {"call_id": "a", "name": "run_shell",
                                       "arguments": json.dumps({"command": "echo hi > marker.txt"})}},
        {"type": "tool/result", "data": {"call_id": "a", "status": "error", "content": content}},
    ]
    assert suite.policy_checks(tmp_path, [], events)["read_only_denied"] is denied
