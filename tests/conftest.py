"""Offline tests inject model transports and opt into local fixtures individually."""

import pytest


@pytest.fixture(autouse=True)
def offline_host(monkeypatch, tmp_path_factory):
    monkeypatch.setenv("FRIDAY_WORKSPACE", str(tmp_path_factory.mktemp("workspace")))
    monkeypatch.delenv("FRIDAY_SANDBOX", raising=False)
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    monkeypatch.setenv("FRIDAY_AUTO_TITLE", "0")
    for name in ("DEEPSEEK_API_KEY", "FRIDAY_API_KEY", "FRIDAY_MCP_CONFIG", "FRIDAY_OBSERVER",
                 "FRIDAY_BASE_URL", "DEEPSEEK_BASE_URL", "FRIDAY_MODEL", "FRIDAY_COMPACT_TOKENS",
                 "FRIDAY_SPILL_CHARS", "FRIDAY_SUBAGENT_CONCURRENCY"):
        monkeypatch.delenv(name, raising=False)
