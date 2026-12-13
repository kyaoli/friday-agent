"""Offline tests inject model transports and opt into local fixtures individually."""

import pytest


@pytest.fixture(autouse=True)
def offline_host(monkeypatch):
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    for name in ("DEEPSEEK_API_KEY", "FRIDAY_API_KEY", "FRIDAY_MCP_CONFIG", "FRIDAY_OBSERVER",
                 "FRIDAY_BASE_URL", "DEEPSEEK_BASE_URL", "FRIDAY_MODEL", "FRIDAY_COMPACT_TOKENS",
                 "FRIDAY_SPILL_CHARS", "FRIDAY_SUBAGENT_CONCURRENCY"):
        monkeypatch.delenv(name, raising=False)
