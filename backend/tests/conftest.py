from __future__ import annotations

from pathlib import Path

import pytest
from hypothesis import HealthCheck, settings

from recruitbot.config import REPO_ROOT, get_config

# Property tests check correctness, not speed: on a loaded machine (models + Ollama running) Hypothesis's
# timing-only checks (deadline, too_slow) can fail a correct test, so they are disabled for this suite.
settings.register_profile("recruitbot", deadline=None, suppress_health_check=[HealthCheck.too_slow])
settings.load_profile("recruitbot")
from recruitbot.llm.call_log import CallLogger
from recruitbot.llm.prompts import PromptRegistry

FIXTURES = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture(scope="session")
def cfg():
    return get_config()


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def fixtures_dir() -> Path:
    return FIXTURES


@pytest.fixture
def test_registry() -> PromptRegistry:
    return PromptRegistry(FIXTURES / "prompts")


@pytest.fixture
def call_logger(tmp_path) -> CallLogger:
    return CallLogger(tmp_path / "llm_calls.jsonl")
