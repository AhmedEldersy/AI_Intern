from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from common.config import Settings
from common.errors import LLMError
from project_2_agent.app.core.agent import StudyAgent
from project_2_agent.app.evaluation.offline_llm import OfflineStudyLLM
from project_2_agent.app.main import create_app


class ScriptedLLM:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def complete(self, messages, *, json_mode=False, temperature=None):
        self.calls.append(list(messages))
        if not self._responses:
            raise LLMError("no scripted response left")
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def make_settings(**overrides) -> Settings:
    return replace(Settings(), groq_api_key="test-key-not-real", **overrides)


def make_agent(llm=None, **overrides) -> StudyAgent:
    return StudyAgent(llm or OfflineStudyLLM(), make_settings(**overrides))


@pytest.fixture
def agent():
    return make_agent()


@pytest.fixture
def client(agent):
    with TestClient(create_app(agent)) as test_client:
        yield test_client
