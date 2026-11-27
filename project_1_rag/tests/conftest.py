from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from common.config import Settings
from common.errors import LLMError
from project_1_rag.app.core.service import RagService
from project_1_rag.app.evaluation.offline import ExtractiveLLM, HashingEmbedder
from project_1_rag.app.ingestion.registry import DocumentRegistry
from project_1_rag.app.main import create_app
from project_1_rag.app.memory.sessions import SessionStore
from project_1_rag.app.retrieval.vectorstore import VectorStore


class ScriptedLLM:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def complete(self, messages, *, json_mode=False, temperature=None):
        self.calls.append((list(messages), json_mode))
        item = self._responses.pop(0) if self._responses else self._responses_exhausted()
        if isinstance(item, Exception):
            raise item
        return item

    @staticmethod
    def _responses_exhausted():
        raise LLMError("no scripted response left")


def make_settings(**overrides) -> Settings:
    base = replace(
        Settings(),
        chunk_size=400,
        chunk_overlap=60,
        top_k=4,
        min_relevance=0.12,
        relevance_margin=0.15,
        max_upload_mb=1,
        max_files_per_request=4,
        groq_api_key="test-key-not-real",
    )
    return replace(base, **overrides)


def make_service(tmp_path, llm=None, **overrides) -> RagService:
    settings = make_settings(**overrides)
    return RagService(
        settings=settings,
        llm=llm or ExtractiveLLM(),
        embedder=HashingEmbedder(),
        store=VectorStore(tmp_path / "chroma"),
        registry=DocumentRegistry(tmp_path / "registry.json"),
        sessions=SessionStore(settings.max_history_turns, settings.max_sessions),
        uploads_dir=tmp_path / "uploads",
        embedding_model_name="hashing-embedder",
    )


@pytest.fixture
def service(tmp_path):
    return make_service(tmp_path)


@pytest.fixture
def client(service):
    with TestClient(create_app(service)) as test_client:
        yield test_client


HANDBOOK = (
    "Nile Tech Handbook\n\nEmployees receive 21 working days of annual leave per year.\n\n"
    "The probation period lasts 3 months.\n"
).encode()

PRICING = (
    "NileBot Pricing\n\nThe Starter plan costs 49 USD per month. The Business plan costs 199 USD per month.\n"
).encode()
