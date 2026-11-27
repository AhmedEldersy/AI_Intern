import pytest
from fastapi.testclient import TestClient

from common.config import get_settings
from project_1_rag.app.core.service import build_service
from project_1_rag.app.main import create_app

pytestmark = pytest.mark.e2e


def test_real_embedder_and_groq_answer_with_citation(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_DATA_DIR", str(tmp_path))
    from dataclasses import replace

    settings = replace(get_settings(), rag_data_dir=tmp_path)
    with TestClient(create_app(build_service(settings))) as client:
        files = [("files", ("pricing.txt", b"The Business plan costs 199 USD per month.", "text/plain"))]
        assert client.post("/documents", files=files).status_code == 201
        body = client.post("/ask", json={"question": "كم سعر خطة Business؟"}).json()
        assert not body["abstained"] and "199" in body["answer"] and body["citations"]
        unrelated = client.post("/ask", json={"question": "Who won the 2010 World Cup?"}).json()
        assert unrelated["abstained"]
