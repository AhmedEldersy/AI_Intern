import json

from fastapi.testclient import TestClient

from common.errors import LLMConfigurationError, LLMError
from project_1_rag.app.main import create_app
from project_1_rag.tests.conftest import HANDBOOK, PRICING, ScriptedLLM, make_service
from project_1_rag.tests.helpers import make_pdf


def upload(client, *files):
    payload = [("files", (name, data, "application/octet-stream")) for name, data in files]
    return client.post("/documents", files=payload)


def test_health_and_stats_on_empty_system(client):
    health = client.get("/health").json()
    assert health["status"] == "ok" and health["documents_ready"] == 0
    stats = client.get("/stats").json()
    assert stats["documents_total"] == 0 and stats["chunks_indexed"] == 0
    assert stats["embedding_model"] == "hashing-embedder"


def test_upload_multiple_files_and_list(client):
    response = upload(client, ("handbook.txt", HANDBOOK), ("pricing.pdf", make_pdf(["The Starter plan costs 49 USD per month."])))
    assert response.status_code == 201
    body = response.json()
    assert body["ingested"] == 2 and body["failed"] == 0
    documents = client.get("/documents").json()
    assert {d["filename"] for d in documents} == {"handbook.txt", "pricing.pdf"}
    assert all(d["status"] == "ready" and d["chunks"] > 0 for d in documents)
    pdf = next(d for d in documents if d["file_type"] == "pdf")
    assert pdf["pages"] == 1
    assert client.get("/stats").json()["documents_ready"] == 2


def test_adding_documents_keeps_previous_ones(client):
    upload(client, ("a.txt", HANDBOOK))
    before = client.get("/stats").json()["chunks_indexed"]
    upload(client, ("b.txt", PRICING))
    after = client.get("/stats").json()
    assert after["documents_total"] == 2 and after["chunks_indexed"] > before


def test_duplicate_content_is_not_ingested_twice(client):
    first = upload(client, ("a.txt", HANDBOOK))
    second = upload(client, ("renamed.txt", HANDBOOK))
    assert first.status_code == 201
    assert second.status_code == 200
    assert second.json()["results"][0]["status"] == "duplicate"
    assert len(client.get("/documents").json()) == 1


def test_invalid_files_are_rejected_without_blocking_valid_ones(client):
    response = upload(
        client,
        ("good.txt", HANDBOOK),
        ("empty.txt", b""),
        ("virus.exe", b"MZ\x90"),
        ("fake.pdf", b"not a pdf"),
    )
    assert response.status_code == 201
    statuses = {r["filename"]: r["status"] for r in response.json()["results"]}
    assert statuses == {"good.txt": "ingested", "empty.txt": "rejected", "virus.exe": "rejected", "fake.pdf": "rejected"}
    assert len(client.get("/documents").json()) == 1


def test_all_invalid_upload_returns_422(client):
    assert upload(client, ("empty.txt", b"")).status_code == 422


def test_oversized_file_is_rejected(client):
    response = upload(client, ("big.txt", b"word " * 400_000))
    assert response.status_code == 422
    assert "file_too_large" in response.json()["results"][0]["detail"]


def test_too_many_files_returns_422(client):
    files = [(f"f{i}.txt", HANDBOOK + str(i).encode()) for i in range(5)]
    assert upload(client, *files).status_code == 422


def test_corrupted_pdf_is_recorded_as_failed_and_can_be_listed(client):
    response = upload(client, ("broken.pdf", b"%PDF-1.4\ngarbage that is not a pdf"))
    assert response.status_code == 422
    assert response.json()["results"][0]["status"] == "failed"
    record = client.get("/documents").json()[0]
    assert record["status"] == "failed" and record["error"]
    assert client.get("/stats").json()["documents_failed"] == 1


def test_path_traversal_filename_is_neutralised(client, service, tmp_path):
    upload(client, ("../../escape.txt", HANDBOOK))
    record = client.get("/documents").json()[0]
    assert record["filename"] == "escape.txt"
    stored = list((tmp_path / "uploads").iterdir())
    assert len(stored) == 1 and stored[0].name == f"{record['doc_id']}.txt"
    assert not (tmp_path.parent / "escape.txt").exists()


def test_ask_returns_grounded_answer_with_citations(client):
    upload(client, ("handbook.txt", HANDBOOK), ("pricing.txt", PRICING))
    response = client.post("/ask", json={"question": "How many days of annual leave do employees get?"})
    assert response.status_code == 200
    body = response.json()
    assert not body["abstained"] and "21" in body["answer"]
    assert body["citations"] and body["citations"][0]["filename"] == "handbook.txt"
    assert body["citations"][0]["excerpt"] and body["citations"][0]["chunk_id"]
    assert body["diagnostics"]["kept"] >= 1 and len(body["session_id"]) == 32


def test_pdf_citation_carries_page_number(client):
    upload(client, ("guide.pdf", make_pdf(["Intro page", "The Business plan costs 199 USD per month."])))
    body = client.post("/ask", json={"question": "How much does the Business plan cost?"}).json()
    assert body["citations"][0]["page"] == 2


def test_unanswerable_question_abstains_without_citations(client):
    upload(client, ("handbook.txt", HANDBOOK))
    body = client.post("/ask", json={"question": "What is the CEO's yearly bonus percentage?"}).json()
    assert body["abstained"] is True and body["citations"] == []


def test_ask_without_documents_explains_and_abstains(client):
    body = client.post("/ask", json={"question": "anything?"}).json()
    assert body["abstained"] and "upload" in body["answer"].lower()


def test_arabic_question_gets_arabic_response_language(client):
    ar = "ساعات عمل الدعم الفني من الساعة 9 صباحا حتى الساعة 5 مساء.\n\nيمكن التواصل عبر البريد الإلكتروني support@niletech.example".encode()
    upload(client, ("support.txt", ar))
    body = client.post("/ask", json={"question": "ما هي ساعات عمل الدعم الفني؟"}).json()
    assert body["language"] == "ar" and not body["abstained"] and "9" in body["answer"]


def test_follow_up_question_uses_session_history(client):
    upload(client, ("pricing.txt", PRICING))
    first = client.post("/ask", json={"question": "What is the price of the Business plan?"}).json()
    follow = client.post("/ask", json={"question": "And the Starter plan?", "session_id": first["session_id"]}).json()
    assert "Business" in follow["standalone_question"] and "Starter" in follow["standalone_question"]
    assert "49" in follow["answer"]


def test_sessions_cannot_read_each_other(client):
    upload(client, ("pricing.txt", PRICING))
    alice = client.post("/ask", json={"question": "What is the price of the Business plan?"}).json()
    bob = client.post("/ask", json={"question": "And the Starter plan?"}).json()
    assert alice["session_id"] != bob["session_id"]
    assert "Business" not in bob["standalone_question"]
    history = client.get(f"/sessions/{alice['session_id']}").json()
    assert len(history["turns"]) == 1
    assert client.get(f"/sessions/{bob['session_id']}").json()["turns"][0]["question"] == "And the Starter plan?"


def test_clear_session(client):
    upload(client, ("pricing.txt", PRICING))
    sid = client.post("/ask", json={"question": "What is the price of the Business plan?"}).json()["session_id"]
    assert client.delete(f"/sessions/{sid}").status_code == 204
    assert client.get(f"/sessions/{sid}").status_code == 404
    assert client.delete(f"/sessions/{sid}").status_code == 404


def test_invalid_session_id_is_rejected(client):
    assert client.post("/ask", json={"question": "hi", "session_id": "../etc"}).status_code == 422
    assert client.get("/sessions/short").status_code == 422


def test_blank_question_is_rejected(client):
    assert client.post("/ask", json={"question": "   "}).status_code == 422
    assert client.post("/ask", json={"question": ""}).status_code == 422
    assert client.post("/ask", json={"question": "x" * 4001}).status_code == 422


def test_retrieve_endpoint_exposes_diagnostics(client):
    upload(client, ("handbook.txt", HANDBOOK), ("pricing.txt", PRICING))
    body = client.post("/retrieve", json={"query": "annual leave days", "top_k": 2}).json()
    assert body["chunks"][0]["filename"] == "handbook.txt"
    diagnostics = body["diagnostics"]
    assert diagnostics["top_k"] == 2 and diagnostics["candidates"] >= diagnostics["kept"] >= 1
    assert diagnostics["top_score"] >= diagnostics["min_relevance"]


def test_retrieve_can_be_scoped_to_documents(client):
    upload(client, ("handbook.txt", HANDBOOK), ("pricing.txt", PRICING))
    docs = {d["filename"]: d["doc_id"] for d in client.get("/documents").json()}
    body = client.post("/retrieve", json={"query": "plan costs", "doc_ids": [docs["handbook.txt"]]}).json()
    assert all(c["filename"] == "handbook.txt" for c in body["chunks"])


def test_delete_document_removes_chunks_and_file(client, tmp_path):
    upload(client, ("handbook.txt", HANDBOOK))
    doc_id = client.get("/documents").json()[0]["doc_id"]
    assert client.delete(f"/documents/{doc_id}").status_code == 204
    assert client.get("/documents").json() == []
    assert client.get("/stats").json()["chunks_indexed"] == 0
    assert list((tmp_path / "uploads").iterdir()) == []
    assert client.delete(f"/documents/{doc_id}").status_code == 404
    assert client.get(f"/documents/{doc_id}").status_code == 404


def test_reprocess_rebuilds_chunks_without_duplicates(client):
    upload(client, ("handbook.txt", HANDBOOK))
    doc = client.get("/documents").json()[0]
    response = client.post(f"/documents/{doc['doc_id']}/reprocess")
    assert response.status_code == 200 and response.json()["chunks"] == doc["chunks"]
    assert client.get("/stats").json()["chunks_indexed"] == doc["chunks"]
    assert client.post("/documents/missing/reprocess").status_code == 404


def test_failed_document_can_be_reuploaded(client):
    broken = b"%PDF-1.4\ngarbage that is not a pdf"
    upload(client, ("x.pdf", broken))
    again = upload(client, ("x.pdf", broken))
    assert again.json()["results"][0]["status"] == "failed"
    assert len(client.get("/documents").json()) == 1


def test_registry_survives_restart(tmp_path):
    first = make_service(tmp_path)
    with TestClient(create_app(first)) as c:
        upload(c, ("handbook.txt", HANDBOOK))
    second = make_service(tmp_path)
    with TestClient(create_app(second)) as c:
        assert len(c.get("/documents").json()) == 1
        body = c.post("/ask", json={"question": "How many days of annual leave do employees get?"}).json()
        assert not body["abstained"]


def test_llm_outage_maps_to_502_and_missing_key_to_503(tmp_path):
    outage = make_service(tmp_path / "a", llm=ScriptedLLM([LLMError("down")]))
    with TestClient(create_app(outage)) as c:
        upload(c, ("handbook.txt", HANDBOOK))
        assert c.post("/ask", json={"question": "How many days of annual leave do employees get?"}).status_code == 502
    unconfigured = make_service(tmp_path / "b", llm=ScriptedLLM([LLMConfigurationError("no key")]))
    with TestClient(create_app(unconfigured)) as c:
        upload(c, ("handbook.txt", HANDBOOK))
        assert c.post("/ask", json={"question": "How many days of annual leave do employees get?"}).status_code == 503


def test_malformed_model_output_never_leaks_as_answer(tmp_path):
    llm = ScriptedLLM(["garbage", "more garbage"])
    with TestClient(create_app(make_service(tmp_path, llm=llm))) as c:
        upload(c, ("handbook.txt", HANDBOOK))
        response = c.post("/ask", json={"question": "How many days of annual leave do employees get?"})
        assert response.status_code == 502


def test_model_citing_nonexistent_block_is_downgraded_to_abstention(tmp_path):
    llm = ScriptedLLM([json.dumps({"answer": "Leave is 40 days [7].", "citations": [7]})])
    with TestClient(create_app(make_service(tmp_path, llm=llm))) as c:
        upload(c, ("handbook.txt", HANDBOOK))
        body = c.post("/ask", json={"question": "How many days of annual leave do employees get?"}).json()
        assert body["abstained"] and body["citations"] == []


def test_missing_embedding_backend_is_reported_clearly(tmp_path):
    class BrokenEmbedder:
        def embed_passages(self, texts):
            raise ImportError("sentence_transformers")

        def embed_query(self, text):
            raise ImportError("sentence_transformers")

    service = make_service(tmp_path)
    service.ingestion._embedder = BrokenEmbedder()
    with TestClient(create_app(service)) as c:
        result = upload(c, ("handbook.txt", HANDBOOK)).json()["results"][0]
        assert result["status"] == "failed" and "sentence-transformers" in result["detail"]
