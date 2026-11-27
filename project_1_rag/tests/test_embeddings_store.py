import numpy as np

from project_1_rag.app.ingestion.chunker import Chunk
from project_1_rag.app.retrieval.embeddings import E5Embedder, get_embedder
from project_1_rag.app.retrieval.vectorstore import VectorStore


class RecordingModel:
    def __init__(self):
        self.inputs = []
        self.kwargs = []

    def encode(self, texts, **kwargs):
        self.inputs.append(list(texts))
        self.kwargs.append(kwargs)
        return np.ones((len(texts), 4)) / 2.0


def test_e5_applies_passage_and_query_prefixes():
    model = RecordingModel()
    embedder = E5Embedder("m", model=model)
    embedder.embed_passages(["first", "second"])
    embedder.embed_query("question")
    assert model.inputs[0] == ["passage: first", "passage: second"]
    assert model.inputs[1] == ["query: question"]


def test_e5_requests_normalized_embeddings():
    model = RecordingModel()
    E5Embedder("m", model=model).embed_query("x")
    assert model.kwargs[0]["normalize_embeddings"] is True


def test_e5_empty_batch_does_not_load_model():
    embedder = E5Embedder("never-loaded")
    assert embedder.embed_passages([]) == []


def test_embedder_factory_returns_shared_instance():
    assert get_embedder("same-model") is get_embedder("same-model")


def _chunk(doc, idx, text, page=None):
    return Chunk(chunk_id=f"{doc}-{idx}", doc_id=doc, filename=f"{doc}.txt", page=page, index=idx, text=text)


def test_store_add_query_filter_and_delete(tmp_path):
    store = VectorStore(tmp_path / "db")
    store.replace_document("a", [_chunk("a", 0, "alpha", 2), _chunk("a", 1, "beta")], [[1, 0, 0], [0, 1, 0]])
    store.replace_document("b", [_chunk("b", 0, "gamma")], [[0, 0, 1]])
    assert store.count() == 3
    hits = store.query([1, 0, 0], 3)
    assert hits[0].text == "alpha" and hits[0].page == 2 and hits[0].score > 0.99
    assert {h.page for h in hits if h.doc_id == "a"} == {2, None}
    only_b = store.query([1, 0, 0], 3, doc_ids=["b"])
    assert [h.doc_id for h in only_b] == ["b"]
    store.delete_document("a")
    assert store.count() == 1 and store.count_for_document("a") == 0


def test_store_replace_document_updates_without_duplicates(tmp_path):
    store = VectorStore(tmp_path / "db")
    chunk = _chunk("a", 0, "same")
    store.replace_document("a", [chunk], [[1, 0]])
    store.replace_document("a", [chunk], [[1, 0]])
    assert store.count() == 1


def test_store_persists_across_instances(tmp_path):
    first = VectorStore(tmp_path / "db")
    first.replace_document("a", [_chunk("a", 0, "persist me")], [[1, 0]])
    del first
    second = VectorStore(tmp_path / "db")
    assert second.query([1, 0], 1)[0].text == "persist me"


def test_store_empty_query_returns_nothing(tmp_path):
    assert VectorStore(tmp_path / "db").query([1, 0], 5) == []
