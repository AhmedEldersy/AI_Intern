from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import chromadb
from chromadb.config import Settings as ChromaSettings

from project_1_rag.app.ingestion.chunker import Chunk


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    doc_id: str
    filename: str
    page: int | None
    index: int
    text: str
    score: float


class VectorStore:
    def __init__(self, path: Path, collection_name: str = "documents") -> None:
        path.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(path),
            settings=ChromaSettings(anonymized_telemetry=False, allow_reset=True),
        )
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def replace_document(
        self,
        doc_id: str,
        chunks: Sequence[Chunk],
        embeddings: Sequence[Sequence[float]],
    ) -> int:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        self.delete_document(doc_id)
        if not chunks:
            return 0
        self._collection.add(
            ids=[c.chunk_id for c in chunks],
            embeddings=[list(e) for e in embeddings],
            documents=[c.text for c in chunks],
            metadatas=[
                {
                    "doc_id": c.doc_id,
                    "filename": c.filename,
                    "page": c.page if c.page is not None else 0,
                    "chunk_index": c.index,
                }
                for c in chunks
            ],
        )
        return len(chunks)

    def delete_document(self, doc_id: str) -> None:
        self._collection.delete(where={"doc_id": doc_id})

    def count(self) -> int:
        return self._collection.count()

    def count_for_document(self, doc_id: str) -> int:
        return len(self._collection.get(where={"doc_id": doc_id}, include=[])["ids"])

    def query(
        self,
        embedding: Sequence[float],
        n_results: int,
        doc_ids: Sequence[str] | None = None,
    ) -> list[Hit]:
        total = self.count()
        if total == 0 or n_results <= 0:
            return []
        where = None
        if doc_ids:
            where = {"doc_id": {"$in": list(doc_ids)}}
        result = self._collection.query(
            query_embeddings=[list(embedding)],
            n_results=min(n_results, total),
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        hits: list[Hit] = []
        for chunk_id, text, meta, distance in zip(
            result["ids"][0],
            result["documents"][0],
            result["metadatas"][0],
            result["distances"][0],
        ):
            page = int(meta.get("page", 0))
            hits.append(
                Hit(
                    chunk_id=chunk_id,
                    doc_id=str(meta["doc_id"]),
                    filename=str(meta["filename"]),
                    page=page if page > 0 else None,
                    index=int(meta.get("chunk_index", 0)),
                    text=text,
                    score=max(-1.0, min(1.0, 1.0 - float(distance))),
                )
            )
        return hits
