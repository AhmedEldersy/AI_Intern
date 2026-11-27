import time
from dataclasses import dataclass, field
from typing import Sequence

from common.config import Settings
from common.logging import get_logger
from project_1_rag.app.retrieval.embeddings import Embedder
from project_1_rag.app.retrieval.vectorstore import Hit, VectorStore

logger = get_logger("rag.retriever")


@dataclass
class RetrievalResult:
    hits: list[Hit]
    query: str
    top_k: int
    candidates: int
    min_relevance: float
    relevance_margin: float
    top_score: float | None
    latency_ms: int
    dropped: list[tuple[Hit, str]] = field(default_factory=list)


class Retriever:
    def __init__(self, embedder: Embedder, store: VectorStore, settings: Settings) -> None:
        self._embedder = embedder
        self._store = store
        self._settings = settings

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        doc_ids: Sequence[str] | None = None,
    ) -> RetrievalResult:
        started = time.perf_counter()
        k = top_k or self._settings.top_k
        embedding = self._embedder.embed_query(query)
        candidates = self._store.query(embedding, n_results=min(k * 3, 60), doc_ids=doc_ids)
        top_score = candidates[0].score if candidates else None
        kept: list[Hit] = []
        dropped: list[tuple[Hit, str]] = []
        document_best: dict[str, float] = {}
        margin = self._settings.relevance_margin
        for hit in candidates:
            document_best.setdefault(hit.doc_id, hit.score)
            if hit.score < self._settings.min_relevance:
                dropped.append((hit, "below_min_relevance"))
            elif hit.score < document_best[hit.doc_id] - margin:
                dropped.append((hit, "below_relative_margin"))
            elif top_score is not None and hit.score < top_score - 3 * margin:
                dropped.append((hit, "below_relative_margin"))
            elif len(kept) >= k:
                dropped.append((hit, "beyond_top_k"))
            else:
                kept.append(hit)
        latency_ms = round((time.perf_counter() - started) * 1000)
        logger.info(
            "retrieval_done",
            extra={
                "candidates": len(candidates),
                "kept": len(kept),
                "top_score": round(top_score, 4) if top_score is not None else None,
                "latency_ms": latency_ms,
            },
        )
        return RetrievalResult(
            hits=kept,
            query=query,
            top_k=k,
            candidates=len(candidates),
            min_relevance=self._settings.min_relevance,
            relevance_margin=self._settings.relevance_margin,
            top_score=top_score,
            latency_ms=latency_ms,
            dropped=dropped,
        )
