import time
from pathlib import Path

from common.config import Settings
from common.llm import LLM
from common.logging import get_logger
from project_1_rag.app.core.errors import SessionNotFound
from project_1_rag.app.core.schemas import (
    AskResponse,
    Citation,
    DroppedChunk,
    HealthResponse,
    RetrievalDiagnostics,
    RetrievedChunk,
    RetrieveResponse,
    SessionHistory,
    StatsResponse,
    TurnOut,
)
from project_1_rag.app.generation.answerer import Answerer
from project_1_rag.app.generation.prompts import NO_ANSWER_TEXT, NO_DOCUMENTS_TEXT, detect_language
from project_1_rag.app.ingestion.registry import DocumentRegistry
from project_1_rag.app.ingestion.service import IngestionService
from project_1_rag.app.memory.sessions import SessionStore, Turn
from project_1_rag.app.retrieval.embeddings import Embedder
from project_1_rag.app.retrieval.retriever import RetrievalResult, Retriever
from project_1_rag.app.retrieval.vectorstore import VectorStore

logger = get_logger("rag.service")

EXCERPT_CHARS = 280


def _diagnostics(result: RetrievalResult) -> RetrievalDiagnostics:
    return RetrievalDiagnostics(
        query=result.query,
        top_k=result.top_k,
        candidates=result.candidates,
        kept=len(result.hits),
        min_relevance=result.min_relevance,
        relevance_margin=result.relevance_margin,
        top_score=round(result.top_score, 4) if result.top_score is not None else None,
        latency_ms=result.latency_ms,
        dropped=[
            DroppedChunk(chunk_id=h.chunk_id, filename=h.filename, score=round(h.score, 4), reason=reason)
            for h, reason in result.dropped
        ],
    )


def _excerpt(text: str) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= EXCERPT_CHARS else flat[: EXCERPT_CHARS - 1].rstrip() + "…"


class RagService:
    def __init__(
        self,
        settings: Settings,
        llm: LLM,
        embedder: Embedder,
        store: VectorStore,
        registry: DocumentRegistry,
        sessions: SessionStore,
        uploads_dir: Path,
        embedding_model_name: str | None = None,
    ) -> None:
        self.settings = settings
        self.embedding_model_name = embedding_model_name or settings.embedding_model
        self.store = store
        self.registry = registry
        self.sessions = sessions
        self.ingestion = IngestionService(settings, registry, store, embedder, uploads_dir)
        self.retriever = Retriever(embedder, store, settings)
        self.answerer = Answerer(llm, settings)

    def _ready_ids(self, doc_ids: list[str] | None) -> list[str]:
        ready = {r.doc_id for r in self.registry.list() if r.status == "ready"}
        if doc_ids:
            return [d for d in doc_ids if d in ready]
        return list(ready)

    def retrieve(self, query: str, top_k: int | None, doc_ids: list[str] | None) -> RetrieveResponse:
        scope = self._ready_ids(doc_ids)
        if not scope:
            empty = RetrievalResult([], query, top_k or self.settings.top_k, 0, self.settings.min_relevance,
                                    self.settings.relevance_margin, None, 0)
            return RetrieveResponse(chunks=[], diagnostics=_diagnostics(empty))
        result = self.retriever.retrieve(query, top_k, scope)
        chunks = [
            RetrievedChunk(
                chunk_id=h.chunk_id,
                doc_id=h.doc_id,
                filename=h.filename,
                page=h.page,
                chunk_index=h.index,
                score=round(h.score, 4),
                text=h.text,
            )
            for h in result.hits
        ]
        return RetrieveResponse(chunks=chunks, diagnostics=_diagnostics(result))

    def ask(
        self,
        question: str,
        session_id: str | None,
        top_k: int | None = None,
        doc_ids: list[str] | None = None,
    ) -> AskResponse:
        started = time.perf_counter()
        sid = session_id or self.sessions.new_id()
        history = self.sessions.history(sid)
        language = detect_language(question)
        scope = self._ready_ids(doc_ids)

        if not scope:
            text = NO_DOCUMENTS_TEXT[language]
            return self._finish(sid, question, question, text, True, False, language, [], None, started)

        standalone = self.answerer.standalone_question(question, history)
        result = self.retriever.retrieve(standalone, top_k, scope)
        diagnostics = _diagnostics(result)

        if not result.hits:
            return self._finish(
                sid, question, standalone, NO_ANSWER_TEXT[language], True, False, language, [], diagnostics, started
            )

        generated = self.answerer.answer(question if not history else standalone, history, result.hits)
        citations = [
            Citation(
                id=cid,
                doc_id=hit.doc_id,
                filename=hit.filename,
                page=hit.page,
                chunk_id=hit.chunk_id,
                score=round(hit.score, 4),
                excerpt=_excerpt(hit.text),
            )
            for cid, hit in generated.cited_hits
        ]
        return self._finish(
            sid,
            question,
            standalone,
            generated.answer,
            generated.abstained,
            generated.conflict,
            generated.language,
            citations,
            diagnostics,
            started,
        )

    def _finish(
        self,
        session_id: str,
        question: str,
        standalone: str,
        answer: str,
        abstained: bool,
        conflict: bool,
        language: str,
        citations: list[Citation],
        diagnostics: RetrievalDiagnostics | None,
        started: float,
    ) -> AskResponse:
        self.sessions.append(session_id, Turn(question=question, answer=answer, abstained=abstained))
        latency_ms = round((time.perf_counter() - started) * 1000)
        logger.info(
            "ask_done",
            extra={"abstained": abstained, "citations": len(citations), "conflict": conflict, "latency_ms": latency_ms},
        )
        return AskResponse(
            session_id=session_id,
            answer=answer,
            abstained=abstained,
            conflict=conflict,
            language=language,
            standalone_question=standalone,
            citations=citations,
            diagnostics=diagnostics,
            latency_ms=latency_ms,
        )

    def session_history(self, session_id: str) -> SessionHistory:
        if not self.sessions.exists(session_id):
            raise SessionNotFound(session_id)
        turns = [TurnOut(question=t.question, answer=t.answer, abstained=t.abstained) for t in self.sessions.history(session_id)]
        return SessionHistory(session_id=session_id, turns=turns)

    def clear_session(self, session_id: str) -> None:
        if not self.sessions.clear(session_id):
            raise SessionNotFound(session_id)

    def stats(self) -> StatsResponse:
        records = self.registry.list()
        return StatsResponse(
            documents_total=len(records),
            documents_ready=sum(r.status == "ready" for r in records),
            documents_failed=sum(r.status == "failed" for r in records),
            documents_processing=sum(r.status == "processing" for r in records),
            chunks_indexed=self.store.count(),
            active_sessions=self.sessions.count(),
            embedding_model=self.embedding_model_name,
            llm_model=self.settings.groq_model,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
            top_k=self.settings.top_k,
            min_relevance=self.settings.min_relevance,
        )

    def health(self) -> HealthResponse:
        ready = sum(r.status == "ready" for r in self.registry.list())
        return HealthResponse(status="ok", llm_configured=bool(self.settings.groq_api_key), documents_ready=ready)


def build_service(settings: Settings) -> RagService:
    from common.llm import GroqLLM
    from project_1_rag.app.retrieval.embeddings import get_embedder

    data_dir = settings.rag_data_dir
    return RagService(
        settings=settings,
        llm=GroqLLM(settings),
        embedder=get_embedder(settings.embedding_model),
        store=VectorStore(data_dir / "chroma"),
        registry=DocumentRegistry(data_dir / "registry.json"),
        sessions=SessionStore(settings.max_history_turns, settings.max_sessions),
        uploads_dir=data_dir / "uploads",
    )
