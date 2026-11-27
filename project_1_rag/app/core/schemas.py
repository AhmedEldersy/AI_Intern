from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator

SESSION_ID_PATTERN = r"^[A-Za-z0-9_-]{8,64}$"

DocumentStatus = Literal["processing", "ready", "failed"]
Language = Literal["ar", "en"]


class DocumentRecord(BaseModel):
    doc_id: str
    filename: str
    file_type: Literal["pdf", "txt"]
    size_bytes: int
    pages: int = 0
    chunks: int = 0
    status: DocumentStatus
    error: str | None = None
    uploaded_at: datetime
    updated_at: datetime


class UploadItemResult(BaseModel):
    filename: str
    status: Literal["ingested", "duplicate", "rejected", "failed"]
    doc_id: str | None = None
    chunks: int = 0
    detail: str | None = None


class UploadResponse(BaseModel):
    results: list[UploadItemResult]
    ingested: int
    duplicates: int
    rejected: int
    failed: int


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    session_id: str | None = Field(default=None, pattern=SESSION_ID_PATTERN)
    top_k: int | None = Field(default=None, ge=1, le=20)
    doc_ids: list[str] | None = Field(default=None, max_length=50)

    @field_validator("question")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("question must not be blank")
        return value


class RetrieveRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    doc_ids: list[str] | None = Field(default=None, max_length=50)

    @field_validator("query")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("query must not be blank")
        return value


class RetrievedChunk(BaseModel):
    chunk_id: str
    doc_id: str
    filename: str
    page: int | None
    chunk_index: int
    score: float
    text: str


class DroppedChunk(BaseModel):
    chunk_id: str
    filename: str
    score: float
    reason: Literal["below_min_relevance", "below_relative_margin", "beyond_top_k"]


class RetrievalDiagnostics(BaseModel):
    query: str
    top_k: int
    candidates: int
    kept: int
    min_relevance: float
    relevance_margin: float
    top_score: float | None
    latency_ms: int
    dropped: list[DroppedChunk]


class RetrieveResponse(BaseModel):
    chunks: list[RetrievedChunk]
    diagnostics: RetrievalDiagnostics


class Citation(BaseModel):
    id: int
    doc_id: str
    filename: str
    page: int | None
    chunk_id: str
    score: float
    excerpt: str


class AskResponse(BaseModel):
    session_id: str
    answer: str
    abstained: bool
    conflict: bool
    language: Language
    standalone_question: str
    citations: list[Citation]
    diagnostics: RetrievalDiagnostics | None
    latency_ms: int


class TurnOut(BaseModel):
    question: str
    answer: str
    abstained: bool


class SessionHistory(BaseModel):
    session_id: str
    turns: list[TurnOut]


class StatsResponse(BaseModel):
    documents_total: int
    documents_ready: int
    documents_failed: int
    documents_processing: int
    chunks_indexed: int
    active_sessions: int
    embedding_model: str
    llm_model: str
    chunk_size: int
    chunk_overlap: int
    top_k: int
    min_relevance: float


class HealthResponse(BaseModel):
    status: Literal["ok"]
    llm_configured: bool
    documents_ready: int
