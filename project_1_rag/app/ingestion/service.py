import hashlib
import os
from datetime import datetime, timezone
from pathlib import Path

from common.config import Settings
from common.logging import get_logger
from project_1_rag.app.core.errors import DocumentLoadError, DocumentNotFound, UploadRejected
from project_1_rag.app.core.schemas import DocumentRecord, UploadItemResult
from project_1_rag.app.ingestion.chunker import split_pages
from project_1_rag.app.ingestion.loader import load_document
from project_1_rag.app.ingestion.registry import DocumentRegistry
from project_1_rag.app.ingestion.validation import sanitize_filename, validate_payload
from project_1_rag.app.retrieval.embeddings import Embedder
from project_1_rag.app.retrieval.vectorstore import VectorStore

logger = get_logger("rag.ingestion")


def _now() -> datetime:
    return datetime.now(timezone.utc)


class IngestionService:
    def __init__(
        self,
        settings: Settings,
        registry: DocumentRegistry,
        store: VectorStore,
        embedder: Embedder,
        uploads_dir: Path,
    ) -> None:
        self._settings = settings
        self._registry = registry
        self._store = store
        self._embedder = embedder
        self._uploads_dir = uploads_dir
        uploads_dir.mkdir(parents=True, exist_ok=True)

    def _stored_path(self, record: DocumentRecord) -> Path:
        return self._uploads_dir / f"{record.doc_id}.{record.file_type}"

    def _write_file(self, path: Path, data: bytes) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, path)

    def ingest_upload(self, raw_filename: str | None, data: bytes) -> UploadItemResult:
        filename = sanitize_filename(raw_filename)
        try:
            file_type = validate_payload(filename, data, self._settings.max_upload_mb * 1024 * 1024)
        except UploadRejected as exc:
            logger.info("upload_rejected", extra={"upload_name": filename, "code": exc.code})
            return UploadItemResult(filename=filename, status="rejected", detail=f"{exc.code}: {exc.detail}")

        doc_id = hashlib.sha256(data).hexdigest()[:32]
        existing = self._registry.get(doc_id)
        if existing is not None and existing.status == "ready":
            return UploadItemResult(
                filename=filename,
                status="duplicate",
                doc_id=doc_id,
                chunks=existing.chunks,
                detail=f"identical content already ingested as '{existing.filename}'",
            )

        now = _now()
        record = DocumentRecord(
            doc_id=doc_id,
            filename=filename,
            file_type=file_type,
            size_bytes=len(data),
            status="processing",
            uploaded_at=existing.uploaded_at if existing else now,
            updated_at=now,
        )
        self._write_file(self._stored_path(record), data)
        self._registry.put(record)
        record = self._process(record)
        if record.status == "ready":
            return UploadItemResult(filename=filename, status="ingested", doc_id=doc_id, chunks=record.chunks)
        return UploadItemResult(filename=filename, status="failed", doc_id=doc_id, detail=record.error)

    def _process(self, record: DocumentRecord) -> DocumentRecord:
        try:
            pages = load_document(self._stored_path(record), record.file_type)
            chunks = split_pages(
                pages,
                record.doc_id,
                record.filename,
                self._settings.chunk_size,
                self._settings.chunk_overlap,
            )
            if not chunks:
                raise DocumentLoadError("document produced no usable text chunks")
            embeddings = self._embedder.embed_passages([c.text for c in chunks])
            stored = self._store.replace_document(record.doc_id, chunks, embeddings)
            updated = record.model_copy(
                update={"status": "ready", "pages": len(pages), "chunks": stored, "error": None, "updated_at": _now()}
            )
        except DocumentLoadError as exc:
            self._store.delete_document(record.doc_id)
            updated = record.model_copy(update={"status": "failed", "error": str(exc), "updated_at": _now()})
        except ImportError:
            self._store.delete_document(record.doc_id)
            updated = record.model_copy(
                update={
                    "status": "failed",
                    "error": "embedding backend is not installed (pip install sentence-transformers)",
                    "updated_at": _now(),
                }
            )
        except Exception as exc:
            logger.exception("ingestion_failed", extra={"doc_id": record.doc_id})
            self._store.delete_document(record.doc_id)
            updated = record.model_copy(
                update={"status": "failed", "error": f"processing failed: {type(exc).__name__}", "updated_at": _now()}
            )
        self._registry.put(updated)
        logger.info(
            "document_processed",
            extra={"doc_id": updated.doc_id, "status": updated.status, "chunks": updated.chunks},
        )
        return updated

    def reprocess(self, doc_id: str) -> DocumentRecord:
        record = self._registry.get(doc_id)
        if record is None:
            raise DocumentNotFound(doc_id)
        if not self._stored_path(record).exists():
            raise DocumentNotFound(f"stored file for {doc_id} is missing")
        processing = record.model_copy(update={"status": "processing", "error": None, "updated_at": _now()})
        self._registry.put(processing)
        return self._process(processing)

    def delete(self, doc_id: str) -> None:
        record = self._registry.get(doc_id)
        if record is None:
            raise DocumentNotFound(doc_id)
        self._store.delete_document(doc_id)
        self._registry.delete(doc_id)
        self._stored_path(record).unlink(missing_ok=True)
        logger.info("document_deleted", extra={"doc_id": doc_id})

    def get(self, doc_id: str) -> DocumentRecord:
        record = self._registry.get(doc_id)
        if record is None:
            raise DocumentNotFound(doc_id)
        return record

    def list(self) -> list[DocumentRecord]:
        return self._registry.list()
