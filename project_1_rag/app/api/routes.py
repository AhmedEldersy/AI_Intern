from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, Path, Request, Response, UploadFile, status

from project_1_rag.app.core.schemas import (
    SESSION_ID_PATTERN,
    AskRequest,
    AskResponse,
    DocumentRecord,
    HealthResponse,
    RetrieveRequest,
    RetrieveResponse,
    SessionHistory,
    StatsResponse,
    UploadItemResult,
    UploadResponse,
)
from project_1_rag.app.core.service import RagService

router = APIRouter()

SessionId = Annotated[str, Path(pattern=SESSION_ID_PATTERN)]


def get_service(request: Request) -> RagService:
    return request.app.state.service


Service = Annotated[RagService, Depends(get_service)]


@router.get("/health", response_model=HealthResponse, tags=["system"])
def health(service: Service) -> HealthResponse:
    return service.health()


@router.get("/stats", response_model=StatsResponse, tags=["system"])
def stats(service: Service) -> StatsResponse:
    return service.stats()


@router.post("/documents", response_model=UploadResponse, tags=["documents"])
def upload_documents(
    request: Request,
    response: Response,
    service: Service,
    files: Annotated[list[UploadFile], File(description="PDF or TXT files")],
) -> UploadResponse:
    settings = service.settings
    max_bytes = settings.max_upload_mb * 1024 * 1024
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > max_bytes * settings.max_files_per_request + 65536:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "request body is too large")
    if len(files) > settings.max_files_per_request:
        raise HTTPException(
            422,
            f"at most {settings.max_files_per_request} files per request",
        )
    results: list[UploadItemResult] = []
    for upload in files:
        data = upload.file.read(max_bytes + 1)
        results.append(service.ingestion.ingest_upload(upload.filename, data))
    counts = {s: sum(r.status == s for r in results) for s in ("ingested", "duplicate", "rejected", "failed")}
    if counts["ingested"]:
        response.status_code = status.HTTP_201_CREATED
    elif counts["duplicate"]:
        response.status_code = status.HTTP_200_OK
    else:
        response.status_code = 422
    return UploadResponse(
        results=results,
        ingested=counts["ingested"],
        duplicates=counts["duplicate"],
        rejected=counts["rejected"],
        failed=counts["failed"],
    )


@router.get("/documents", response_model=list[DocumentRecord], tags=["documents"])
def list_documents(service: Service) -> list[DocumentRecord]:
    return service.ingestion.list()


@router.get("/documents/{doc_id}", response_model=DocumentRecord, tags=["documents"])
def get_document(doc_id: str, service: Service) -> DocumentRecord:
    return service.ingestion.get(doc_id)


@router.delete("/documents/{doc_id}", status_code=status.HTTP_204_NO_CONTENT, tags=["documents"])
def delete_document(doc_id: str, service: Service) -> Response:
    service.ingestion.delete(doc_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/documents/{doc_id}/reprocess", response_model=DocumentRecord, tags=["documents"])
def reprocess_document(doc_id: str, service: Service) -> DocumentRecord:
    return service.ingestion.reprocess(doc_id)


@router.post("/ask", response_model=AskResponse, tags=["qa"])
def ask(body: AskRequest, service: Service) -> AskResponse:
    return service.ask(body.question, body.session_id, body.top_k, body.doc_ids)


@router.post("/retrieve", response_model=RetrieveResponse, tags=["qa"])
def retrieve(body: RetrieveRequest, service: Service) -> RetrieveResponse:
    return service.retrieve(body.query, body.top_k, body.doc_ids)


@router.get("/sessions/{session_id}", response_model=SessionHistory, tags=["sessions"])
def get_session(session_id: SessionId, service: Service) -> SessionHistory:
    return service.session_history(session_id)


@router.delete("/sessions/{session_id}", status_code=status.HTTP_204_NO_CONTENT, tags=["sessions"])
def clear_session(session_id: SessionId, service: Service) -> Response:
    service.clear_session(session_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
