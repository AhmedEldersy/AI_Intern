from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from common.config import get_settings
from common.errors import LLMConfigurationError, LLMError
from common.logging import configure_logging, get_logger
from project_1_rag.app.api.routes import router
from project_1_rag.app.core.errors import DocumentNotFound, SessionNotFound
from project_1_rag.app.core.service import RagService, build_service

logger = get_logger("rag.api")


def create_app(service: RagService | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        settings = get_settings()
        configure_logging(settings.log_level)
        app.state.service = service or build_service(settings)
        yield

    app = FastAPI(
        title="Multi-Document RAG API",
        version="1.0.0",
        description="Upload PDF and TXT documents, then ask grounded questions with citations in Arabic or English.",
        lifespan=lifespan,
    )
    app.include_router(router)

    @app.exception_handler(DocumentNotFound)
    async def _doc_not_found(_: Request, exc: DocumentNotFound) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": f"document not found: {exc}"})

    @app.exception_handler(SessionNotFound)
    async def _session_not_found(_: Request, exc: SessionNotFound) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": "session not found"})

    @app.exception_handler(LLMConfigurationError)
    async def _llm_config(_: Request, exc: LLMConfigurationError) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": "language model is not configured (set GROQ_API_KEY)"})

    @app.exception_handler(LLMError)
    async def _llm_error(_: Request, exc: LLMError) -> JSONResponse:
        logger.error("llm_error", extra={"error": str(exc)})
        return JSONResponse(status_code=502, content={"detail": "language model request failed, try again later"})

    return app


app = create_app()
