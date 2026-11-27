from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from common.config import get_settings
from common.logging import configure_logging
from project_2_agent.app.api.routes import router
from project_2_agent.app.core.agent import SessionNotFound, StudyAgent, build_agent


def create_app(agent: StudyAgent | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        settings = get_settings()
        configure_logging(settings.log_level)
        app.state.agent = agent or build_agent(settings)
        yield

    app = FastAPI(
        title="Autonomous AI Study Assistant API",
        version="1.0.0",
        description="LangGraph agent that routes study requests to a planner, explainer, quiz generator and answer evaluator.",
        lifespan=lifespan,
    )
    app.include_router(router)

    @app.exception_handler(SessionNotFound)
    async def _not_found(_: Request, exc: SessionNotFound) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": "session not found"})

    return app


app = create_app()
