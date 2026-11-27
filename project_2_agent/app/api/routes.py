from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path, Request, Response, status

from project_2_agent.app.core.agent import StudyAgent
from project_2_agent.app.core.schemas import (
    SESSION_ID_PATTERN,
    AgentResponse,
    ChatRequest,
    EvaluateRequest,
    HealthResponse,
    QuizRequest,
    SessionHistory,
    StudyPlanRequest,
)

router = APIRouter()

SessionId = Annotated[str, Path(pattern=SESSION_ID_PATTERN)]


def get_agent(request: Request) -> StudyAgent:
    return request.app.state.agent


Agent = Annotated[StudyAgent, Depends(get_agent)]


def _direct(result: AgentResponse) -> AgentResponse:
    if result.status == "clarify":
        raise HTTPException(422, result.response)
    if result.status == "error":
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, result.response)
    return result


@router.get("/health", response_model=HealthResponse, tags=["system"])
def health(agent: Agent) -> HealthResponse:
    return HealthResponse(
        status="ok",
        llm_configured=bool(agent._settings.groq_api_key),
        active_sessions=agent.count(),
    )


@router.post("/chat", response_model=AgentResponse, tags=["agent"])
def chat(body: ChatRequest, agent: Agent) -> AgentResponse:
    return agent.chat(body.message, body.session_id)


@router.post("/study-plan", response_model=AgentResponse, tags=["tools"])
def study_plan(body: StudyPlanRequest, agent: Agent) -> AgentResponse:
    forced = {
        "intent": "study_plan",
        "language": body.language,
        "subject": body.subject,
        "topics": body.topics,
        "hours_per_day": body.hours_per_day,
        "days_until_deadline": body.days_until_deadline,
        "deadline_date": body.deadline_date.isoformat() if body.deadline_date else None,
        "difficulty": body.difficulty,
        "hard_topics": body.hard_topics,
    }
    return _direct(agent.chat("study plan request", body.session_id, forced))


@router.post("/quiz", response_model=AgentResponse, tags=["tools"])
def quiz(body: QuizRequest, agent: Agent) -> AgentResponse:
    forced = {
        "intent": "quiz",
        "language": body.language,
        "topics": body.topics,
        "num_questions": body.num_questions,
        "question_types": body.question_types,
        "difficulty": body.difficulty,
        "reveal_answers": body.reveal_answers,
    }
    return _direct(agent.chat("quiz request", body.session_id, forced))


@router.post("/evaluate", response_model=AgentResponse, tags=["tools"])
def evaluate(body: EvaluateRequest, agent: Agent) -> AgentResponse:
    forced: dict = {"intent": "evaluate", "language": body.language}
    text = "evaluate request"
    if body.answers:
        text = "\n".join(f"{number}: {answer}" for number, answer in sorted(body.answers.items()))
        forced["student_answer"] = text
    else:
        forced.update(
            question=body.question, expected_answer=body.expected_answer, student_answer=body.student_answer
        )
    return _direct(agent.chat(text, body.session_id, forced))


@router.get("/sessions/{session_id}/history", response_model=SessionHistory, tags=["sessions"])
def session_history(session_id: SessionId, agent: Agent) -> SessionHistory:
    return agent.history(session_id)


@router.delete("/sessions/{session_id}", status_code=status.HTTP_204_NO_CONTENT, tags=["sessions"])
def clear_session(session_id: SessionId, agent: Agent) -> Response:
    agent.clear(session_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
