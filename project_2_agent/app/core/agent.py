import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError

from common.config import Settings
from common.llm import LLM
from common.logging import get_logger
from project_2_agent.app.core.schemas import (
    AgentResponse,
    MessageOut,
    SessionContextOut,
    SessionHistory,
)
from project_2_agent.app.graph.builder import build_graph
from project_2_agent.app.graph.intent import detect_language
from project_2_agent.app.graph.nodes import ERRORS

logger = get_logger("agent.service")


class SessionNotFound(Exception):
    pass


@dataclass
class _Entry:
    lock: threading.Lock


class StudyAgent:
    def __init__(self, llm: LLM, settings: Settings, checkpointer=None) -> None:
        self._settings = settings
        self._checkpointer = checkpointer or InMemorySaver()
        self._graph = build_graph(llm, settings, self._checkpointer)
        self._sessions: OrderedDict[str, _Entry] = OrderedDict()
        self._registry_lock = threading.Lock()

    @property
    def graph(self):
        return self._graph

    @staticmethod
    def new_session_id() -> str:
        import uuid

        return uuid.uuid4().hex

    def _entry(self, session_id: str) -> _Entry:
        with self._registry_lock:
            entry = self._sessions.get(session_id)
            if entry is None:
                entry = _Entry(lock=threading.Lock())
                self._sessions[session_id] = entry
            self._sessions.move_to_end(session_id)
            while len(self._sessions) > self._settings.max_sessions:
                evicted, _ = self._sessions.popitem(last=False)
                self._checkpointer.delete_thread(evicted)
            return entry

    def exists(self, session_id: str) -> bool:
        with self._registry_lock:
            return session_id in self._sessions

    def count(self) -> int:
        with self._registry_lock:
            return len(self._sessions)

    def _config(self, session_id: str) -> dict:
        return {
            "configurable": {"thread_id": session_id},
            "recursion_limit": self._settings.agent_max_steps * 2 + 6,
        }

    def chat(self, message: str, session_id: str | None = None, forced: dict | None = None) -> AgentResponse:
        sid = session_id or self.new_session_id()
        entry = self._entry(sid)
        payload: dict[str, Any] = {"session_id": sid, "user_input": message, "forced": forced}
        with entry.lock:
            try:
                state = self._graph.invoke(payload, config=self._config(sid))
            except GraphRecursionError:
                logger.error("graph_recursion_limit", extra={"session": sid[:8]})
                language = detect_language(message)
                return AgentResponse(
                    session_id=sid,
                    response=ERRORS[language]["step_limit"],
                    intent="unknown",
                    tool_used=None,
                    status="error",
                    data=None,
                    trace=["recursion_limit"],
                    steps=self._settings.agent_max_steps,
                )
        result = state.get("tool_result")
        data = result["data"] if result and state.get("status") == "ok" else None
        return AgentResponse(
            session_id=sid,
            response=state.get("response", ""),
            intent=state.get("intent", "unknown"),
            tool_used=state.get("tool_name") if state.get("status") == "ok" else None,
            status=state.get("status") or "error",
            data=data,
            trace=state.get("trace", []),
            steps=state.get("step_count", 0),
        )

    def history(self, session_id: str) -> SessionHistory:
        if not self.exists(session_id):
            raise SessionNotFound(session_id)
        snapshot = self._graph.get_state(self._config(session_id))
        values = snapshot.values or {}
        context = values.get("study_context", {}) or {}
        return SessionHistory(
            session_id=session_id,
            messages=[MessageOut(**m) for m in values.get("messages", [])],
            context=SessionContextOut(
                subject=context.get("subject"),
                topics=context.get("topics", []),
                has_active_quiz=bool(context.get("active_quiz")),
                language=context.get("language"),
            ),
        )

    def clear(self, session_id: str) -> None:
        with self._registry_lock:
            if self._sessions.pop(session_id, None) is None:
                raise SessionNotFound(session_id)
        self._checkpointer.delete_thread(session_id)


def build_agent(settings: Settings) -> StudyAgent:
    from common.llm import GroqLLM

    return StudyAgent(GroqLLM(settings), settings)
