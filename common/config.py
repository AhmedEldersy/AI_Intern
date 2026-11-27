import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def _env_int(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))


def _env_float(name: str, default: float) -> float:
    return float(os.getenv(name, str(default)))


@dataclass(frozen=True)
class Settings:
    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"
    llm_timeout_seconds: float = 30.0
    llm_max_retries: int = 3
    llm_backoff_seconds: float = 1.0
    llm_temperature: float = 0.0
    log_level: str = "INFO"

    embedding_model: str = "intfloat/multilingual-e5-small"
    chunk_size: int = 800
    chunk_overlap: int = 120
    top_k: int = 5
    min_relevance: float = 0.80
    relevance_margin: float = 0.08
    max_upload_mb: int = 10
    max_files_per_request: int = 10
    max_history_turns: int = 6
    max_sessions: int = 500
    rag_data_dir: Path = ROOT / "project_1_rag" / "data"

    agent_max_steps: int = 12
    agent_max_tool_attempts: int = 2
    agent_max_messages: int = 40
    agent_max_message_chars: int = 4000

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
            groq_model=os.getenv("GROQ_MODEL", cls.groq_model),
            llm_timeout_seconds=_env_float("LLM_TIMEOUT_SECONDS", cls.llm_timeout_seconds),
            llm_max_retries=_env_int("LLM_MAX_RETRIES", cls.llm_max_retries),
            llm_backoff_seconds=_env_float("LLM_BACKOFF_SECONDS", cls.llm_backoff_seconds),
            llm_temperature=_env_float("LLM_TEMPERATURE", cls.llm_temperature),
            log_level=os.getenv("LOG_LEVEL", cls.log_level).upper(),
            embedding_model=os.getenv("EMBEDDING_MODEL", cls.embedding_model),
            chunk_size=_env_int("CHUNK_SIZE", cls.chunk_size),
            chunk_overlap=_env_int("CHUNK_OVERLAP", cls.chunk_overlap),
            top_k=_env_int("TOP_K", cls.top_k),
            min_relevance=_env_float("MIN_RELEVANCE", cls.min_relevance),
            relevance_margin=_env_float("RELEVANCE_MARGIN", cls.relevance_margin),
            max_upload_mb=_env_int("MAX_UPLOAD_MB", cls.max_upload_mb),
            max_files_per_request=_env_int("MAX_FILES_PER_REQUEST", cls.max_files_per_request),
            max_history_turns=_env_int("MAX_HISTORY_TURNS", cls.max_history_turns),
            max_sessions=_env_int("MAX_SESSIONS", cls.max_sessions),
            rag_data_dir=Path(os.getenv("RAG_DATA_DIR", str(ROOT / "project_1_rag" / "data"))),
            agent_max_steps=_env_int("AGENT_MAX_STEPS", cls.agent_max_steps),
            agent_max_tool_attempts=_env_int("AGENT_MAX_TOOL_ATTEMPTS", cls.agent_max_tool_attempts),
            agent_max_messages=_env_int("AGENT_MAX_MESSAGES", cls.agent_max_messages),
            agent_max_message_chars=_env_int("AGENT_MAX_MESSAGE_CHARS", cls.agent_max_message_chars),
        )


@lru_cache
def get_settings() -> Settings:
    return Settings.from_env()
