import time
from typing import Protocol, Sequence

from common.config import Settings, get_settings
from common.errors import LLMConfigurationError, LLMError
from common.logging import get_logger

Message = tuple[str, str]

logger = get_logger("common.llm")


class LLM(Protocol):
    def complete(
        self,
        messages: Sequence[Message],
        *,
        json_mode: bool = False,
        temperature: float | None = None,
    ) -> str: ...


class GroqLLM:
    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._clients: dict[tuple[bool, float], object] = {}

    def _client(self, json_mode: bool, temperature: float):
        key = (json_mode, temperature)
        if key not in self._clients:
            if not self._settings.groq_api_key:
                raise LLMConfigurationError("GROQ_API_KEY is not configured")
            from langchain_groq import ChatGroq

            kwargs = {}
            if json_mode:
                kwargs["model_kwargs"] = {"response_format": {"type": "json_object"}}
            self._clients[key] = ChatGroq(
                model=self._settings.groq_model,
                api_key=self._settings.groq_api_key,
                temperature=temperature,
                timeout=self._settings.llm_timeout_seconds,
                max_retries=0,
                **kwargs,
            )
        return self._clients[key]

    @staticmethod
    def _to_langchain(messages: Sequence[Message]):
        from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

        mapping = {"system": SystemMessage, "user": HumanMessage, "assistant": AIMessage}
        return [mapping[role](content=content) for role, content in messages]

    def complete(
        self,
        messages: Sequence[Message],
        *,
        json_mode: bool = False,
        temperature: float | None = None,
    ) -> str:
        temp = self._settings.llm_temperature if temperature is None else temperature
        client = self._client(json_mode, temp)
        payload = self._to_langchain(messages)
        attempts = max(1, self._settings.llm_max_retries)
        last_error: Exception | None = None
        for attempt in range(1, attempts + 1):
            started = time.perf_counter()
            try:
                response = client.invoke(payload)
                content = response.content if isinstance(response.content, str) else str(response.content)
                logger.info(
                    "llm_call_ok",
                    extra={"attempt": attempt, "latency_ms": round((time.perf_counter() - started) * 1000)},
                )
                return content
            except Exception as exc:
                last_error = exc
                retryable = self._is_retryable(exc)
                logger.warning(
                    "llm_call_failed",
                    extra={"attempt": attempt, "retryable": retryable, "error": type(exc).__name__},
                )
                if not retryable or attempt == attempts:
                    break
                time.sleep(self._settings.llm_backoff_seconds * (2 ** (attempt - 1)))
        raise LLMError(f"LLM request failed: {type(last_error).__name__}") from last_error

    @staticmethod
    def _is_retryable(exc: Exception) -> bool:
        status = getattr(exc, "status_code", None)
        if isinstance(status, int):
            return status in (408, 409, 429) or status >= 500
        name = type(exc).__name__.lower()
        return any(token in name for token in ("timeout", "connection", "ratelimit", "internalserver"))
