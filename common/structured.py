import json
import re
from typing import Sequence, TypeVar

from pydantic import BaseModel, ValidationError

from common.errors import MalformedOutputError
from common.llm import LLM, Message
from common.logging import get_logger

T = TypeVar("T", bound=BaseModel)

logger = get_logger("common.structured")

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def extract_json(text: str) -> object:
    cleaned = _FENCE.sub("", text.strip()).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end <= start:
        raise MalformedOutputError("no JSON object found in model output")
    try:
        return json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError as exc:
        raise MalformedOutputError(f"invalid JSON: {exc.msg}") from exc


def generate_structured(
    llm: LLM,
    messages: Sequence[Message],
    model_cls: type[T],
    *,
    repair_attempts: int = 1,
    temperature: float | None = None,
    context: dict | None = None,
) -> T:
    conversation: list[Message] = list(messages)
    last_error = "unknown"
    for attempt in range(repair_attempts + 1):
        raw = llm.complete(conversation, json_mode=True, temperature=temperature)
        try:
            return model_cls.model_validate(extract_json(raw), context=context)
        except (MalformedOutputError, ValidationError) as exc:
            last_error = str(exc)[:500]
            logger.warning(
                "structured_output_invalid",
                extra={"attempt": attempt + 1, "schema": model_cls.__name__},
            )
            conversation = list(messages) + [
                ("assistant", raw[:2000]),
                (
                    "user",
                    "Your previous reply was invalid: "
                    f"{last_error}\nReturn only a corrected JSON object that matches the required schema.",
                ),
            ]
    raise MalformedOutputError(f"{model_cls.__name__} validation failed: {last_error}")
