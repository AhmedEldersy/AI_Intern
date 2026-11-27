import re
from dataclasses import dataclass

from pydantic import BaseModel, Field

from common.config import Settings
from common.errors import LLMError
from common.llm import LLM, Message
from common.logging import get_logger
from common.structured import generate_structured
from project_1_rag.app.generation.prompts import (
    NO_ANSWER_TEXT,
    condense_system_prompt,
    condense_user_prompt,
    detect_language,
    rag_system_prompt,
    rag_user_prompt,
)
from project_1_rag.app.memory.sessions import Turn
from project_1_rag.app.retrieval.vectorstore import Hit

logger = get_logger("rag.answerer")

_MARKER = re.compile(r"\[(\d+)\]")


class LLMAnswer(BaseModel):
    answer: str = Field(min_length=1)
    citations: list[int] = Field(default_factory=list)
    abstained: bool = False
    conflict: bool = False


@dataclass
class GeneratedAnswer:
    answer: str
    abstained: bool
    conflict: bool
    cited_hits: list[tuple[int, Hit]]
    language: str


class Answerer:
    def __init__(self, llm: LLM, settings: Settings) -> None:
        self._llm = llm
        self._settings = settings

    def standalone_question(self, question: str, history: list[Turn]) -> str:
        if not history:
            return question
        pairs = [(t.question, t.answer) for t in history[-self._settings.max_history_turns :]]
        messages: list[Message] = [
            ("system", condense_system_prompt()),
            ("user", condense_user_prompt(pairs, question)),
        ]
        try:
            rewritten = self._llm.complete(messages, json_mode=False, temperature=0.0).strip().strip('"')
        except LLMError:
            logger.warning("condense_failed_using_fallback")
            return f"{history[-1].question} {question}"
        if not rewritten or len(rewritten) > max(400, len(question) * 6):
            return question
        return rewritten

    def answer(self, question: str, history: list[Turn], hits: list[Hit]) -> GeneratedAnswer:
        language = detect_language(question)
        messages: list[Message] = [("system", rag_system_prompt(language))]
        for turn in history[-self._settings.max_history_turns :]:
            messages.append(("user", turn.question))
            messages.append(("assistant", turn.answer[:600]))
        messages.append(("user", rag_user_prompt(question, hits)))
        parsed = generate_structured(self._llm, messages, LLMAnswer, repair_attempts=1)
        return self._postprocess(parsed, hits, language)

    @staticmethod
    def _postprocess(parsed: LLMAnswer, hits: list[Hit], language: str) -> GeneratedAnswer:
        valid = set(range(1, len(hits) + 1))
        answer = _MARKER.sub(lambda m: m.group(0) if int(m.group(1)) in valid else "", parsed.answer).strip()
        if parsed.abstained:
            return GeneratedAnswer(answer or NO_ANSWER_TEXT[language], True, False, [], language)
        cited_ids: list[int] = []
        for cid in parsed.citations:
            if cid in valid and cid not in cited_ids:
                cited_ids.append(cid)
        for match in _MARKER.finditer(answer):
            cid = int(match.group(1))
            if cid in valid and cid not in cited_ids:
                cited_ids.append(cid)
        if not cited_ids or not answer:
            logger.warning("ungrounded_answer_blocked")
            return GeneratedAnswer(NO_ANSWER_TEXT[language], True, False, [], language)
        cited_ids.sort()
        cited = [(cid, hits[cid - 1]) for cid in cited_ids]
        return GeneratedAnswer(answer, False, parsed.conflict, cited, language)
