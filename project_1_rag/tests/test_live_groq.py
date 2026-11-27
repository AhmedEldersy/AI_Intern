import json

import pytest

from common.config import get_settings
from common.llm import GroqLLM
from common.structured import generate_structured
from project_1_rag.app.generation.answerer import LLMAnswer

pytestmark = pytest.mark.groq


def test_groq_returns_valid_structured_answer():
    llm = GroqLLM(get_settings())
    messages = [
        ("system", "Return only JSON: {\"answer\": string, \"citations\": [integer], \"abstained\": boolean, \"conflict\": boolean}"),
        ("user", "Context:\n[1] (source: a.txt)\nThe office opens at 9.\n\nQuestion: When does the office open? Cite [1]."),
    ]
    result = generate_structured(llm, messages, LLMAnswer)
    assert "9" in result.answer
    json.dumps(result.model_dump())
