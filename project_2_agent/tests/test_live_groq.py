import pytest

from common.config import get_settings
from common.llm import GroqLLM
from project_2_agent.app.core.agent import StudyAgent

pytestmark = pytest.mark.groq


@pytest.fixture(scope="module")
def live_agent():
    return StudyAgent(GroqLLM(get_settings()), get_settings())


def test_live_explain_routes_and_returns_structured_output(live_agent):
    result = live_agent.chat("Explain recursion in simple words with an example")
    assert result.tool_used == "explainer" and result.status == "ok"


def test_live_quiz_then_grade(live_agent):
    quiz = live_agent.chat("Quiz me on photosynthesis with 3 multiple choice questions")
    assert quiz.tool_used == "quiz" and "Correct answer" not in quiz.response
    graded = live_agent.chat("1: A\n2: B\n3: C", quiz.session_id)
    assert graded.tool_used == "evaluator" and 0 <= graded.data["percent"] <= 100


def test_live_ambiguous_request_asks_for_clarification(live_agent):
    assert live_agent.chat("help me with my studies").status == "clarify"
