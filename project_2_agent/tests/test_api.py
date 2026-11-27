from fastapi.testclient import TestClient

from common.errors import LLMError
from project_2_agent.app.evaluation.offline_llm import OfflineStudyLLM
from project_2_agent.app.main import create_app
from project_2_agent.tests.conftest import make_agent

PLAN_MSG = "Make me a study plan for Biology. Topics: cells, genetics, ecology. I have 2 hours per day for 10 days."


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["llm_configured"] is True and body["active_sessions"] == 0


def test_chat_multi_step_conversation_over_http(client):
    first = client.post("/chat", json={"message": PLAN_MSG}).json()
    assert first["tool_used"] == "planner" and first["status"] == "ok"
    sid = first["session_id"]
    second = client.post("/chat", json={"message": "Explain the difficult topics from this plan", "session_id": sid}).json()
    assert second["tool_used"] == "explainer" and len(second["data"]["explanations"]) == 3
    history = client.get(f"/sessions/{sid}/history").json()
    assert [m["role"] for m in history["messages"]] == ["user", "assistant", "user", "assistant"]
    assert history["context"]["subject"] == "Biology" and history["context"]["has_active_quiz"] is False


def test_chat_clarification_and_graceful_failure_return_200(tmp_path):
    with TestClient(create_app(make_agent(OfflineStudyLLM(fail_tasks={"quiz_generation"})))) as c:
        assert c.post("/chat", json={"message": "help me study"}).json()["status"] == "clarify"
        failed = c.post("/chat", json={"message": "Generate a quiz on algebra"})
        assert failed.status_code == 200 and failed.json()["status"] == "error"


def test_chat_validation(client):
    assert client.post("/chat", json={"message": "  "}).status_code == 422
    assert client.post("/chat", json={"message": "x" * 4001}).status_code == 422
    assert client.post("/chat", json={"message": "hi", "session_id": "../bad"}).status_code == 422


def test_study_plan_endpoint(client):
    body = {"subject": "Math", "topics": ["algebra", "calculus"], "hours_per_day": 2, "days_until_deadline": 5, "hard_topics": ["calculus"]}
    response = client.post("/study-plan", json=body)
    assert response.status_code == 200
    data = response.json()["data"]
    assert data["total_minutes"] == 600 and len(data["schedule"]) == 5
    assert {a["topic"]: a["priority"] for a in data["allocations"]}["calculus"] == "high"


def test_study_plan_endpoint_validation_and_infeasible(client):
    base = {"subject": "Math", "topics": ["a"], "hours_per_day": 2, "days_until_deadline": 5}
    assert client.post("/study-plan", json={**base, "hours_per_day": 30}).status_code == 422
    assert client.post("/study-plan", json={**base, "days_until_deadline": None}).status_code == 422
    assert client.post("/study-plan", json={**base, "topics": []}).status_code == 422
    crowded = {**base, "topics": [f"t{i}" for i in range(20)], "hours_per_day": 0.5, "days_until_deadline": 1}
    response = client.post("/study-plan", json=crowded)
    assert response.status_code == 422 and "reduce the topics" in response.json()["detail"]


def test_quiz_endpoint_hides_answers_by_default_and_evaluate_grades(client):
    body = {"topics": ["photosynthesis"], "num_questions": 3, "question_types": ["mcq", "true_false"]}
    quiz = client.post("/quiz", json=body).json()
    assert all("correct_answer" not in q for q in quiz["data"]["questions"])
    sid = quiz["session_id"]
    graded = client.post("/evaluate", json={"session_id": sid, "answers": {"1": "A", "2": "True", "3": "C"}})
    assert graded.status_code == 200 and graded.json()["data"]["percent"] == 66.7
    again = client.post("/evaluate", json={"session_id": sid, "answers": {"1": "A"}})
    assert again.status_code == 422


def test_quiz_endpoint_can_reveal_answers(client):
    quiz = client.post("/quiz", json={"topics": ["algebra"], "num_questions": 2, "reveal_answers": True}).json()
    assert "correct_answer" in quiz["data"]["questions"][0]


def test_quiz_endpoint_bounds(client):
    assert client.post("/quiz", json={"topics": ["a"], "num_questions": 0}).status_code == 422
    assert client.post("/quiz", json={"topics": [], "num_questions": 3}).status_code == 422
    assert client.post("/quiz", json={"topics": ["a"], "question_types": ["essay"]}).status_code == 422


def test_evaluate_single_answer(client):
    response = client.post("/evaluate", json={"question": "Capital of France?", "expected_answer": "Paris", "student_answer": "paris"})
    assert response.status_code == 200 and response.json()["data"]["score"] == 10
    wrong = client.post("/evaluate", json={"question": "Capital of France?", "expected_answer": "Paris", "student_answer": ""}).json()
    assert wrong["data"]["score"] == 0


def test_evaluate_requires_valid_shape(client):
    assert client.post("/evaluate", json={"question": "only a question"}).status_code == 422
    assert client.post("/evaluate", json={"answers": {"1": "A"}}).status_code == 422


def test_tool_endpoint_maps_provider_failure_to_502():
    with TestClient(create_app(make_agent(OfflineStudyLLM(fail_tasks={"quiz_generation"})))) as c:
        response = c.post("/quiz", json={"topics": ["algebra"]})
        assert response.status_code == 502


def test_session_history_and_clear(client):
    sid = client.post("/chat", json={"message": "hello"}).json()["session_id"]
    assert client.get(f"/sessions/{sid}/history").status_code == 200
    assert client.delete(f"/sessions/{sid}").status_code == 204
    assert client.get(f"/sessions/{sid}/history").status_code == 404
    assert client.delete(f"/sessions/{sid}").status_code == 404
    assert client.get("/sessions/short/history").status_code == 422


def test_history_never_exposes_quiz_answers(client):
    sid = client.post("/chat", json={"message": "Quiz me on photosynthesis with 3 questions"}).json()["session_id"]
    raw = client.get(f"/sessions/{sid}/history").text
    assert "correct_answer" not in raw and "explanation" not in raw


def test_llm_error_on_intent_falls_back_to_rules():
    class IntentDown(OfflineStudyLLM):
        def complete(self, messages, **kw):
            if "TASK=intent_classification" in messages[0][1]:
                raise LLMError("down")
            return super().complete(messages, **kw)

    with TestClient(create_app(make_agent(IntentDown()))) as c:
        body = c.post("/chat", json={"message": "Explain recursion"}).json()
        assert body["status"] == "ok" and body["trace"][0] == "understand:heuristic:explain"
