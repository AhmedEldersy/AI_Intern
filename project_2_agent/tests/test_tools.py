import json
from datetime import date

import pytest

from common.errors import MalformedOutputError
from project_2_agent.app.core.schemas import EvaluateInput, ExplainInput, QuizInput, QuizQuestion, StudyPlanInput
from project_2_agent.app.tools.base import InfeasibleRequest
from project_2_agent.app.tools.evaluator import AnswerEvaluatorTool, lexical_overlap, verdict_for
from project_2_agent.app.tools.explainer import TopicExplainerTool
from project_2_agent.app.tools.planner import StudyPlannerTool
from project_2_agent.app.tools.quiz import QuizGeneratorTool
from project_2_agent.tests.conftest import ScriptedLLM


def plan_input(**kw):
    base = dict(subject="Biology", topics=["Cells", "Genetics", "Ecology"], hours_per_day=2, days_until_deadline=10)
    base.update(kw)
    return StudyPlanInput(**base)


def test_plan_uses_all_available_time_exactly():
    plan = StudyPlannerTool().run(plan_input(start_date=date(2030, 1, 1)))
    assert plan.total_minutes == 1200
    assert sum(s.minutes for d in plan.schedule for s in d.sessions) == 1200
    assert all(d.total_minutes <= 120 for d in plan.schedule)
    assert [d.date.isoformat() for d in plan.schedule][:2] == ["2030-01-01", "2030-01-02"]


def test_plan_has_revision_and_priorities():
    plan = StudyPlannerTool().run(plan_input(hard_topics=["Genetics"]))
    assert plan.revision_sessions >= 3
    by_topic = {a.topic: a for a in plan.allocations}
    assert by_topic["Genetics"].priority == "high"
    assert by_topic["Genetics"].study_minutes > by_topic["Cells"].study_minutes
    assert all(a.revision_minutes > 0 for a in plan.allocations)
    assert plan.allocations[0].topic == "Genetics"


def test_plan_sessions_never_exceed_block_limit_per_block():
    plan = StudyPlannerTool().run(plan_input(hours_per_day=6, days_until_deadline=2))
    assert plan.total_minutes == 720 and all(s.minutes <= 90 for d in plan.schedule for s in d.sessions)


def test_plan_single_day_single_topic():
    plan = StudyPlannerTool().run(plan_input(topics=["Only"], hours_per_day=1, days_until_deadline=1))
    assert plan.total_minutes == 60 and len(plan.schedule) == 1


def test_plan_infeasible_request_is_reported():
    with pytest.raises(InfeasibleRequest) as info:
        StudyPlannerTool().run(plan_input(topics=[f"t{i}" for i in range(20)], hours_per_day=0.5, days_until_deadline=1))
    assert "reduce the topics" in info.value.message


def test_plan_arabic_tips():
    plan = StudyPlannerTool().run(plan_input(language="ar"))
    assert any("مذاكرة" in tip for tip in plan.tips)


def valid_explanation(**over):
    body = {"summary": "Recursion is when a function calls itself.", "steps": [
        {"title": "Base case", "explanation": "Stop condition."},
        {"title": "Recursive case", "explanation": "Call itself."},
        {"title": "Combine", "explanation": "Merge results."}],
        "examples": ["factorial"], "key_points": ["base case"], "common_mistakes": ["no base case"]}
    body.update(over)
    return json.dumps(body)


def test_explainer_returns_structured_output_and_drops_steps_when_not_requested():
    llm = ScriptedLLM([valid_explanation()])
    result = TopicExplainerTool(llm).run(ExplainInput(topic="Recursion"))
    assert result.steps == [] and result.examples == ["factorial"]
    assert "Recursion" in llm.calls[0][1][1]


def test_explainer_step_by_step_repairs_missing_steps():
    llm = ScriptedLLM([valid_explanation(steps=[]), valid_explanation()])
    result = TopicExplainerTool(llm).run(ExplainInput(topic="Recursion", step_by_step=True))
    assert len(result.steps) == 3 and len(llm.calls) == 2


def test_explainer_fails_after_failed_repair():
    llm = ScriptedLLM(["junk", "junk"])
    with pytest.raises(MalformedOutputError):
        TopicExplainerTool(llm).run(ExplainInput(topic="Recursion"))


def quiz_payload(types, n):
    questions = []
    for i in range(n):
        kind = types[i % len(types)]
        q = {"type": kind, "question": f"Question {i}?", "explanation": "because", "topic": "t", "options": [], "correct_answer": "x"}
        if kind == "mcq":
            q.update(options=["a", "b", "c", "d"], correct_answer="A")
        if kind == "true_false":
            q.update(options=["True", "False"], correct_answer="True")
        questions.append(q)
    return json.dumps({"questions": questions})


def test_quiz_generator_numbers_questions_and_hides_answers_in_public_view():
    llm = ScriptedLLM([quiz_payload(["mcq", "true_false"], 4)])
    quiz = QuizGeneratorTool(llm).run(QuizInput(topics=["t"], num_questions=4, question_types=["mcq", "true_false"]))
    assert [q.id for q in quiz.questions] == [1, 2, 3, 4]
    assert all(not hasattr(p, "correct_answer") for p in quiz.public())


def test_quiz_generator_rejects_too_few_or_wrong_types():
    with pytest.raises(MalformedOutputError):
        QuizGeneratorTool(ScriptedLLM([quiz_payload(["mcq"], 2), quiz_payload(["mcq"], 2)])).run(QuizInput(topics=["t"], num_questions=3))
    with pytest.raises(MalformedOutputError):
        QuizGeneratorTool(ScriptedLLM([quiz_payload(["true_false"], 3)])).run(QuizInput(topics=["t"], num_questions=3))
    with pytest.raises(MalformedOutputError):
        QuizGeneratorTool(ScriptedLLM([quiz_payload(["mcq"], 3)])).run(
            QuizInput(topics=["t"], num_questions=3, question_types=["mcq", "short_answer"])
        )


def test_quiz_generator_truncates_extra_questions():
    quiz = QuizGeneratorTool(ScriptedLLM([quiz_payload(["mcq"], 6)])).run(QuizInput(topics=["t"], num_questions=3))
    assert len(quiz.questions) == 3


def test_evaluator_grades_objective_answers_without_llm():
    llm = ScriptedLLM([])
    tool = AnswerEvaluatorTool(llm)
    ok = tool.evaluate(EvaluateInput(question="q", expected_answer="B", student_answer="b)", question_type="mcq"))
    bad = tool.evaluate(EvaluateInput(question="q", expected_answer="True", student_answer="خطأ", question_type="true_false"))
    assert ok.score == 10 and ok.method == "rule_based" and bad.score == 0 and bad.verdict == "incorrect"
    assert llm.calls == []


def test_evaluator_empty_answer_scores_zero_without_llm():
    llm = ScriptedLLM([])
    result = AnswerEvaluatorTool(llm).evaluate(EvaluateInput(question="q", expected_answer="Gravity", student_answer="  "))
    assert result.score == 0 and llm.calls == []


def test_evaluator_exact_match_short_answer():
    result = AnswerEvaluatorTool(ScriptedLLM([])).evaluate(
        EvaluateInput(question="q", expected_answer="Photosynthesis", student_answer=" photosynthesis. ")
    )
    assert result.method == "exact_match" and result.score == 10


def test_evaluator_llm_grading_with_confidence_flags():
    grade = json.dumps({"score": 9.2, "mistakes": [], "feedback": "Great.", "knowledge_gaps": []})
    tool = AnswerEvaluatorTool(ScriptedLLM([grade]))
    agree = tool.evaluate(EvaluateInput(question="q", expected_answer="plants make sugar from light", student_answer="plants make sugar using light"))
    assert agree.score == 9.0 and agree.verdict == "correct" and agree.confidence == "high"
    disagree = AnswerEvaluatorTool(ScriptedLLM([grade])).evaluate(
        EvaluateInput(question="q", expected_answer="plants make sugar from light", student_answer="the moon orbits earth")
    )
    assert disagree.confidence == "low" and disagree.method == "llm"


def test_evaluator_rejects_out_of_range_llm_scores():
    bad = json.dumps({"score": 42, "mistakes": [], "feedback": "x", "knowledge_gaps": []})
    with pytest.raises(MalformedOutputError):
        AnswerEvaluatorTool(ScriptedLLM([bad, bad])).evaluate(
            EvaluateInput(question="q", expected_answer="a long reference answer", student_answer="something else")
        )


def test_grade_quiz_mixed_answers_and_unanswered():
    questions = [
        QuizQuestion(id=1, type="mcq", question="Q1?", options=["a", "b", "c", "d"], correct_answer="C", explanation="e1", topic="t1"),
        QuizQuestion(id=2, type="true_false", question="Q2?", correct_answer="False", explanation="e2", topic="t2"),
        QuizQuestion(id=3, type="mcq", question="Q3?", options=["a", "b", "c", "d"], correct_answer="A", explanation="e3", topic="t3"),
    ]
    result = AnswerEvaluatorTool(ScriptedLLM([])).grade_quiz(questions, {1: "C", 2: "True"}, "en")
    assert result.total_score == 10 and result.percent == 33.3
    assert [i.verdict for i in result.items] == ["correct", "incorrect", "incorrect"]
    assert result.items[2].method == "unanswered"
    assert set(result.weak_topics) == {"t2", "t3"}


def test_verdict_thresholds_and_overlap():
    assert [verdict_for(s) for s in (10, 8, 7.5, 4, 3.5, 0)] == ["correct", "correct", "partial", "partial", "incorrect", "incorrect"]
    assert lexical_overlap("sugar light", "light and sugar") == 1.0
    assert lexical_overlap("", "x") == 0.0
