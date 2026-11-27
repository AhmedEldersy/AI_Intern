from datetime import date, timedelta

import pytest
from pydantic import ValidationError

from project_2_agent.app.core.schemas import (
    EvaluateRequest,
    ExplanationDraft,
    QuizInput,
    QuizQuestion,
    StudyPlanInput,
)
from project_2_agent.app.tools.normalize import normalize_bool, normalize_choice, parse_numbered_answers


@pytest.mark.parametrize(
    "raw, expected",
    [("B", "B"), ("b)", "B"), ("Answer: c", "C"), ("(D) Paris", "D"), ("ب", "B"), ("أ", "A"), ("hello", None)],
)
def test_normalize_choice(raw, expected):
    assert normalize_choice(raw) == expected


def test_normalize_choice_matches_option_text():
    assert normalize_choice("Paris", ["Rome", "Paris", "Madrid", "Berlin"]) == "B"


@pytest.mark.parametrize(
    "raw, expected",
    [("True", "True"), ("false.", "False"), ("صح", "True"), ("خطأ", "False"), ("غلط", "False"), ("maybe", None)],
)
def test_normalize_bool(raw, expected):
    assert normalize_bool(raw) == expected


def test_parse_answers_inline_and_multiline():
    assert parse_numbered_answers("1: B, 2: True, 3: it is a process", 3) == {1: "B", 2: "True", 3: "it is a process"}
    assert parse_numbered_answers("1) A\n2) False\nQ3. Photosynthesis", 3) == {1: "A", 2: "False", 3: "Photosynthesis"}


def test_parse_answers_ignores_numbers_inside_answers():
    parsed = parse_numbered_answers("1: about 3.5 meters long\n2: B", 3)
    assert parsed == {1: "about 3.5 meters long", 2: "B"}


def test_parse_answers_single_question_without_marker():
    assert parse_numbered_answers("Because of gravity", 1) == {1: "Because of gravity"}
    assert parse_numbered_answers("no markers here", 3) == {}


def test_plan_input_requires_deadline_and_valid_hours():
    with pytest.raises(ValidationError):
        StudyPlanInput(subject="Math", topics=["a"], hours_per_day=2)
    with pytest.raises(ValidationError):
        StudyPlanInput(subject="Math", topics=["a"], hours_per_day=20, days_until_deadline=3)
    with pytest.raises(ValidationError):
        StudyPlanInput(subject="Math", topics=[], hours_per_day=2, days_until_deadline=3)
    with pytest.raises(ValidationError):
        StudyPlanInput(subject="  ", topics=["a"], hours_per_day=2, days_until_deadline=3)


def test_plan_input_cleans_topics_and_resolves_deadline_date():
    deadline = date.today() + timedelta(days=9)
    data = StudyPlanInput(
        subject="Math", topics=[" Algebra ", "algebra", "Calculus."], hours_per_day=1.5,
        deadline_date=deadline, hard_topics=["calculus", "Unknown"],
    )
    assert data.topics == ["Algebra", "Calculus"]
    assert data.days_until_deadline == 9
    assert data.hard_topics == ["Calculus"]


def test_plan_input_rejects_past_deadline():
    with pytest.raises(ValidationError):
        StudyPlanInput(subject="Math", topics=["a"], hours_per_day=1, deadline_date=date.today() - timedelta(days=1))


def test_quiz_question_validation_normalises_answers():
    q = QuizQuestion(
        type="mcq", question="Capital of France?", options=["A) Rome", "B) Paris", "C) Madrid", "D) Berlin"],
        correct_answer="b", explanation="Paris is the capital.",
    )
    assert q.correct_answer == "B" and q.options[1] == "Paris"
    tf = QuizQuestion(type="true_false", question="Water is wet?", correct_answer="صح", explanation="x")
    assert tf.correct_answer == "True" and tf.options == ["True", "False"]


def test_quiz_question_rejects_malformed_questions():
    with pytest.raises(ValidationError):
        QuizQuestion(type="mcq", question="Q?", options=["a", "b", "c"], correct_answer="A", explanation="x")
    with pytest.raises(ValidationError):
        QuizQuestion(type="mcq", question="Q?", options=["a", "a", "b", "c"], correct_answer="A", explanation="x")
    with pytest.raises(ValidationError):
        QuizQuestion(type="true_false", question="Q?", correct_answer="perhaps", explanation="x")


def test_quiz_input_bounds():
    assert QuizInput(topics=["a"]).question_types == ["mcq"]
    with pytest.raises(ValidationError):
        QuizInput(topics=["a"], num_questions=99)
    with pytest.raises(ValidationError):
        QuizInput(topics=["a"], question_types=["essay"])


def test_explanation_draft_enforces_context_requirements():
    payload = {"summary": "A reasonably long summary.", "steps": [], "examples": [], "key_points": ["k"]}
    ExplanationDraft.model_validate(payload, context={"step_by_step": False, "include_examples": False})
    with pytest.raises(ValidationError):
        ExplanationDraft.model_validate(payload, context={"step_by_step": True})
    with pytest.raises(ValidationError):
        ExplanationDraft.model_validate(payload, context={"include_examples": True})


def test_evaluate_request_shapes():
    EvaluateRequest(question="q", expected_answer="a", student_answer="b")
    EvaluateRequest(session_id="abcdefgh12", answers={1: "A"})
    with pytest.raises(ValidationError):
        EvaluateRequest(question="q")
    with pytest.raises(ValidationError):
        EvaluateRequest(answers={1: "A"})
