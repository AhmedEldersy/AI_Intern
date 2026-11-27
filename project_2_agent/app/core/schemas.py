import re
from datetime import date, timedelta
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator

from project_2_agent.app.tools.normalize import (
    normalize_bool,
    normalize_choice,
    strip_option_prefix,
)

SESSION_ID_PATTERN = r"^[A-Za-z0-9_-]{8,64}$"

Difficulty = Literal["beginner", "intermediate", "advanced"]
Depth = Literal["basic", "intermediate", "advanced"]
Language = Literal["ar", "en"]
QuestionType = Literal["mcq", "true_false", "short_answer"]
Intent = Literal["study_plan", "explain", "quiz", "evaluate", "clarify", "chitchat"]
Verdict = Literal["correct", "partial", "incorrect"]


def clean_list(values, limit: int = 120) -> list[str]:
    if isinstance(values, str):
        values = [values]
    seen: set[str] = set()
    cleaned: list[str] = []
    for value in values or []:
        text = re.sub(r"\s+", " ", str(value)).strip(" .,;:-")[:limit]
        key = text.casefold()
        if text and key not in seen:
            seen.add(key)
            cleaned.append(text)
    return cleaned


class StudyPlanInput(BaseModel):
    subject: str = Field(min_length=1, max_length=120)
    topics: list[str] = Field(min_length=1, max_length=30)
    hours_per_day: float = Field(gt=0, le=16)
    days_until_deadline: int | None = Field(default=None, ge=1, le=365)
    deadline_date: date | None = None
    difficulty: Difficulty = "intermediate"
    hard_topics: list[str] = Field(default_factory=list, max_length=30)
    language: Language = "en"
    start_date: date | None = None

    @field_validator("subject")
    @classmethod
    def _subject(cls, value: str) -> str:
        value = re.sub(r"\s+", " ", value).strip()
        if not value:
            raise ValueError("subject must not be blank")
        return value

    @field_validator("topics", "hard_topics", mode="before")
    @classmethod
    def _topics(cls, value):
        return clean_list(value)

    @model_validator(mode="after")
    def _deadline(self):
        if self.days_until_deadline is None and self.deadline_date is None:
            raise ValueError("a deadline is required: days_until_deadline or deadline_date")
        if self.deadline_date is not None:
            start = self.start_date or date.today()
            days = (self.deadline_date - start).days
            if days < 1:
                raise ValueError("deadline_date must be after the start date")
            if days > 365:
                raise ValueError("deadline_date must be within 365 days")
            self.days_until_deadline = days
        canonical = {t.casefold(): t for t in self.topics}
        self.hard_topics = [canonical[t.casefold()] for t in self.hard_topics if t.casefold() in canonical]
        return self


class TopicAllocation(BaseModel):
    topic: str
    priority: Literal["high", "medium", "low"]
    study_minutes: int
    revision_minutes: int


class PlanSession(BaseModel):
    topic: str
    minutes: int
    kind: Literal["study", "revision"]


class DayPlan(BaseModel):
    day: int
    date: date
    total_minutes: int
    sessions: list[PlanSession]


class StudyPlan(BaseModel):
    subject: str
    language: Language
    difficulty: Difficulty
    days: int
    hours_per_day: float
    total_minutes: int
    allocations: list[TopicAllocation]
    schedule: list[DayPlan]
    revision_sessions: int
    tips: list[str]

    @model_validator(mode="after")
    def _consistent(self):
        scheduled = sum(s.minutes for d in self.schedule for s in d.sessions)
        if scheduled != self.total_minutes:
            raise ValueError("scheduled minutes do not match the total available time")
        if len(self.schedule) != self.days:
            raise ValueError("schedule length does not match the number of days")
        return self


class ExplainInput(BaseModel):
    topic: str = Field(min_length=1, max_length=200)
    depth: Depth = "intermediate"
    language: Language = "en"
    step_by_step: bool = False
    include_examples: bool = True
    subject: str | None = Field(default=None, max_length=120)

    @field_validator("topic")
    @classmethod
    def _topic(cls, value: str) -> str:
        value = re.sub(r"\s+", " ", value).strip()
        if not value:
            raise ValueError("topic must not be blank")
        return value


class ExplainStep(BaseModel):
    title: str = Field(min_length=1)
    explanation: str = Field(min_length=1)


class ExplanationDraft(BaseModel):
    summary: str = Field(min_length=10)
    steps: list[ExplainStep] = Field(default_factory=list)
    examples: list[str] = Field(default_factory=list)
    key_points: list[str] = Field(min_length=1, max_length=10)
    common_mistakes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _requirements(self, info: ValidationInfo):
        context = info.context or {}
        if context.get("step_by_step") and len(self.steps) < 3:
            raise ValueError("step_by_step explanations need at least 3 steps")
        if context.get("include_examples") and not [e for e in self.examples if e.strip()]:
            raise ValueError("at least one example is required")
        return self


class Explanation(BaseModel):
    topic: str
    language: Language
    depth: Depth
    summary: str
    steps: list[ExplainStep]
    examples: list[str]
    key_points: list[str]
    common_mistakes: list[str]


class QuizInput(BaseModel):
    topics: list[str] = Field(min_length=1, max_length=10)
    num_questions: int = Field(default=5, ge=1, le=15)
    question_types: list[QuestionType] = Field(default_factory=lambda: ["mcq"], min_length=1)
    difficulty: Difficulty = "intermediate"
    language: Language = "en"
    reveal_answers: bool = False

    @field_validator("topics", mode="before")
    @classmethod
    def _topics(cls, value):
        return clean_list(value)

    @field_validator("question_types", mode="before")
    @classmethod
    def _types(cls, value):
        if isinstance(value, str):
            value = [value]
        return list(dict.fromkeys(value or ["mcq"]))


class QuizQuestion(BaseModel):
    id: int = 0
    type: QuestionType
    question: str = Field(min_length=3)
    options: list[str] = Field(default_factory=list)
    correct_answer: str = Field(min_length=1)
    explanation: str = Field(min_length=1)
    topic: str | None = None

    @model_validator(mode="after")
    def _check(self):
        if self.type == "mcq":
            options = [strip_option_prefix(o) for o in self.options if o.strip()]
            if len(options) != 4 or len({o.casefold() for o in options}) != 4:
                raise ValueError("multiple-choice questions need exactly 4 distinct options")
            letter = normalize_choice(self.correct_answer, options)
            if letter is None:
                raise ValueError("correct_answer must be one of A, B, C, D")
            self.options = options
            self.correct_answer = letter
        elif self.type == "true_false":
            value = normalize_bool(self.correct_answer)
            if value is None:
                raise ValueError("correct_answer must be True or False")
            self.options = ["True", "False"]
            self.correct_answer = value
        else:
            self.options = []
            self.correct_answer = self.correct_answer.strip()
        return self


class QuizDraft(BaseModel):
    questions: list[QuizQuestion] = Field(min_length=1, max_length=15)


class PublicQuestion(BaseModel):
    id: int
    type: QuestionType
    question: str
    options: list[str]
    topic: str | None = None


class Quiz(BaseModel):
    topics: list[str]
    difficulty: Difficulty
    language: Language
    questions: list[QuizQuestion]

    def public(self) -> list[PublicQuestion]:
        return [
            PublicQuestion(id=q.id, type=q.type, question=q.question, options=q.options, topic=q.topic)
            for q in self.questions
        ]


class EvaluateInput(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    expected_answer: str = Field(min_length=1, max_length=4000)
    student_answer: str = Field(max_length=4000)
    question_type: QuestionType = "short_answer"
    options: list[str] = Field(default_factory=list, max_length=6)
    language: Language = "en"


class GradeDraft(BaseModel):
    score: float = Field(ge=0, le=10)
    mistakes: list[str] = Field(default_factory=list, max_length=8)
    feedback: str = Field(min_length=1)
    knowledge_gaps: list[str] = Field(default_factory=list, max_length=8)

    @field_validator("score")
    @classmethod
    def _round(cls, value: float) -> float:
        return round(value * 2) / 2


class Evaluation(BaseModel):
    question: str
    student_answer: str
    expected_answer: str
    score: float = Field(ge=0, le=10)
    max_score: float = 10.0
    verdict: Verdict
    mistakes: list[str]
    feedback: str
    knowledge_gaps: list[str]
    method: Literal["exact_match", "rule_based", "llm"]
    confidence: Literal["high", "medium", "low"]


class QuestionEvaluation(BaseModel):
    question_id: int
    type: QuestionType
    question: str
    topic: str | None
    student_answer: str | None
    correct_answer: str
    score: float
    verdict: Verdict
    feedback: str
    mistakes: list[str]
    method: Literal["exact_match", "rule_based", "llm", "unanswered"]
    confidence: Literal["high", "medium", "low"]


class QuizResult(BaseModel):
    items: list[QuestionEvaluation]
    total_score: float
    max_total: float
    percent: float
    knowledge_gaps: list[str]
    weak_topics: list[str]
    summary: str


class IntentDecision(BaseModel):
    model_config = ConfigDict(extra="ignore")

    intent: Intent
    language: Language | None = None
    subject: str | None = None
    topics: list[str] = Field(default_factory=list)
    hours_per_day: float | None = None
    days_until_deadline: int | None = None
    deadline_date: str | None = None
    difficulty: Difficulty | None = None
    hard_topics: list[str] = Field(default_factory=list)
    depth: Depth | None = None
    step_by_step: bool = False
    include_examples: bool | None = None
    num_questions: int | None = None
    question_types: list[QuestionType] = Field(default_factory=list)
    reveal_answers: bool = False
    use_previous_topics: bool = False
    question: str | None = None
    expected_answer: str | None = None
    student_answer: str | None = None
    clarification_question: str | None = None

    @field_validator("topics", "hard_topics", mode="before")
    @classmethod
    def _lists(cls, value):
        return clean_list(value) if value else []

    @field_validator("question_types", mode="before")
    @classmethod
    def _qtypes(cls, value):
        if not value:
            return []
        if isinstance(value, str):
            value = [value]
        allowed = {"mcq", "true_false", "short_answer"}
        return [v for v in dict.fromkeys(value) if v in allowed]

    @field_validator("hours_per_day", mode="before")
    @classmethod
    def _hours(cls, value):
        if value in ("", None):
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    @field_validator("days_until_deadline", "num_questions", mode="before")
    @classmethod
    def _ints(cls, value):
        if value in ("", None):
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return None


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    session_id: str | None = Field(default=None, pattern=SESSION_ID_PATTERN)

    @field_validator("message")
    @classmethod
    def _message(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("message must not be blank")
        return value


class StudyPlanRequest(BaseModel):
    subject: str = Field(min_length=1, max_length=120)
    topics: list[str] = Field(min_length=1, max_length=30)
    hours_per_day: float = Field(gt=0, le=16)
    days_until_deadline: int | None = Field(default=None, ge=1, le=365)
    deadline_date: date | None = None
    difficulty: Difficulty = "intermediate"
    hard_topics: list[str] = Field(default_factory=list, max_length=30)
    language: Language = "en"
    session_id: str | None = Field(default=None, pattern=SESSION_ID_PATTERN)

    @model_validator(mode="after")
    def _deadline(self):
        if self.days_until_deadline is None and self.deadline_date is None:
            raise ValueError("provide days_until_deadline or deadline_date")
        if self.deadline_date is not None and self.deadline_date <= date.today():
            raise ValueError("deadline_date must be in the future")
        if self.deadline_date is not None and self.deadline_date > date.today() + timedelta(days=365):
            raise ValueError("deadline_date must be within 365 days")
        return self


class QuizRequest(BaseModel):
    topics: list[str] = Field(min_length=1, max_length=10)
    num_questions: int = Field(default=5, ge=1, le=15)
    question_types: list[QuestionType] = Field(default_factory=lambda: ["mcq"], min_length=1)
    difficulty: Difficulty = "intermediate"
    language: Language = "en"
    reveal_answers: bool = False
    session_id: str | None = Field(default=None, pattern=SESSION_ID_PATTERN)


class EvaluateRequest(BaseModel):
    session_id: str | None = Field(default=None, pattern=SESSION_ID_PATTERN)
    question: str | None = Field(default=None, max_length=2000)
    expected_answer: str | None = Field(default=None, max_length=4000)
    student_answer: str | None = Field(default=None, max_length=4000)
    answers: dict[int, str] | None = None
    language: Language = "en"

    @model_validator(mode="after")
    def _shape(self):
        single = self.question and self.expected_answer and self.student_answer is not None
        if self.answers:
            if self.session_id is None:
                raise ValueError("session_id is required to grade quiz answers")
            if len(self.answers) > 15:
                raise ValueError("too many answers")
        elif not single:
            raise ValueError("provide question, expected_answer and student_answer, or answers with session_id")
        return self


class AgentResponse(BaseModel):
    session_id: str
    response: str
    intent: str
    tool_used: str | None
    status: Literal["ok", "clarify", "chat", "error"]
    data: dict | None
    trace: list[str]
    steps: int


class MessageOut(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class SessionContextOut(BaseModel):
    subject: str | None = None
    topics: list[str] = Field(default_factory=list)
    has_active_quiz: bool = False
    language: str | None = None


class SessionHistory(BaseModel):
    session_id: str
    messages: list[MessageOut]
    context: SessionContextOut


class HealthResponse(BaseModel):
    status: Literal["ok"]
    llm_configured: bool
    active_sessions: int
