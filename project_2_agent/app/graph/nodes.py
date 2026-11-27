from dataclasses import dataclass

from pydantic import ValidationError

from common.config import Settings
from common.errors import LLMConfigurationError, LLMError, MalformedOutputError
from common.llm import LLM
from common.logging import get_logger
from project_2_agent.app.core.schemas import (
    EvaluateInput,
    Evaluation,
    ExplainInput,
    Explanation,
    Quiz,
    QuizInput,
    QuizResult,
    StudyPlan,
    StudyPlanInput,
)
from project_2_agent.app.graph.intent import TOOL_FOR_INTENT, decide, detect_language
from project_2_agent.app.graph.rendering import (
    render_evaluation,
    render_explanation,
    render_plan,
    render_quiz,
    render_quiz_result,
)
from project_2_agent.app.tools.base import ToolError
from project_2_agent.app.tools.evaluator import AnswerEvaluatorTool
from project_2_agent.app.tools.explainer import TopicExplainerTool
from project_2_agent.app.tools.normalize import parse_numbered_answers
from project_2_agent.app.tools.planner import StudyPlannerTool
from project_2_agent.app.tools.quiz import QuizGeneratorTool

logger = get_logger("agent.nodes")

MAX_EXPLAINED_TOPICS = 3

MENU = {
    "en": "I can build a study plan, explain a topic, generate a quiz, or evaluate your answer. "
    "Which would you like, and for which subject or topic?",
    "ar": "أقدر أعمل لك خطة مذاكرة، أو أشرح موضوع، أو أطلع لك اختبار، أو أصحح إجابتك. تحب أنهي واحد، وعلى أنهي مادة أو موضوع؟",
}
CHAT = {
    "en": "Hello! I'm your study assistant. I can create study plans, explain difficult topics, "
    "generate quizzes and grade your answers. What are you studying?",
    "ar": "أهلًا! أنا مساعد المذاكرة. أقدر أعمل خطط مذاكرة، وأشرح المواضيع الصعبة، وأطلع اختبارات، وأصحح إجاباتك. بتذاكر إيه؟",
}
ERRORS = {
    "en": {
        "llm_unavailable": "Sorry, the language model is not reachable right now, so I could not complete this request. Your study context is saved; please try again in a moment.",
        "not_configured": "The language model is not configured on the server (GROQ_API_KEY is missing), so I cannot complete this request.",
        "malformed_output": "Sorry, I could not produce a valid result for this request after retrying. Please try again or rephrase it.",
        "step_limit": "This request took too many steps and was stopped safely. Please try a simpler request.",
        "internal": "Sorry, something went wrong while handling this request. Please try again.",
    },
    "ar": {
        "llm_unavailable": "آسف، النموذج اللغوي مش متاح دلوقتي فمقدرتش أكمل الطلب. سياق مذاكرتك محفوظ، حاول تاني بعد شوية.",
        "not_configured": "النموذج اللغوي غير مضبوط على السيرفر (مفتاح GROQ_API_KEY ناقص) فمقدرش أكمل الطلب.",
        "malformed_output": "آسف، معرفتش أطلع نتيجة سليمة للطلب ده بعد إعادة المحاولة. حاول تاني أو أعد صياغة الطلب.",
        "step_limit": "الطلب ده أخد خطوات كتير واتوقف بأمان. جرب طلب أبسط.",
        "internal": "آسف، حصلت مشكلة أثناء تنفيذ الطلب. حاول تاني.",
    },
}
FIELD_LABELS = {
    "en": {
        "subject": "the subject",
        "topics": "the topics to cover",
        "hours_per_day": "how many hours per day you can study",
        "days_until_deadline": "your deadline (days left or a date)",
        "deadline_date": "your deadline date",
        "topic": "the topic",
        "question": "the question",
        "expected_answer": "the expected (reference) answer",
        "student_answer": "your answer",
        "num_questions": "the number of questions",
    },
    "ar": {
        "subject": "اسم المادة",
        "topics": "المواضيع المطلوبة",
        "hours_per_day": "عدد ساعات المذاكرة يوميًا",
        "days_until_deadline": "الموعد النهائي (عدد الأيام المتبقية أو تاريخ)",
        "deadline_date": "تاريخ الموعد النهائي",
        "topic": "الموضوع",
        "question": "السؤال",
        "expected_answer": "الإجابة النموذجية",
        "student_answer": "إجابتك",
        "num_questions": "عدد الأسئلة",
    },
}
NEED = {"en": "I need a bit more information: ", "ar": "محتاج شوية معلومات زيادة: "}
INVALID = {"en": "Please fix: ", "ar": "من فضلك صحح: "}
NO_QUIZ = {
    "en": "There is no active quiz in this session. Generate a quiz first, or send the question, the expected answer and your answer.",
    "ar": "مفيش اختبار نشط في الجلسة دي. اطلب اختبار الأول، أو ابعت السؤال والإجابة النموذجية وإجابتك.",
}
FORMAT_HELP = {
    "en": "I could not match your reply to the quiz questions. Please answer in the form: 1: B, 2: True, 3: your answer.",
    "ar": "معرفتش أربط ردك بأسئلة الاختبار. من فضلك جاوب بالشكل ده: 1: B, 2: True, 3: إجابتك.",
}

DEPTH_FOR_DIFFICULTY = {"beginner": "basic", "intermediate": "intermediate", "advanced": "advanced"}


@dataclass
class Tools:
    planner: StudyPlannerTool
    explainer: TopicExplainerTool
    quiz: QuizGeneratorTool
    evaluator: AnswerEvaluatorTool


def build_tools(llm: LLM) -> Tools:
    return Tools(
        planner=StudyPlannerTool(),
        explainer=TopicExplainerTool(llm),
        quiz=QuizGeneratorTool(llm),
        evaluator=AnswerEvaluatorTool(llm),
    )


def describe_validation_error(exc: ValidationError, language: str, extra_missing: tuple[str, ...] = ()) -> str:
    labels = FIELD_LABELS[language]
    missing: list[str] = [labels[f] for f in extra_missing]
    invalid: list[str] = []
    for error in exc.errors():
        field = str(error["loc"][0]) if error["loc"] else ""
        kind = error["type"]
        if kind in ("missing", "too_short") or (not field and "deadline is required" in error["msg"]):
            label = labels.get(field or "days_until_deadline", field)
            if label not in missing:
                missing.append(label)
        else:
            invalid.append(f"{labels.get(field, field or 'request')}: {error['msg'].removeprefix('Value error, ')}")
    parts = []
    if missing:
        parts.append(NEED[language] + "; ".join(missing) + ".")
    if invalid:
        parts.append(INVALID[language] + "; ".join(invalid) + ".")
    return " ".join(parts) or MENU[language]


def error_payload(exc: Exception) -> dict:
    if isinstance(exc, LLMConfigurationError):
        return {"kind": "not_configured", "retryable": False, "message": str(exc)}
    if isinstance(exc, (MalformedOutputError, ValidationError)):
        return {"kind": "malformed_output", "retryable": True, "message": str(exc)[:300]}
    if isinstance(exc, LLMError):
        return {"kind": "llm_unavailable", "retryable": False, "message": str(exc)[:300]}
    return {"kind": "internal", "retryable": False, "message": type(exc).__name__}


class AgentNodes:
    def __init__(self, llm: LLM, tools: Tools, settings: Settings) -> None:
        self._llm = llm
        self._tools = tools
        self._settings = settings

    @staticmethod
    def _tick(state: dict, name: str) -> dict:
        return {
            "step_count": state.get("step_count", 0) + 1,
            "trace": list(state.get("trace", [])) + [name],
        }

    def understand(self, state: dict) -> dict:
        text = state["user_input"]
        context = state.get("study_context", {}) or {}
        forced = state.get("forced")
        if forced:
            from project_2_agent.app.core.schemas import IntentDecision

            decision, source = IntentDecision.model_validate(forced), "forced"
        else:
            decision, source = decide(self._llm, text, context)
        language = decision.language or detect_language(text)
        logger.info("intent_decided", extra={"intent": decision.intent, "source": source})
        return {
            "decision": decision.model_dump(),
            "intent": decision.intent,
            "language": language,
            "tool_name": None,
            "tool_result": None,
            "tool_error": None,
            "clarification": None,
            "attempts": 0,
            "response": "",
            "status": "",
            "step_count": 1,
            "trace": [f"understand:{source}:{decision.intent}"],
        }

    def clarify(self, state: dict) -> dict:
        decision = state["decision"]
        language = state["language"]
        question = decision.get("clarification_question") or MENU[language]
        return {**self._tick(state, "clarify"), "clarification": question, "response": question, "status": "clarify"}

    def chitchat(self, state: dict) -> dict:
        return {**self._tick(state, "chitchat"), "response": CHAT[state["language"]], "status": "chat"}

    def _need_clarification(self, state: dict, name: str, message: str) -> dict:
        return {**self._tick(state, name), "clarification": message, "status": "clarify", "response": message}

    def _failure(self, state: dict, name: str, exc: Exception) -> dict:
        if isinstance(exc, ToolError):
            return self._need_clarification(state, f"{name}:infeasible", exc.message)
        payload = error_payload(exc)
        if payload["kind"] == "internal":
            logger.exception("tool_internal_error", extra={"tool": name})
        return {
            **self._tick(state, f"{name}:error:{payload['kind']}"),
            "tool_error": payload,
            "attempts": state.get("attempts", 0) + 1,
            "tool_name": name,
        }

    def _success(self, state: dict, name: str, result: dict, context: dict) -> dict:
        return {
            **self._tick(state, name),
            "tool_name": name,
            "tool_result": result,
            "tool_error": None,
            "attempts": state.get("attempts", 0) + 1,
            "study_context": context,
        }

    def planner(self, state: dict) -> dict:
        d, ctx, language = state["decision"], state.get("study_context", {}) or {}, state["language"]
        topics = d["topics"] or (ctx.get("topics", []) if d["use_previous_topics"] else [])
        raw: dict = {"language": language}
        subject = d["subject"] or ctx.get("subject")
        if subject:
            raw["subject"] = subject
        if topics:
            raw["topics"] = topics
        if d["hours_per_day"] is not None:
            raw["hours_per_day"] = d["hours_per_day"]
        if d["days_until_deadline"] is not None:
            raw["days_until_deadline"] = d["days_until_deadline"]
        if d["deadline_date"]:
            raw["deadline_date"] = d["deadline_date"]
        raw["difficulty"] = d["difficulty"] or ctx.get("difficulty") or "intermediate"
        raw["hard_topics"] = d["hard_topics"]
        try:
            data = StudyPlanInput.model_validate(raw)
        except ValidationError as exc:
            extra = () if ("days_until_deadline" in raw or "deadline_date" in raw) else ("days_until_deadline",)
            return self._need_clarification(
                state, "planner:invalid_input", describe_validation_error(exc, language, extra)
            )
        try:
            plan = self._tools.planner.run(data)
            StudyPlan.model_validate(plan.model_dump())
        except Exception as exc:
            return self._failure(state, "planner", exc)
        context = {
            "subject": data.subject,
            "topics": data.topics,
            "hard_topics": data.hard_topics,
            "difficulty": data.difficulty,
            "language": language,
            "last_plan": {"days": plan.days, "hours_per_day": plan.hours_per_day},
        }
        return self._success(state, "planner", {"kind": "study_plan", "data": plan.model_dump(mode="json")}, context)

    def explainer(self, state: dict) -> dict:
        d, ctx, language = state["decision"], state.get("study_context", {}) or {}, state["language"]
        topics = list(d["topics"])
        if not topics and d["question"]:
            topics = [d["question"]]
        if not topics and d["use_previous_topics"]:
            topics = list(ctx.get("hard_topics") or ctx.get("topics") or [])
        topics = topics[:MAX_EXPLAINED_TOPICS]
        if not topics:
            return self._need_clarification(
                state, "explainer:invalid_input", NEED[language] + FIELD_LABELS[language]["topic"] + "."
            )
        difficulty = ctx.get("difficulty")
        depth = d["depth"] or DEPTH_FOR_DIFFICULTY.get(difficulty or "", "intermediate")
        explanations, failed, last_error = [], [], None
        for topic in topics:
            try:
                data = ExplainInput(
                    topic=topic,
                    depth=depth,
                    language=language,
                    step_by_step=d["step_by_step"],
                    include_examples=True if d["include_examples"] is None else d["include_examples"],
                    subject=ctx.get("subject"),
                )
                explanations.append(self._tools.explainer.run(data).model_dump(mode="json"))
            except ValidationError as exc:
                return self._need_clarification(state, "explainer:invalid_input", describe_validation_error(exc, language))
            except Exception as exc:
                failed.append(topic)
                last_error = exc
        if not explanations:
            return self._failure(state, "explainer", last_error)
        result = {"kind": "explanations", "data": {"explanations": explanations, "failed_topics": failed}}
        return self._success(state, "explainer", result, {"last_explained": topics, "language": language})

    def quiz(self, state: dict) -> dict:
        d, ctx, language = state["decision"], state.get("study_context", {}) or {}, state["language"]
        topics = list(d["topics"])
        if not topics and d["use_previous_topics"]:
            topics = list(ctx.get("weak_topics") or ctx.get("topics") or [])
        if not topics:
            return self._need_clarification(
                state, "quiz:invalid_input", NEED[language] + FIELD_LABELS[language]["topics"] + "."
            )
        raw = {
            "topics": topics[:10],
            "num_questions": d["num_questions"] or 5,
            "question_types": d["question_types"] or ["mcq"],
            "difficulty": d["difficulty"] or ctx.get("difficulty") or "intermediate",
            "language": language,
            "reveal_answers": d["reveal_answers"],
        }
        try:
            data = QuizInput.model_validate(raw)
        except ValidationError as exc:
            return self._need_clarification(state, "quiz:invalid_input", describe_validation_error(exc, language))
        try:
            quiz = self._tools.quiz.run(data)
        except Exception as exc:
            return self._failure(state, "quiz", exc)
        payload = quiz.model_dump(mode="json") if data.reveal_answers else {
            "topics": quiz.topics,
            "difficulty": quiz.difficulty,
            "language": quiz.language,
            "questions": [q.model_dump(mode="json") for q in quiz.public()],
        }
        result = {"kind": "quiz", "reveal": data.reveal_answers, "data": payload}
        context = {"active_quiz": quiz.model_dump(mode="json"), "quiz_topics": quiz.topics, "language": language}
        return self._success(state, "quiz", result, context)

    def evaluator(self, state: dict) -> dict:
        d, ctx, language = state["decision"], state.get("study_context", {}) or {}, state["language"]
        has_single = d["question"] and d["expected_answer"] and d["student_answer"] is not None
        active = ctx.get("active_quiz")
        if active and not has_single:
            quiz = Quiz.model_validate(active)
            text = d["student_answer"] or state["user_input"]
            answers = parse_numbered_answers(text, len(quiz.questions))
            if not answers:
                return self._need_clarification(state, "evaluator:invalid_input", FORMAT_HELP[language])
            try:
                result = self._tools.evaluator.grade_quiz(quiz.questions, answers, language)
            except Exception as exc:
                return self._failure(state, "evaluator", exc)
            context = {
                "active_quiz": None,
                "weak_topics": result.weak_topics,
                "last_score_percent": result.percent,
                "language": language,
            }
            return self._success(state, "evaluator", {"kind": "quiz_result", "data": result.model_dump(mode="json")}, context)
        if not has_single:
            if not (d["question"] or d["expected_answer"] or d["student_answer"]):
                return self._need_clarification(state, "evaluator:invalid_input", NO_QUIZ[language])
            raw = {"question": d["question"], "expected_answer": d["expected_answer"], "student_answer": d["student_answer"]}
            missing = [FIELD_LABELS[language][k] for k, v in raw.items() if v is None]
            return self._need_clarification(state, "evaluator:invalid_input", NEED[language] + "; ".join(missing) + ".")
        try:
            data = EvaluateInput(
                question=d["question"],
                expected_answer=d["expected_answer"],
                student_answer=d["student_answer"],
                language=language,
            )
        except ValidationError as exc:
            return self._need_clarification(state, "evaluator:invalid_input", describe_validation_error(exc, language))
        try:
            evaluation = self._tools.evaluator.evaluate(data)
        except Exception as exc:
            return self._failure(state, "evaluator", exc)
        context = {"weak_topics": evaluation.knowledge_gaps, "language": language} if evaluation.knowledge_gaps else {"language": language}
        return self._success(state, "evaluator", {"kind": "evaluation", "data": evaluation.model_dump(mode="json")}, context)

    def validate(self, state: dict) -> dict:
        update = self._tick(state, "validate")
        if state.get("clarification"):
            return {**update, "status": "clarify"}
        error = state.get("tool_error")
        if error:
            can_retry = (
                error.get("retryable")
                and state.get("attempts", 0) < self._settings.agent_max_tool_attempts
                and state.get("step_count", 0) + 2 < self._settings.agent_max_steps
            )
            return {**update, "status": "retry" if can_retry else "error"}
        result = state.get("tool_result")
        try:
            if not result:
                raise ValueError("tool returned no result")
            kind, data = result["kind"], result["data"]
            if kind == "study_plan":
                StudyPlan.model_validate(data)
            elif kind == "explanations":
                for item in data["explanations"]:
                    Explanation.model_validate(item)
            elif kind == "quiz":
                if not data["questions"]:
                    raise ValueError("quiz has no questions")
            elif kind == "evaluation":
                Evaluation.model_validate(data)
            elif kind == "quiz_result":
                QuizResult.model_validate(data)
            else:
                raise ValueError(f"unknown result kind {kind}")
        except (ValueError, KeyError, ValidationError) as exc:
            return {
                **update,
                "status": "error",
                "tool_error": {"kind": "malformed_output", "retryable": False, "message": str(exc)[:300]},
            }
        return {**update, "status": "ok"}

    def handle_error(self, state: dict) -> dict:
        error = state.get("tool_error") or {"kind": "step_limit" if state.get("step_count", 0) >= self._settings.agent_max_steps else "internal"}
        language = state["language"]
        message = ERRORS[language].get(error["kind"], ERRORS[language]["internal"])
        return {**self._tick(state, "handle_error"), "tool_error": error, "response": message, "status": "error"}

    def respond(self, state: dict) -> dict:
        update = self._tick(state, "respond")
        language = state["language"]
        response = state.get("response", "")
        if state.get("status") == "ok":
            result = state["tool_result"]
            kind, data = result["kind"], result["data"]
            if kind == "study_plan":
                response = render_plan(StudyPlan.model_validate(data))
            elif kind == "explanations":
                blocks = [render_explanation(Explanation.model_validate(e)) for e in data["explanations"]]
                if data["failed_topics"]:
                    from project_2_agent.app.graph.rendering import L

                    blocks.append(L[language]["failed_topics"].format(topics=", ".join(data["failed_topics"])))
                response = "\n\n".join(blocks)
            elif kind == "quiz":
                quiz_data = state["study_context"]["active_quiz"]
                response = render_quiz(Quiz.model_validate(quiz_data), result["reveal"])
            elif kind == "evaluation":
                response = render_evaluation(Evaluation.model_validate(data), language)
            elif kind == "quiz_result":
                response = render_quiz_result(QuizResult.model_validate(data), language)
        return {
            **update,
            "response": response,
            "messages": [
                {"role": "user", "content": state["user_input"]},
                {"role": "assistant", "content": response},
            ],
        }


def route_after_understand(max_steps: int):
    def route(state: dict) -> str:
        if state.get("step_count", 0) >= max_steps:
            return "handle_error"
        return TOOL_FOR_INTENT[state["intent"]]

    return route


def route_after_validate(max_steps: int):
    def route(state: dict) -> str:
        status = state.get("status")
        if state.get("step_count", 0) >= max_steps and status != "ok" and status != "clarify":
            return "handle_error"
        if status == "retry":
            return TOOL_FOR_INTENT[state["intent"]]
        if status == "error":
            return "handle_error"
        return "respond"

    return route
