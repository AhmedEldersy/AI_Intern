import json
import re

from common.llm import LLM, Message
from common.structured import generate_structured
from project_2_agent.app.core.schemas import (
    EvaluateInput,
    Evaluation,
    GradeDraft,
    QuestionEvaluation,
    QuizQuestion,
    QuizResult,
    Verdict,
)
from project_2_agent.app.tools.normalize import normalize_bool, normalize_choice

LANGUAGE_NAMES = {"ar": "Arabic", "en": "English"}
_WORD = re.compile(r"\w+", re.UNICODE)
_DIACRITICS = re.compile("[\u064b-\u065f\u0670\u0640]")

SUMMARY = {
    "en": {
        "excellent": "Excellent work. You have a strong grasp of these topics.",
        "good": "Good progress. Review the questions you missed to close the remaining gaps.",
        "weak": "There are significant gaps. Revisit the explanations below and try again.",
    },
    "ar": {
        "excellent": "عمل ممتاز. لديك فهم قوي لهذه المواضيع.",
        "good": "تقدم جيد. راجع الأسئلة التي أخطأت فيها لسد الفجوات المتبقية.",
        "weak": "هناك فجوات كبيرة. راجع الشروحات التالية وحاول مرة أخرى.",
    },
}

CORRECT_FEEDBACK = {"en": "Correct.", "ar": "إجابة صحيحة."}
WRONG_FEEDBACK = {"en": "Incorrect. The correct answer is {answer}. {explanation}", "ar": "إجابة خاطئة. الإجابة الصحيحة هي {answer}. {explanation}"}
UNANSWERED_FEEDBACK = {"en": "No answer was given. The correct answer is {answer}.", "ar": "لم تتم الإجابة. الإجابة الصحيحة هي {answer}."}


def verdict_for(score: float) -> Verdict:
    if score >= 8:
        return "correct"
    if score >= 4:
        return "partial"
    return "incorrect"


def _tokens(text: str) -> set[str]:
    return {t for t in _WORD.findall(_DIACRITICS.sub("", text.casefold())) if len(t) > 1 or t.isdigit()}


def lexical_overlap(expected: str, actual: str) -> float:
    wanted = _tokens(expected)
    if not wanted:
        return 0.0
    return len(wanted & _tokens(actual)) / len(wanted)


def _canonical_text(text: str) -> str:
    return " ".join(_WORD.findall(_DIACRITICS.sub("", text.casefold())))


def grading_system_prompt(language: str) -> str:
    return (
        "TASK=answer_grading\n"
        "You grade one student answer against a reference answer.\n"
        "Accept paraphrases that preserve the meaning. Penalise missing key points and factual errors. "
        "Do not reward length or confident tone.\n"
        "Score from 0 to 10 in steps of 0.5. List concrete mistakes and the knowledge gaps they reveal "
        "as short topic phrases. Feedback must be constructive and 1-3 sentences.\n"
        f"Write mistakes, feedback and knowledge gaps in {LANGUAGE_NAMES[language]}.\n"
        'Return only a JSON object: {"score": number, "mistakes": [string], "feedback": string, "knowledge_gaps": [string]}'
    )


class AnswerEvaluatorTool:
    name = "answer_evaluator"

    def __init__(self, llm: LLM) -> None:
        self._llm = llm

    def _deterministic(self, data: EvaluateInput) -> Evaluation | None:
        language = data.language
        student = data.student_answer.strip()
        if not student:
            return self._build(data, 0.0, ["No answer was provided."], UNANSWERED_FEEDBACK[language].format(answer=data.expected_answer), [], "rule_based", "high")
        if data.question_type == "mcq":
            expected = normalize_choice(data.expected_answer, data.options) or data.expected_answer.strip().upper()
            given = normalize_choice(student, data.options)
            if given is None:
                return None
            return self._objective(data, given == expected, "Wrong option selected.")
        if data.question_type == "true_false":
            expected = normalize_bool(data.expected_answer) or data.expected_answer.strip()
            given = normalize_bool(student)
            if given is None:
                return None
            return self._objective(data, given == expected, "The statement was judged incorrectly.")
        if _canonical_text(student) == _canonical_text(data.expected_answer):
            return self._build(data, 10.0, [], CORRECT_FEEDBACK[language], [], "exact_match", "high")
        return None

    def _objective(self, data: EvaluateInput, correct: bool, mistake: str) -> Evaluation:
        if correct:
            return self._build(data, 10.0, [], CORRECT_FEEDBACK[data.language], [], "rule_based", "high")
        feedback = WRONG_FEEDBACK[data.language].format(answer=data.expected_answer, explanation="").strip()
        return self._build(data, 0.0, [mistake], feedback, [data.question[:80]], "rule_based", "high")

    @staticmethod
    def _build(data, score, mistakes, feedback, gaps, method, confidence) -> Evaluation:
        return Evaluation(
            question=data.question,
            student_answer=data.student_answer,
            expected_answer=data.expected_answer,
            score=score,
            verdict=verdict_for(score),
            mistakes=mistakes,
            feedback=feedback,
            knowledge_gaps=gaps,
            method=method,
            confidence=confidence,
        )

    def evaluate(self, data: EvaluateInput) -> Evaluation:
        decided = self._deterministic(data)
        if decided is not None:
            return decided
        payload = {
            "question": data.question,
            "reference_answer": data.expected_answer,
            "student_answer": data.student_answer,
            "question_type": data.question_type,
        }
        messages: list[Message] = [
            ("system", grading_system_prompt(data.language)),
            ("user", "Input: " + json.dumps(payload, ensure_ascii=False)),
        ]
        draft = generate_structured(self._llm, messages, GradeDraft, repair_attempts=1, temperature=0.0)
        overlap = lexical_overlap(data.expected_answer, data.student_answer)
        disagreement = abs(draft.score / 10 - overlap)
        confidence = "medium"
        if disagreement > 0.6:
            confidence = "low"
        elif disagreement < 0.3:
            confidence = "high"
        return Evaluation(
            question=data.question,
            student_answer=data.student_answer,
            expected_answer=data.expected_answer,
            score=draft.score,
            verdict=verdict_for(draft.score),
            mistakes=draft.mistakes,
            feedback=draft.feedback.strip(),
            knowledge_gaps=draft.knowledge_gaps,
            method="llm",
            confidence=confidence,
        )

    def grade_quiz(self, questions: list[QuizQuestion], answers: dict[int, str], language: str) -> QuizResult:
        items: list[QuestionEvaluation] = []
        gaps: list[str] = []
        weak_topics: list[str] = []
        for question in questions:
            given = answers.get(question.id)
            if given is None:
                items.append(
                    QuestionEvaluation(
                        question_id=question.id,
                        type=question.type,
                        question=question.question,
                        topic=question.topic,
                        student_answer=None,
                        correct_answer=question.correct_answer,
                        score=0.0,
                        verdict="incorrect",
                        feedback=UNANSWERED_FEEDBACK[language].format(answer=question.correct_answer),
                        mistakes=["No answer was given."],
                        method="unanswered",
                        confidence="high",
                    )
                )
                weak_topics.append(question.topic or question.question[:60])
                gaps.append(question.topic or question.question[:60])
                continue
            expected = question.correct_answer
            if question.type == "mcq":
                letter_index = "ABCD".index(question.correct_answer)
                expected_text = f"{question.correct_answer}) {question.options[letter_index]}"
            else:
                expected_text = expected
            result = self.evaluate(
                EvaluateInput(
                    question=question.question,
                    expected_answer=expected if question.type != "mcq" else question.correct_answer,
                    student_answer=given,
                    question_type=question.type,
                    options=question.options,
                    language=language,
                )
            )
            feedback = result.feedback
            if result.verdict != "correct" and question.type != "short_answer":
                feedback = WRONG_FEEDBACK[language].format(answer=expected_text, explanation=question.explanation).strip()
            elif result.verdict == "correct" and question.type != "short_answer":
                feedback = f"{CORRECT_FEEDBACK[language]} {question.explanation}".strip()
            if result.verdict != "correct":
                weak_topics.append(question.topic or question.question[:60])
                gaps.extend(result.knowledge_gaps or [question.topic or question.question[:60]])
            items.append(
                QuestionEvaluation(
                    question_id=question.id,
                    type=question.type,
                    question=question.question,
                    topic=question.topic,
                    student_answer=given,
                    correct_answer=expected_text,
                    score=result.score,
                    verdict=result.verdict,
                    feedback=feedback,
                    mistakes=result.mistakes,
                    method=result.method,
                    confidence=result.confidence,
                )
            )
        max_total = 10.0 * len(items)
        total = sum(i.score for i in items)
        percent = round(100.0 * total / max_total, 1) if max_total else 0.0
        tier = "excellent" if percent >= 85 else ("good" if percent >= 55 else "weak")
        return QuizResult(
            items=items,
            total_score=total,
            max_total=max_total,
            percent=percent,
            knowledge_gaps=list(dict.fromkeys(gaps)),
            weak_topics=list(dict.fromkeys(weak_topics)),
            summary=SUMMARY[language][tier],
        )
