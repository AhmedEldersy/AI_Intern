import json

from common.errors import MalformedOutputError
from common.llm import LLM, Message
from common.structured import generate_structured
from project_2_agent.app.core.schemas import Quiz, QuizDraft, QuizInput

LANGUAGE_NAMES = {"ar": "Arabic", "en": "English"}


def quiz_system_prompt(data: QuizInput) -> str:
    return (
        "TASK=quiz_generation\n"
        "You write exam-quality quiz questions for students.\n"
        f"Create exactly {data.num_questions} questions at {data.difficulty} difficulty.\n"
        f"Allowed question types: {', '.join(data.question_types)}.\n"
        "When several types are allowed and there are enough questions, use every type at least once.\n"
        "mcq: exactly 4 distinct options without letter prefixes; correct_answer is the letter A, B, C or D.\n"
        'true_false: options are ["True", "False"]; correct_answer is "True" or "False".\n'
        "short_answer: options is an empty list; correct_answer is a concise model answer.\n"
        "Every question needs a one or two sentence explanation of the correct answer.\n"
        "Spread questions across the topics and set the topic field for each one.\n"
        f"Write question, options, explanation and short answers in {LANGUAGE_NAMES[data.language]}, "
        'but keep letters and the words "True"/"False" in English.\n'
        "Only ask about well-established facts. Return only a JSON object: "
        '{"questions": [{"type": string, "question": string, "options": [string], '
        '"correct_answer": string, "explanation": string, "topic": string}]}'
    )


class QuizGeneratorTool:
    name = "quiz_generator"

    def __init__(self, llm: LLM) -> None:
        self._llm = llm

    def run(self, data: QuizInput) -> Quiz:
        messages: list[Message] = [
            ("system", quiz_system_prompt(data)),
            ("user", "Input: " + json.dumps(data.model_dump(), ensure_ascii=False)),
        ]
        draft = generate_structured(self._llm, messages, QuizDraft, repair_attempts=1, temperature=0.4)
        questions = draft.questions
        if len(questions) < data.num_questions:
            raise MalformedOutputError(f"expected {data.num_questions} questions, got {len(questions)}")
        questions = questions[: data.num_questions]
        disallowed = {q.type for q in questions} - set(data.question_types)
        if disallowed:
            raise MalformedOutputError(f"unexpected question types: {sorted(disallowed)}")
        if data.num_questions >= len(data.question_types):
            missing = set(data.question_types) - {q.type for q in questions}
            if missing:
                raise MalformedOutputError(f"missing requested question types: {sorted(missing)}")
        numbered = [q.model_copy(update={"id": index}) for index, q in enumerate(questions, start=1)]
        return Quiz(
            topics=data.topics,
            difficulty=data.difficulty,
            language=data.language,
            questions=numbered,
        )
