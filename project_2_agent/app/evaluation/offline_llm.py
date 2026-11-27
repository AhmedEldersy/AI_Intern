import json
import re

from common.errors import LLMError
from project_2_agent.app.graph.intent import heuristic_decision
from project_2_agent.app.tools.evaluator import lexical_overlap

_TASK = re.compile(r"TASK=(\w+)")
_INPUT = re.compile(r"Input:\s*(\{.*\})", re.DOTALL)


class OfflineStudyLLM:
    def __init__(self, fail_tasks=(), malformed: dict[str, int] | None = None) -> None:
        self.fail_tasks = set(fail_tasks)
        self.malformed = dict(malformed or {})
        self.calls: list[str] = []

    def complete(self, messages, *, json_mode: bool = False, temperature: float | None = None) -> str:
        task = _TASK.search(messages[0][1]).group(1)
        self.calls.append(task)
        if task in self.fail_tasks:
            raise LLMError("injected provider failure")
        if self.malformed.get(task, 0) > 0:
            self.malformed[task] -= 1
            return "this is not json"
        first_user = next(content for role, content in messages if role == "user")
        payload = json.loads(_INPUT.search(first_user).group(1))
        handler = {
            "intent_classification": self._intent,
            "topic_explanation": self._explain,
            "quiz_generation": self._quiz,
            "answer_grading": self._grade,
        }[task]
        return json.dumps(handler(payload), ensure_ascii=False)

    @staticmethod
    def _intent(payload: dict) -> dict:
        return heuristic_decision(payload["message"], {}).model_dump()

    @staticmethod
    def _explain(payload: dict) -> dict:
        topic = payload["topic"]
        steps = [
            {"title": f"Step {i}", "explanation": f"Part {i} of understanding {topic}."} for i in range(1, 4)
        ]
        return {
            "summary": f"{topic} explained at {payload['depth']} level.",
            "steps": steps if payload["step_by_step"] else [],
            "examples": [f"A simple example of {topic}."] if payload["include_examples"] else [],
            "key_points": [f"Key idea of {topic}", f"Why {topic} matters"],
            "common_mistakes": [f"Confusing {topic} with a related concept"],
        }

    @staticmethod
    def _quiz(payload: dict) -> dict:
        types = payload["question_types"]
        topics = payload["topics"]
        questions = []
        for i in range(1, payload["num_questions"] + 1):
            kind = types[(i - 1) % len(types)]
            topic = topics[(i - 1) % len(topics)]
            question = {
                "type": kind,
                "question": f"Question {i} about {topic}?",
                "options": [],
                "correct_answer": f"Key idea of {topic}",
                "explanation": f"This follows from the definition of {topic}.",
                "topic": topic,
            }
            if kind == "mcq":
                question["options"] = [f"Option {n} for question {i}" for n in "ABCD"]
                question["correct_answer"] = "ABCD"[(i - 1) % 4]
            elif kind == "true_false":
                question["options"] = ["True", "False"]
                question["correct_answer"] = "True" if i % 2 == 1 else "False"
            questions.append(question)
        return {"questions": questions}

    @staticmethod
    def _grade(payload: dict) -> dict:
        overlap = lexical_overlap(payload["reference_answer"], payload["student_answer"])
        score = round(overlap * 10 * 2) / 2
        return {
            "score": score,
            "mistakes": [] if score >= 8 else ["Some key points are missing."],
            "feedback": "Good answer." if score >= 8 else "Review the reference answer and add the missing points.",
            "knowledge_gaps": [] if score >= 8 else [payload["question"][:60]],
        }
