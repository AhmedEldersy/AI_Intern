import json

from common.llm import LLM, Message
from common.structured import generate_structured
from project_2_agent.app.core.schemas import ExplainInput, Explanation, ExplanationDraft

LANGUAGE_NAMES = {"ar": "Arabic", "en": "English"}

DEPTH_RULES = {
    "basic": "Use simple everyday words, avoid jargon, and rely on an analogy.",
    "intermediate": "Assume basic background knowledge and define technical terms briefly.",
    "advanced": "Be precise and technical, mention edge cases, trade-offs and formal definitions.",
}


def explainer_system_prompt(data: ExplainInput) -> str:
    return (
        "TASK=topic_explanation\n"
        "You are a patient, accurate tutor. Explain the requested topic to a student.\n"
        f"Write every text field in {LANGUAGE_NAMES[data.language]}.\n"
        f"Depth: {data.depth}. {DEPTH_RULES[data.depth]}\n"
        "If step_by_step is true, give at least 3 ordered steps; otherwise steps may be empty.\n"
        "If include_examples is true, give at least one concrete example.\n"
        "Do not invent facts. Keep every field concise.\n"
        "Return only a JSON object: "
        '{"summary": string, "steps": [{"title": string, "explanation": string}], '
        '"examples": [string], "key_points": [string], "common_mistakes": [string]}'
    )


class TopicExplainerTool:
    name = "topic_explainer"

    def __init__(self, llm: LLM) -> None:
        self._llm = llm

    def run(self, data: ExplainInput) -> Explanation:
        messages: list[Message] = [
            ("system", explainer_system_prompt(data)),
            ("user", "Input: " + json.dumps(data.model_dump(), ensure_ascii=False)),
        ]
        draft = generate_structured(
            self._llm,
            messages,
            ExplanationDraft,
            repair_attempts=1,
            temperature=0.2,
            context={"step_by_step": data.step_by_step, "include_examples": data.include_examples},
        )
        return Explanation(
            topic=data.topic,
            language=data.language,
            depth=data.depth,
            summary=draft.summary.strip(),
            steps=draft.steps if data.step_by_step else [],
            examples=[e.strip() for e in draft.examples if e.strip()] if data.include_examples else [],
            key_points=[k.strip() for k in draft.key_points if k.strip()],
            common_mistakes=[m.strip() for m in draft.common_mistakes if m.strip()],
        )
