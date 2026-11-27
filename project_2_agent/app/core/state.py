from typing import Annotated, Any, TypedDict


def make_state_schema(max_messages: int, max_chars: int):
    def append_messages(left: list[dict], right: list[dict]) -> list[dict]:
        merged = list(left or []) + [
            {"role": m["role"], "content": str(m["content"])[:max_chars]} for m in (right or [])
        ]
        return merged[-max_messages:]

    def merge_context(left: dict, right: dict) -> dict:
        merged = {**(left or {}), **(right or {})}
        return {k: v for k, v in merged.items() if v is not None}

    class AgentState(TypedDict, total=False):
        session_id: str
        messages: Annotated[list[dict], append_messages]
        study_context: Annotated[dict[str, Any], merge_context]
        user_input: str
        forced: dict | None
        decision: dict | None
        intent: str
        language: str
        tool_name: str | None
        tool_result: dict | None
        tool_error: dict | None
        clarification: str | None
        attempts: int
        step_count: int
        response: str
        status: str
        trace: list[str]

    return AgentState
