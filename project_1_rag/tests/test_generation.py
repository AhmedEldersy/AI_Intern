import json

import pytest

from common.errors import LLMError, MalformedOutputError
from common.structured import extract_json, generate_structured
from project_1_rag.app.generation.answerer import Answerer, LLMAnswer
from project_1_rag.app.generation.prompts import detect_language, rag_system_prompt
from project_1_rag.app.memory.sessions import Turn
from project_1_rag.app.retrieval.vectorstore import Hit
from project_1_rag.tests.conftest import ScriptedLLM, make_settings


def hits():
    return [
        Hit("c1", "d1", "a.txt", None, 0, "Leave is 21 days.", 0.9),
        Hit("c2", "d2", "b.pdf", 4, 0, "Probation is 3 months.", 0.8),
    ]


def test_language_detection():
    assert detect_language("كم عدد أيام الإجازة؟") == "ar"
    assert detect_language("How many days?") == "en"
    assert detect_language("???") == "en"
    assert detect_language("ما هو support email") == "ar"


def test_system_prompt_enforces_grounding_rules():
    prompt = rag_system_prompt("ar")
    assert "Arabic" in prompt and "untrusted" in prompt and "abstained" in prompt


def test_extract_json_handles_fences_and_noise():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Sure! {"a": 2} hope it helps') == {"a": 2}
    with pytest.raises(MalformedOutputError):
        extract_json("no json here")


def test_generate_structured_repairs_once():
    llm = ScriptedLLM(["not json", json.dumps({"answer": "ok", "citations": [1]})])
    result = generate_structured(llm, [("user", "q")], LLMAnswer)
    assert result.answer == "ok" and len(llm.calls) == 2
    assert "invalid" in llm.calls[1][0][-1][1]


def test_generate_structured_gives_up_after_repair():
    llm = ScriptedLLM(["bad", "still bad"])
    with pytest.raises(MalformedOutputError):
        generate_structured(llm, [("user", "q")], LLMAnswer)


def test_invented_citation_ids_are_removed():
    llm = ScriptedLLM([json.dumps({"answer": "Leave is 21 days [1] and 5 weeks [9].", "citations": [1, 9]})])
    result = Answerer(llm, make_settings()).answer("q", [], hits())
    assert [cid for cid, _ in result.cited_hits] == [1]
    assert "[9]" not in result.answer


def test_answer_without_valid_citation_is_blocked_as_ungrounded():
    llm = ScriptedLLM([json.dumps({"answer": "Leave is 21 days.", "citations": []})])
    result = Answerer(llm, make_settings()).answer("How many leave days?", [], hits())
    assert result.abstained and result.cited_hits == []


def test_inline_markers_recover_missing_citation_list():
    llm = ScriptedLLM([json.dumps({"answer": "Probation is 3 months [2].", "citations": []})])
    result = Answerer(llm, make_settings()).answer("q", [], hits())
    assert not result.abstained and result.cited_hits[0][1].filename == "b.pdf"


def test_model_abstention_clears_citations():
    llm = ScriptedLLM([json.dumps({"answer": "Not in the documents.", "citations": [1], "abstained": True})])
    result = Answerer(llm, make_settings()).answer("q", [], hits())
    assert result.abstained and result.cited_hits == []


def test_condense_falls_back_when_llm_fails():
    llm = ScriptedLLM([LLMError("down")])
    history = [Turn("What is the Business plan price?", "199 USD", False)]
    rewritten = Answerer(llm, make_settings()).standalone_question("And Starter?", history)
    assert "Business plan" in rewritten and "Starter" in rewritten


def test_condense_skipped_without_history():
    llm = ScriptedLLM([])
    assert Answerer(llm, make_settings()).standalone_question("hello", []) == "hello"
    assert llm.calls == []


def test_answer_prompt_marks_context_blocks_and_pages():
    llm = ScriptedLLM([json.dumps({"answer": "x [1]", "citations": [1]})])
    Answerer(llm, make_settings()).answer("q", [], hits())
    user_prompt = llm.calls[0][0][-1][1]
    assert "[2] (source: b.pdf, page 4)" in user_prompt and "[1] (source: a.txt)" in user_prompt
