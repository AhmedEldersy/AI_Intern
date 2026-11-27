import json

from project_1_rag.app.evaluation.runner import load_cases, render_markdown, run


def test_case_file_covers_required_categories_and_edge_cases():
    cases = load_cases()["cases"]
    assert len(cases) >= 10
    categories = {c["category"] for c in cases}
    required = {
        "direct_factual", "multiple_chunks", "multiple_documents", "follow_up",
        "unavailable_information", "conflicting_information", "irrelevant_question", "edge_case",
    }
    assert required <= categories
    assert sum(c["category"] == "edge_case" for c in cases) >= 3
    assert {c["language"] for c in cases} == {"ar", "en"}


def test_offline_rag_evaluation_passes_all_runnable_cases():
    report = run("offline")
    failed = [r["id"] for r in report["results"] if not r["passed"]]
    assert failed == []
    assert [s["id"] for s in report["skipped"]] == ["cross_lingual_arabic_question_english_document"]
    assert report["summary"]["cases_passed"] == f"{len(report['results'])}/{len(report['results'])}"
    json.dumps(report, ensure_ascii=False)
    assert "RAG Evaluation Report" in render_markdown(report)
