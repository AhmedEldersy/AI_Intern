import argparse
import json
import re
import shutil
import tempfile
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from common.config import ROOT, Settings, get_settings
from project_1_rag.app.core.schemas import AskResponse
from project_1_rag.app.core.service import RagService

CASES_PATH = ROOT / "evaluation" / "rag_test_cases.json"
CORPUS_DIR = ROOT / "evaluation" / "corpus"
REPORTS_DIR = ROOT / "evaluation" / "reports"

_NUMBER = re.compile(r"\d+(?:[.:]\d+)*")
_MARKER = re.compile(r"\[\d+\]")


def offline_settings() -> Settings:
    return replace(
        Settings(),
        chunk_size=400,
        chunk_overlap=60,
        top_k=4,
        min_relevance=0.12,
        relevance_margin=0.15,
    )


def build_offline_service(data_dir: Path) -> RagService:
    from project_1_rag.app.evaluation.offline import ExtractiveLLM, HashingEmbedder
    from project_1_rag.app.ingestion.registry import DocumentRegistry
    from project_1_rag.app.memory.sessions import SessionStore
    from project_1_rag.app.retrieval.vectorstore import VectorStore

    settings = offline_settings()
    return RagService(
        settings=settings,
        llm=ExtractiveLLM(),
        embedder=HashingEmbedder(),
        store=VectorStore(data_dir / "chroma"),
        registry=DocumentRegistry(data_dir / "registry.json"),
        sessions=SessionStore(settings.max_history_turns, settings.max_sessions),
        uploads_dir=data_dir / "uploads",
        embedding_model_name="hashing-embedder (offline stand-in)",
    )


def build_live_service(data_dir: Path) -> RagService:
    from common.llm import GroqLLM
    from project_1_rag.app.ingestion.registry import DocumentRegistry
    from project_1_rag.app.memory.sessions import SessionStore
    from project_1_rag.app.retrieval.embeddings import get_embedder
    from project_1_rag.app.retrieval.vectorstore import VectorStore

    settings = replace(get_settings(), chunk_size=400, chunk_overlap=60, top_k=4)
    if not settings.groq_api_key:
        raise SystemExit("GROQ_API_KEY is required for live evaluation")
    return RagService(
        settings=settings,
        llm=GroqLLM(settings),
        embedder=get_embedder(settings.embedding_model),
        store=VectorStore(data_dir / "chroma"),
        registry=DocumentRegistry(data_dir / "registry.json"),
        sessions=SessionStore(settings.max_history_turns, settings.max_sessions),
        uploads_dir=data_dir / "uploads",
    )


def load_cases() -> dict:
    return json.loads(CASES_PATH.read_text(encoding="utf-8"))


def ingest_corpus(service: RagService, names: list[str]) -> None:
    for name in names:
        result = service.ingestion.ingest_upload(name, (CORPUS_DIR / name).read_bytes())
        if result.status not in ("ingested", "duplicate"):
            raise RuntimeError(f"corpus file {name} failed to ingest: {result.detail}")


def _contains_all(text: str, needles: list[str]) -> bool:
    haystack = text.casefold()
    return all(n.casefold() in haystack for n in needles)


def evaluate_case(service: RagService, case: dict) -> dict:
    session_id = None
    for prior in case.get("preceding_questions", []):
        session_id = service.ask(prior, session_id).session_id
    retrieved = service.retrieve(case.get("retrieval_query", case["question"]), None, None)
    if case.get("preceding_questions"):
        probe = service.answerer.standalone_question(
            case["question"], service.sessions.history(session_id)
        )
        retrieved = service.retrieve(probe, None, None)
    response: AskResponse = service.ask(case["question"], session_id)

    expected_sources = set(case["expected_sources"])
    retrieved_sources = {c.filename for c in retrieved.chunks}
    retrieved_text = "\n".join(c.text for c in retrieved.chunks)
    answerable = not case["expect_abstain"]

    if answerable:
        retrieval_relevance = expected_sources <= retrieved_sources and _contains_all(
            retrieved_text, case["expected_chunk_keywords"]
        )
        relevant = sum(c.filename in expected_sources for c in retrieved.chunks)
        context_precision = relevant / len(retrieved.chunks) if retrieved.chunks else 0.0
    else:
        retrieval_relevance = len(retrieved.chunks) == 0 or response.abstained
        context_precision = None

    answer_text = _MARKER.sub("", response.answer)
    cited_sources = {c.filename for c in response.citations}
    if answerable:
        answer_correct = (not response.abstained) and _contains_all(answer_text, case["expected_answer_keywords"])
        citation_correct = (
            bool(response.citations)
            and expected_sources <= cited_sources
            and cited_sources <= retrieved_sources
        )
        full_cited_text = "\n".join(
            c.text for c in retrieved.chunks if c.filename in cited_sources
        )
        numbers_supported = all(n in full_cited_text for n in _NUMBER.findall(answer_text))
        faithful = numbers_supported and not any(
            bad.casefold() in answer_text.casefold() for bad in case.get("forbidden_in_answer", [])
        )
    else:
        answer_correct = response.abstained
        citation_correct = not response.citations
        faithful = response.abstained and not response.citations

    abstention_correct = response.abstained == case["expect_abstain"]
    conflict_correct = None
    if "expect_conflict" in case:
        conflict_correct = response.conflict == case["expect_conflict"]

    checks = [retrieval_relevance, answer_correct, faithful, citation_correct, abstention_correct]
    if conflict_correct is not None:
        checks.append(conflict_correct)
    return {
        "id": case["id"],
        "category": case["category"],
        "question": case["question"],
        "standalone_question": response.standalone_question,
        "answer": response.answer,
        "abstained": response.abstained,
        "conflict": response.conflict,
        "citations": [
            {"filename": c.filename, "page": c.page, "id": c.id, "score": c.score} for c in response.citations
        ],
        "retrieved_sources": sorted(retrieved_sources),
        "top_score": retrieved.diagnostics.top_score,
        "metrics": {
            "retrieval_relevance": retrieval_relevance,
            "context_precision": None if context_precision is None else round(context_precision, 3),
            "answer_correctness": answer_correct,
            "faithfulness": faithful,
            "citation_correctness": citation_correct,
            "abstention_correct": abstention_correct,
            "conflict_correct": conflict_correct,
        },
        "passed": all(checks),
    }


def run(mode: str) -> dict:
    spec = load_cases()
    workdir = Path(tempfile.mkdtemp(prefix=f"rag_eval_{mode}_"))
    try:
        service = build_offline_service(workdir) if mode == "offline" else build_live_service(workdir)
        ingest_corpus(service, spec["corpus"])
        results, skipped = [], []
        for case in spec["cases"]:
            if mode == "offline" and case.get("requires_semantic_embedder"):
                skipped.append({"id": case["id"], "reason": "requires the real multilingual embedding model"})
                continue
            results.append(evaluate_case(service, case))
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    metric_names = [
        "retrieval_relevance",
        "answer_correctness",
        "faithfulness",
        "citation_correctness",
        "abstention_correct",
    ]
    summary = {
        name: f"{sum(bool(r['metrics'][name]) for r in results)}/{len(results)}" for name in metric_names
    }
    summary["cases_passed"] = f"{sum(r['passed'] for r in results)}/{len(results)}"
    return {
        "mode": mode,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "summary": summary,
        "results": results,
        "skipped": skipped,
    }


def render_markdown(report: dict) -> str:
    mode = report["mode"]
    lines = [f"# RAG Evaluation Report ({mode})", "", f"Generated: {report['generated_at']}", ""]
    if mode == "offline":
        lines += [
            "Components: hashing embedder (lexical stand-in) and a deterministic extractive generator.",
            "This run validates the pipeline: ingestion, chunking, vector search, relevance gating, prompt parsing,",
            "citation mapping, abstention, conflict reporting and session memory. It does not measure the quality of",
            "multilingual-e5-small or of the Groq model. Run `--mode live` with GROQ_API_KEY for those.",
            "",
        ]
    lines += ["## Summary", "", "| Metric | Passed |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in report["summary"].items()]
    lines += ["", "## Cases", "", "| Case | Category | Retrieval | Correct | Faithful | Citations | Abstention | Result |", "|---|---|---|---|---|---|---|---|"]
    mark = lambda v: "-" if v is None else ("pass" if v else "FAIL")
    for r in report["results"]:
        m = r["metrics"]
        lines.append(
            f"| {r['id']} | {r['category']} | {mark(m['retrieval_relevance'])} | {mark(m['answer_correctness'])} | "
            f"{mark(m['faithfulness'])} | {mark(m['citation_correctness'])} | {mark(m['abstention_correct'])} | "
            f"{'PASS' if r['passed'] else 'FAIL'} |"
        )
    if report["skipped"]:
        lines += ["", "## Skipped", ""]
        lines += [f"- `{s['id']}`: {s['reason']}" for s in report["skipped"]]
    lines += ["", "## Answers", ""]
    for r in report["results"]:
        cites = ", ".join(f"{c['filename']}" + (f" p.{c['page']}" if c["page"] else "") + f" [{c['id']}]" for c in r["citations"]) or "none"
        lines += [
            f"### {r['id']}",
            f"- Question: {r['question']}",
            f"- Standalone question: {r['standalone_question']}",
            f"- Answer: {r['answer']}",
            f"- Abstained: {r['abstained']} | Conflict: {r['conflict']} | Top score: {r['top_score']}",
            f"- Citations: {cites}",
            "",
        ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["offline", "live"], default="offline")
    parser.add_argument("--output-dir", type=Path, default=REPORTS_DIR)
    args = parser.parse_args()
    report = run(args.mode)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / f"rag_eval_{args.mode}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (args.output_dir / f"rag_eval_{args.mode}.md").write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    failed = [r["id"] for r in report["results"] if not r["passed"]]
    if failed:
        print("failed cases:", ", ".join(failed))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
