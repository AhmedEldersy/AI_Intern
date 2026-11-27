# GenAI Engineering Assessment

Two independent applications in one repository:

| Project | What it is | Run |
|---|---|---|
| `project_1_rag` | Multi-document RAG: upload PDF and TXT files, ask questions in Arabic or English, get grounded answers with citations | `uvicorn project_1_rag.app.main:app --port 8001` |
| `project_2_agent` | Autonomous study assistant: a LangGraph agent that routes to a planner, explainer, quiz generator and answer evaluator | `uvicorn project_2_agent.app.main:app --port 8002` |

Shared code (`common/`) holds configuration, structured logging, the Groq client with timeouts and retries, and structured-output parsing.

## Status in one paragraph

All code, tests and offline evaluations were run: **175 tests pass, 0 fail, 5 skipped** (the skipped ones need a real `GROQ_API_KEY` and the real embedding model, which were not available where this was built). Offline evaluation passes 11/11 RAG cases and 9/9 agent scenarios, but it uses deterministic stand-ins for the embedder and the model, so it validates the pipeline logic and not the live model quality. Commands to run the live evaluation are below. Details: `evaluation/reports/test_report.md` and `docs/limitations.md`.

## Problem statements

1. **Intelligent Multi-Document Retrieval and QA.** Ingest several PDF and TXT documents, retrieve the relevant passages and answer only from them, with citations, follow-up support, abstention when the answer is missing, and conflict reporting.
2. **Autonomous AI Study Assistant.** Understand a student's request, choose the right tool dynamically, execute it, and support multi-step workflows, clarification and graceful failure.

## Architecture

Diagrams: `docs/architecture/rag_architecture.md`, `docs/architecture/agent_architecture.md`, and the exported LangGraph graph `docs/architecture/agent_graph.mmd`.

```
GenAI-Engineering-Assessment/
├── common/                  config, logging, Groq client, structured output helper
├── project_1_rag/app/       api, core, ingestion, retrieval, generation, memory, evaluation
├── project_2_agent/app/     api, core, tools, graph, evaluation
├── evaluation/              rag_test_cases.json, agent_scenarios.json, corpus/, reports/
├── docs/                    architecture, decisions, reasoning, limitations, demo, AI disclosure
├── scripts/make_test_report.py
├── pytest.ini, conftest.py, requirements.txt, .env.example
```

## Technologies and why

| Technology | Reason |
|---|---|
| FastAPI and Pydantic | typed request and response schemas, automatic Swagger at `/docs`, validation at the boundary |
| LangChain (`langchain-core`, `langchain-groq`, `langchain-text-splitters`) | Groq chat client and `RecursiveCharacterTextSplitter`; only the parts used are installed |
| LangGraph | explicit state, conditional routing, retry edges and checkpointing for the agent |
| Groq API | fast hosted inference; model configurable through `GROQ_MODEL` |
| ChromaDB (persistent, cosine) | embedded vector store with metadata filters, no extra service |
| `intfloat/multilingual-e5-small` via sentence-transformers | small multilingual model for Arabic and English; `passage:` and `query:` prefixes and normalised vectors are applied in one place |
| pypdf | pure-Python PDF text extraction with page numbers |
| pytest | offline unit and integration tests with mocked providers |
| python-dotenv | configuration from `.env` without hard-coded secrets |

## Installation

Python 3.11 or newer (developed on 3.12).

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Each project also has its own `requirements.txt` if you only want one of them.

## Environment

Edit `.env` and set the key. No key is stored in the repository.

```
GROQ_API_KEY=your_api_key_here
```

Optional variables (defaults in `common/config.py`): `GROQ_MODEL`, `LLM_TIMEOUT_SECONDS`, `LLM_MAX_RETRIES`, `LLM_TEMPERATURE`, `EMBEDDING_MODEL`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `TOP_K`, `MIN_RELEVANCE`, `RELEVANCE_MARGIN`, `MAX_UPLOAD_MB`, `MAX_FILES_PER_REQUEST`, `MAX_HISTORY_TURNS`, `MAX_SESSIONS`, `RAG_DATA_DIR`, `AGENT_MAX_STEPS`, `AGENT_MAX_TOOL_ATTEMPTS`, `LOG_LEVEL`.

The first RAG ingestion downloads the embedding model from the Hugging Face hub, so it needs network access once.

## Running

```bash
uvicorn project_1_rag.app.main:app --port 8001
uvicorn project_2_agent.app.main:app --port 8002
```

Swagger: http://localhost:8001/docs and http://localhost:8002/docs. Both apps start without a key; endpoints that need the model return a clear 503 (RAG) or a graceful `error` status (agent).

## API: Project 1 (RAG)

| Method and path | Purpose | Success |
|---|---|---|
| `GET /health` | liveness, whether a key is configured | 200 |
| `POST /documents` | upload one or more PDF or TXT files (multipart field `files`) | 201 if any ingested, 200 if only duplicates, 422 if all rejected or failed |
| `GET /documents` | list documents with status, pages, chunks | 200 |
| `GET /documents/{doc_id}` | one document | 200, 404 |
| `DELETE /documents/{doc_id}` | delete document, chunks and stored file | 204, 404 |
| `POST /documents/{doc_id}/reprocess` | rebuild chunks from the stored file | 200, 404 |
| `POST /ask` | grounded answer with citations | 200, 502, 503 |
| `POST /retrieve` | retrieved chunks and diagnostics only | 200 |
| `GET /sessions/{id}` | conversation history | 200, 404 |
| `DELETE /sessions/{id}` | clear conversation | 204, 404 |
| `GET /stats` | ingestion and index statistics | 200 |

```bash
curl -F "files=@evaluation/corpus/handbook_en.txt" http://localhost:8001/documents

curl -X POST http://localhost:8001/ask -H "content-type: application/json" \
  -d '{"question": "How many days of annual leave do employees get?"}'
```

Example response (produced by the offline stand-ins to show the shape; some fields trimmed):

```json
{
  "session_id": "1a2e65467b7944b3adb2abdba5d398a6",
  "answer": "Employees receive 21 working days of annual leave per year. [1] After 10 years of service, annual leave increases to 30 working days. [1]",
  "abstained": false,
  "conflict": false,
  "language": "en",
  "standalone_question": "How many days of annual leave do employees get?",
  "citations": [
    {
      "id": 1,
      "doc_id": "71f033540476d9b0326ad3eae3b6efe8",
      "filename": "handbook_en.txt",
      "page": null,
      "chunk_id": "1230e3023aa08bda704980ba62bd8c87",
      "score": 0.6124,
      "excerpt": "Section 2. Annual Leave Employees receive 21 working days of annual leave per year. After …"
    }
  ],
  "diagnostics": {"top_k": 4, "candidates": 3, "kept": 1, "min_relevance": 0.12, "top_score": 0.6124, "dropped": []},
  "latency_ms": 3
}
```

An unanswerable question returns `"abstained": true` and `"citations": []`. PDF citations carry `page`.

## API: Project 2 (Study assistant)

| Method and path | Purpose | Notes |
|---|---|---|
| `GET /health` | liveness | |
| `POST /chat` | natural-language entry point, routed by the graph | always 200; look at `status` (`ok`, `clarify`, `chat`, `error`) |
| `POST /study-plan` | run the planner directly | 422 for invalid or infeasible input |
| `POST /quiz` | generate a quiz; answers hidden unless `reveal_answers` | 502 if the provider fails |
| `POST /evaluate` | grade one answer, or quiz answers with `session_id` and `answers` | 422 if nothing to grade |
| `GET /sessions/{id}/history` | messages and non-sensitive context | 404 for unknown session |
| `DELETE /sessions/{id}` | clear the session | 204, 404 |

```bash
curl -X POST http://localhost:8002/chat -H "content-type: application/json" \
  -d '{"message": "Make me a study plan for Biology. Topics: cells, genetics, ecology. I have 2 hours per day for 10 days."}'

curl -X POST http://localhost:8002/study-plan -H "content-type: application/json" \
  -d '{"subject":"Math","topics":["algebra","calculus"],"hours_per_day":2,"days_until_deadline":5,"hard_topics":["calculus"]}'
```

`AgentResponse` fields: `session_id`, `response` (rendered text), `intent`, `tool_used`, `status`, `data` (structured result), `trace` (executed nodes), `steps`.

## Testing

```bash
pytest                                  
python scripts/make_test_report.py      
```

Tests are separated by marker: `offline` (default, no network or key), `groq` (needs `GROQ_API_KEY`), `e2e` (needs the key, the embedding model and `RUN_E2E=1`). Skipping is automatic and reported.

Latest result: **175 passed, 0 failed, 5 skipped** (project_1_rag 84 passed, 2 skipped; project_2_agent 91 passed, 3 skipped). The skipped tests are the live Groq tests and the end-to-end test.

## Evaluation

```bash
python -m project_1_rag.app.evaluation.runner --mode offline
python -m project_2_agent.app.evaluation.runner --mode offline
python -m project_1_rag.app.evaluation.runner --mode live
python -m project_2_agent.app.evaluation.runner --mode live
```

Reports are written to `evaluation/reports/`. Offline results (stand-ins, so they check pipeline logic only):

| Suite | Result |
|---|---|
| RAG, 12 cases (11 run offline, 1 needs the real multilingual embedder) | retrieval relevance 11/11, answer correctness 11/11, faithfulness 11/11, citation correctness 11/11, abstention 11/11 |
| Agent, 9 scenarios, 13 turns | intent 13/13, tool selection 13/13, status and error handling 13/13, content 13/13, state 4/4, workflows 9/9 |

RAG cases cover direct facts, multi-chunk, multi-document, Arabic and English, follow-up, unavailable information, conflicting information, an irrelevant question and three edge cases (punctuation-only question, prompt injection inside a document, mixed Arabic and English question). Agent scenarios cover tool selection, multi-step workflows, ambiguity, input validation, provider failure and malformed-output retry.

## Known limitations

See `docs/limitations.md`. Most important: live model quality and the real E5 model were not measured here; thresholds need calibration; sessions and agent state are in memory.

## More documents

`docs/technical_decisions.md`, `docs/mandatory_reasoning.md`, `docs/limitations.md`, `docs/demo_script.md`, `docs/ai_tools_disclosure.md`, `evaluation/reports/`.
