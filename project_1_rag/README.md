# Project 1: Multi-Document RAG

Upload PDF and TXT files, ask questions in Arabic or English, and receive answers grounded in the retrieved text with citations (filename, page, excerpt, chunk id). The system abstains when the documents do not contain the answer.

```bash
pip install -r project_1_rag/requirements.txt
cp .env.example .env
uvicorn project_1_rag.app.main:app --port 8001
```

Run all commands from the repository root. Data (uploads, ChromaDB, registry) is stored in `project_1_rag/data` or in `RAG_DATA_DIR`.

Key behaviours: SHA-256 duplicate detection, filename sanitising, size and type validation, per-file status in the upload response, persistent registry, relevance gating with diagnostics, session-scoped bounded memory, citation validation. Endpoints, examples and results are documented in the root `README.md`; the design is in `docs/architecture/rag_architecture.md`.

Tests: `pytest project_1_rag/tests`. Evaluation: `python -m project_1_rag.app.evaluation.runner --mode offline|live`.
