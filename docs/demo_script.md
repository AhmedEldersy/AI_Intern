# Demo Script

Prepare once:

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Put a real key in `.env` (`GROQ_API_KEY=...`). The first RAG upload downloads the embedding model.

## Part 1: RAG (about 6 minutes)

```bash
uvicorn project_1_rag.app.main:app --port 8001
```

Open http://localhost:8001/docs.

1. `POST /documents` with `evaluation/corpus/handbook_en.txt`, `support_ar.txt`, `remote_policy_2023.txt` and `remote_policy_2025.txt`. Point out the per-file results.
2. Upload `handbook_en.txt` again: `duplicate`. Upload an empty file and a `.exe`: `rejected`.
3. `GET /documents` and `GET /stats`.
4. `POST /ask` with "How many days of annual leave do employees get?". Show the answer, the citation (filename, excerpt, chunk id) and `diagnostics`.
5. Re-use the returned `session_id` and ask "And after 10 years?" to show follow-up resolution (`standalone_question`).
6. Ask in Arabic: "ما هي ساعات عمل الدعم الفني؟".
7. Ask "How many days per week may employees work remotely?" and show `conflict: true` with both sources.
8. Ask "What is the CEO's yearly bonus?" and show the abstention with no citations.
9. `POST /retrieve` to show scores and dropped chunks.
10. `DELETE /sessions/{id}`, then `DELETE /documents/{id}`.

## Part 2: Study assistant (about 6 minutes)

```bash
uvicorn project_2_agent.app.main:app --port 8002
```

Open http://localhost:8002/docs and use `POST /chat`, keeping the `session_id`.

1. "help me study": clarification question, no tool.
2. "Make me a study plan for Biology. Topics: cells, genetics, ecology. I have 2 hours per day for 10 days.": show the schedule and the trace.
3. "Explain the difficult topics from this plan": explainer runs for the plan topics.
4. "Quiz me on photosynthesis with 3 questions: multiple choice and true/false": answers are hidden.
5. Reply "1: A, 2: True, 3: C": graded result with score, feedback and knowledge gaps.
6. "Make a study plan for Math. Topics: algebra. I can study 30 hours per day for 5 days.": validation message.
7. Stop the network or set a wrong key, ask for a quiz: graceful error, then fix it and show recovery.
8. `GET /sessions/{id}/history`: show that no answers are exposed.

## Part 3: Tests and evaluation (2 minutes)

```bash
pytest
python -m project_1_rag.app.evaluation.runner --mode live
python -m project_2_agent.app.evaluation.runner --mode live
```
