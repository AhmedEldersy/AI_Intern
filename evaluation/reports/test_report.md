# Test Report

Generated: 2026-11-27T22:54:35+00:00

Command: `pytest` from the repository root. Offline tests need no network and no API key.

| Suite | Passed | Failed | Skipped |
|---|---|---|---|
| project_1_rag | 84 | 0 | 2 |
| project_2_agent | 91 | 0 | 3 |
| **total** | **175** | **0** | **5** |

## Tests that could not be run

- `project_1_rag.tests.test_e2e_live::test_real_embedder_and_groq_answer_with_citation`: requires GROQ_API_KEY and RUN_E2E=1 with the embedding model available
- `project_1_rag.tests.test_live_groq::test_groq_returns_valid_structured_answer`: GROQ_API_KEY is not set
- `project_2_agent.tests.test_live_groq::test_live_explain_routes_and_returns_structured_output`: GROQ_API_KEY is not set
- `project_2_agent.tests.test_live_groq::test_live_quiz_then_grade`: GROQ_API_KEY is not set
- `project_2_agent.tests.test_live_groq::test_live_ambiguous_request_asks_for_clarification`: GROQ_API_KEY is not set
