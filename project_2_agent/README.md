# Project 2: Autonomous AI Study Assistant

A LangGraph agent with four tools: study planner, topic explainer, quiz generator and answer evaluator. It classifies the request, validates inputs, executes the chosen tool, validates the result, retries only malformed output, and answers in the student's language.

```bash
pip install -r project_2_agent/requirements.txt
cp .env.example .env
uvicorn project_2_agent.app.main:app --port 8002
```

Run all commands from the repository root. Key behaviours: dynamic routing, clarification for missing or invalid inputs, multi-step context (plan topics feed explanations and quizzes), interactive quizzes whose answers stay server side, rule-based grading for objective questions, step limits and bounded retries, session isolation through LangGraph thread ids. Endpoints and examples are in the root `README.md`; the design is in `docs/architecture/agent_architecture.md`.

Tests: `pytest project_2_agent/tests`. Evaluation: `python -m project_2_agent.app.evaluation.runner --mode offline|live`.
