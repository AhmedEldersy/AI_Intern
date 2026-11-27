# Project 2 Architecture: Autonomous Study Assistant

The compiled graph below is exported from LangGraph (`docs/architecture/agent_graph.mmd`).

```mermaid
flowchart TD
    S([start]) --> UN[understand<br/>rules, LLM intent JSON, heuristic fallback]
    UN -->|study_plan| PL[planner node]
    UN -->|explain| EX[explainer node]
    UN -->|quiz| QZ[quiz node]
    UN -->|evaluate| EV[evaluator node]
    UN -->|clarify| CL[clarify node]
    UN -->|chitchat| CH[chitchat node]
    UN -->|step limit| HE[handle_error]
    PL --> VA[validate]
    EX --> VA
    QZ --> VA
    EV --> VA
    VA -->|ok or clarify| RE[respond]
    VA -->|retryable and attempts left| PL
    VA -->|retryable and attempts left| EX
    VA -->|retryable and attempts left| QZ
    VA -->|retryable and attempts left| EV
    VA -->|error| HE
    CL --> RE
    CH --> RE
    HE --> RE
    RE --> E([end])
```

## Shared state

`AgentState` is a typed dictionary persisted per `thread_id` (the session id) by a LangGraph checkpointer.

| Field | Lifetime | Purpose |
|---|---|---|
| `messages` | session, bounded | rendered conversation history |
| `study_context` | session | subject, topics, hard topics, difficulty, active quiz (with answers), weak topics |
| `decision`, `intent`, `language` | turn | routing decision |
| `tool_result`, `tool_error`, `clarification` | turn | outcome of the executed node |
| `attempts`, `step_count`, `trace` | turn | loop protection and observability |

## Tools

| Tool | Implementation | Why |
|---|---|---|
| Study planner | deterministic algorithm | exact time accounting, testable, no API cost |
| Topic explainer | Groq with schema validation | open-ended content |
| Quiz generator | Groq with schema and shape validation | open-ended content |
| Answer evaluator | rules for MCQ, true/false and exact matches, Groq for short answers | avoids model self-grading when the answer is objective |

## Loop and failure protection

- `agent_max_steps` stops runaway execution in the router; LangGraph `recursion_limit` is a second barrier.
- Only malformed model output is retried at graph level, at most `agent_max_tool_attempts` times.
- Provider outages are retried with backoff inside the LLM client, then reported as a graceful error.
