# Agent Evaluation Report (offline)

Generated: 2026-11-27T22:54:36+00:00

Components: rule-based intent classifier and deterministic stand-in tool generators.
This run validates graph routing, state, validation, retries, error handling and rendering.
It does not measure Groq model quality; run `--mode live` with GROQ_API_KEY for that.

## Summary

| Metric | Passed |
|---|---|
| intent_recognition | 13/13 |
| tool_selection | 13/13 |
| status_and_error_handling | 13/13 |
| output_content | 13/13 |
| state_checks | 4/4 |
| workflows_completed | 9/9 |

## Scenarios

| Scenario | Category | Turns | Result |
|---|---|---|---|
| tool_selection_explain | successful_tool_selection | 1 | PASS |
| tool_selection_plan_arabic | successful_tool_selection | 1 | PASS |
| plan_then_explain | multi_step_workflow | 2 | PASS |
| quiz_answer_evaluate | multi_step_workflow | 2 | PASS |
| plan_then_quiz | multi_step_workflow | 2 | PASS |
| ambiguous_request | ambiguous_request | 1 | PASS |
| invalid_input_is_clarified | input_validation | 1 | PASS |
| provider_failure_is_graceful | tool_failure | 2 | PASS |
| malformed_output_is_retried | tool_failure | 1 | PASS |

## Details

### tool_selection_explain
A direct explanation request is routed to the explainer with the step-by-step flag.

- Message: `Explain recursion step by step`
  - intent=explain tool=explainer status=ok steps=4
  - trace: understand:llm:explain > explainer > validate > respond
  - result: PASS

### tool_selection_plan_arabic
An Arabic study plan request is routed to the planner and answered in Arabic.

- Message: `اعمل لي خطة مذاكرة لمادة الفيزياء. المواضيع: الحركة, الطاقة. عندي 2 ساعات يوميا لمدة 7 ايام`
  - intent=study_plan tool=planner status=ok steps=4
  - trace: understand:llm:study_plan > planner > validate > respond
  - result: PASS

### plan_then_explain
Study plan followed by an explanation of the topics from that plan.

- Message: `Make me a study plan for Biology. Topics: cells, genetics, ecology. I have 2 hours per day for 10 days.`
  - intent=study_plan tool=planner status=ok steps=4
  - trace: understand:llm:study_plan > planner > validate > respond
  - result: PASS
- Message: `Explain the difficult topics from this plan`
  - intent=explain tool=explainer status=ok steps=4
  - trace: understand:llm:explain > explainer > validate > respond
  - result: PASS

### quiz_answer_evaluate
Quiz generation hides answers, the student replies, and the evaluator grades deterministically.

- Message: `Quiz me on photosynthesis with 3 questions: multiple choice and true/false`
  - intent=quiz tool=quiz status=ok steps=4
  - trace: understand:llm:quiz > quiz > validate > respond
  - result: PASS
- Message: `1: A, 2: True, 3: C`
  - intent=evaluate tool=evaluator status=ok steps=4
  - trace: understand:rule:evaluate > evaluator > validate > respond
  - result: PASS

### plan_then_quiz
A quiz is generated from the topics of the previous study plan.

- Message: `Make me a study plan for Chemistry. Topics: acids, bases. I have 3 hours per day for 5 days.`
  - intent=study_plan tool=planner status=ok steps=4
  - trace: understand:llm:study_plan > planner > validate > respond
  - result: PASS
- Message: `Give me a quiz on these topics`
  - intent=quiz tool=quiz status=ok steps=4
  - trace: understand:llm:quiz > quiz > validate > respond
  - result: PASS

### ambiguous_request
A vague request is answered with a clarification and no tool is executed.

- Message: `help me study`
  - intent=clarify tool=None status=clarify steps=3
  - trace: understand:llm:clarify > clarify > respond
  - result: PASS

### invalid_input_is_clarified
An impossible number of study hours is rejected by validation and the student is asked to fix it.

- Message: `Make a study plan for Math. Topics: algebra, calculus. I can study 30 hours per day for 5 days.`
  - intent=study_plan tool=None status=clarify steps=4
  - trace: understand:llm:study_plan > planner:invalid_input > validate > respond
  - result: PASS

### provider_failure_is_graceful
The quiz generator fails because the provider is down; the agent apologises and keeps working for other tools.

- Message: `Generate a quiz on algebra`
  - intent=quiz tool=None status=error steps=5
  - trace: understand:llm:quiz > quiz:error:llm_unavailable > validate > handle_error > respond
  - result: PASS
- Message: `Explain algebra`
  - intent=explain tool=explainer status=ok steps=4
  - trace: understand:llm:explain > explainer > validate > respond
  - result: PASS

### malformed_output_is_retried
The model returns invalid JSON twice; the graph retries the tool node and succeeds.

- Message: `Create a quiz about geometry`
  - intent=quiz tool=quiz status=ok steps=6
  - trace: understand:llm:quiz > quiz:error:malformed_output > validate > quiz > validate > respond
  - result: PASS
