# AI Tools Disclosure

This repository was designed, implemented, tested and documented with the assistance of Claude (Anthropic), working directly in a sandboxed workspace through an agentic session.

## What the AI did

- Proposed the architecture, wrote the Python code, tests, evaluation harness, corpus and documentation.
- Ran the test suite and the offline evaluations, and fixed the defects they exposed (for example the multi-document retrieval margin and mixed-language detection).
- Produced the reports under `evaluation/reports` from real runs.

## What the AI could not do

- It had no Groq API key and no access to the Hugging Face hub, so live model behaviour was never observed. See `docs/limitations.md`.

## What the author must still do

- Review every module and be able to explain it.
- Run `pytest` and both `--mode live` evaluations with a real key.
- Calibrate the retrieval thresholds on real documents.

Using AI assistance for this assessment is disclosed here in full. The generated code has no hidden dependencies on AI services other than the Groq API used by the application at run time.
