# Known Limitations

## Verification status

- The live Groq path and the real `intfloat/multilingual-e5-small` model were **not executed** in the build environment: it had no `GROQ_API_KEY` and no access to the Hugging Face hub. Five tests that need them are skipped and listed in `evaluation/reports/test_report.md`.
- Offline evaluation uses a hashing embedder and deterministic stand-in generators. It proves the pipeline logic. It does **not** measure retrieval quality of E5 or answer quality of the Groq model. Run `--mode live` to obtain those numbers.
- The default `MIN_RELEVANCE=0.80` and `RELEVANCE_MARGIN=0.08` are starting values for E5 and must be calibrated on your own documents with the `/retrieve` endpoint.

## RAG

- Scanned PDFs without a text layer are rejected (no OCR).
- Tables and multi-column layouts may be extracted in a poor reading order by pypdf.
- Upload parsing is synchronous; large batches block a worker. Starlette buffers the multipart body before the size check, so a reverse proxy limit is also needed in production.
- Conflict detection is reported by the model; there is no independent verification.
- Document and chunk identity is content based. Editing one word creates a new document.
- Sessions are in memory, per process, and expire after one hour.

## Agent

- Plan quality is rule based: topic difficulty is only known through the `hard_topics` the student names.
- Explanation and quiz content comes from the model and is not fact checked against a source. The quiz generator is prompted to ask about well-established facts only.
- Short-answer grading depends on the model; the confidence label is a heuristic, not a probability.
- Arabic quiz answers are parsed with letters (A to D, or أ ب ج د) and true/false words in both languages. Free-form replies such as "the second option" are not understood.
- State is in memory (`InMemorySaver`) and lost on restart.
- The offline intent classifier is rule based and English-centric; the live path uses the LLM.

## Both

- No authentication or rate limiting on the HTTP API.
- Session ids act as capabilities; anyone who knows an id can use that session.
