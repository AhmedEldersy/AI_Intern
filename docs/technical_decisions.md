# Technical Decision Log

## D1. ChromaDB used directly, with embeddings computed outside it

**Decision.** The vector store wraps `chromadb.PersistentClient` and always receives precomputed vectors.

**Why.** Chroma's default embedding function would silently ignore the E5 `passage:` and `query:` prefixes. Computing vectors ourselves keeps the prefix logic in one tested place and lets tests use a lightweight embedder.

**Trade-off.** One more thin wrapper to maintain compared with a LangChain vector-store adapter.

## D2. Per-document relative margin in retrieval

**Decision.** A chunk is kept if it passes an absolute `MIN_RELEVANCE`, stays within `RELEVANCE_MARGIN` of the best chunk of its own document, and within three margins of the global best.

**Why.** A single global margin discarded the second document in multi-document questions, because a compound question scores one document much lower than the other. This was found by the offline evaluation (the multi-document case failed) and fixed.

**Trade-off.** Marginally relevant documents can enter the context; the prompt and the abstention rule absorb that noise. E5 similarity is compressed in a narrow range, so both thresholds must be tuned on real data.

## D3. The model returns JSON with block ids, and the server validates every citation

**Decision.** The answer contract is `{answer, citations, abstained, conflict}`. The server maps ids to real chunks, removes ids that do not exist and downgrades an answer without a valid citation to an abstention.

**Why.** Citations produced by free text can be invented. Id-based citations make fabrication detectable.

**Trade-off.** An answer that is correct but forgot to cite is rejected. This favours precision over recall.

## D4. Retrieval gate before generation

**Decision.** If no chunk survives filtering, the system abstains without calling the LLM.

**Why.** It prevents the most common hallucination path (forcing the model to answer from irrelevant context), saves latency and cost.

**Trade-off.** If the threshold is too strict, answerable questions are refused.

## D5. Deterministic study planner and rule-first grading

**Decision.** The planner is plain Python. Multiple-choice and true/false answers are graded by rules. Only short answers use the LLM, and the result is compared with a lexical overlap signal to set a confidence label.

**Why.** Time arithmetic and objective grading must be exact and reproducible. A model grading its own quiz is the weakest form of evaluation.

**Trade-off.** Less flexible than asking a model to improvise a plan.

## D6. LangGraph with a generic validate node and a bounded retry edge

**Decision.** Every tool node returns to one `validate` node that re-validates the output model and decides between respond, retry and error. Retries apply only to malformed output.

**Why.** One place for result checking and loop control. Retrying provider outages at graph level would multiply the retries already done by the client.

**Trade-off.** One additional node per turn.

## D7. In-memory sessions and checkpointer

**Decision.** RAG sessions use a bounded in-process store (LRU and TTL). The agent uses LangGraph `InMemorySaver`, with a session registry that evicts old threads.

**Why.** No infrastructure for an assessment, simple isolation by key.

**Trade-off.** State is lost on restart and is not shared across workers. Production would use SqliteSaver or PostgresSaver and Redis.

## D8. Quiz answers live server-side

**Decision.** The active quiz with answers is stored in the session context. API responses and history never contain answers unless `reveal_answers` is requested.

**Why.** An interactive quiz cannot be fair if the client can read the key. Prompt injection cannot leak what the response layer never holds.
