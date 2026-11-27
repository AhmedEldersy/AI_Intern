# Project 1 Architecture: Multi-Document RAG

```mermaid
flowchart LR
    U[Client] -->|POST /documents| API[FastAPI routes]
    API --> V[Validation<br/>type, size, magic bytes,<br/>filename sanitising]
    V --> H[SHA-256 content hash<br/>duplicate check]
    H --> L[Loader<br/>pypdf / TXT decoding]
    L --> C[Cleaner and<br/>RecursiveCharacterTextSplitter]
    C --> E1[E5 embedder<br/>passage: prefix, normalised]
    E1 --> DB[(ChromaDB<br/>cosine, persistent)]
    H --> R[(Registry JSON<br/>status and metadata)]

    U -->|POST /ask| API2[FastAPI routes]
    API2 --> M[Session memory<br/>bounded, per session id]
    M --> Q[Question condensing<br/>only for follow-ups]
    Q --> E2[E5 embedder<br/>query: prefix]
    E2 --> DB
    DB --> F[Relevance gate<br/>min score, per-document margin,<br/>global margin, top-k]
    F -->|no chunks| A1[Abstain without calling the LLM]
    F -->|chunks| G[Groq LLM<br/>JSON answer contract]
    G --> P[Post-processing<br/>citation id validation,<br/>ungrounded answer blocked]
    P --> O[Answer, citations,<br/>diagnostics]
```

## Module map

| Package | Responsibility |
|---|---|
| `app/api` | HTTP routes and dependency injection |
| `app/core` | Pydantic schemas, errors, `RagService` orchestration |
| `app/ingestion` | Validation, loading, cleaning, chunking, registry, ingestion service |
| `app/retrieval` | Embedder, ChromaDB wrapper, retriever with relevance filtering |
| `app/generation` | Prompts, language detection, answer parsing and citation checks |
| `app/memory` | Per-session bounded conversation store |
| `app/evaluation` | Offline stand-ins, metrics and report runner |

## Data flow guarantees

- A document is identified by the SHA-256 of its bytes, so the same content is never ingested twice.
- Chunk ids are `sha1(doc_id + text)`, so identical chunks inside a document collapse and re-ingestion replaces rather than duplicates.
- Page numbers travel from the PDF loader through the chunk metadata into ChromaDB and back into citations.
- The model can only cite block numbers that exist in the prompt. Unknown ids are removed, and an answer with no valid citation is converted into an abstention.
