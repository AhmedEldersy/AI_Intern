import hashlib
import re
from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from project_1_rag.app.ingestion.loader import Page

SEPARATORS = ["\n\n", "\n", ". ", "؟ ", "! ", "? ", "، ", ", ", " ", ""]

_ALNUM = re.compile(r"\w", re.UNICODE)


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    filename: str
    page: int | None
    index: int
    text: str


def build_splitter(chunk_size: int, chunk_overlap: int) -> RecursiveCharacterTextSplitter:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size")
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=SEPARATORS,
        length_function=len,
    )


def chunk_id_for(doc_id: str, text: str) -> str:
    return hashlib.sha1(f"{doc_id}:{text}".encode("utf-8")).hexdigest()[:32]


def split_pages(
    pages: list[Page],
    doc_id: str,
    filename: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[Chunk]:
    splitter = build_splitter(chunk_size, chunk_overlap)
    chunks: list[Chunk] = []
    seen: set[str] = set()
    for page in pages:
        for piece in splitter.split_text(page.text):
            text = piece.strip()
            if len(_ALNUM.findall(text)) < 3:
                continue
            chunk_id = chunk_id_for(doc_id, text)
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    filename=filename,
                    page=page.number,
                    index=len(chunks),
                    text=text,
                )
            )
    return chunks
