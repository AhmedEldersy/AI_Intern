import io
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from project_1_rag.app.core.errors import DocumentLoadError

_INVISIBLE = re.compile("[\u200b\u200c\u200d\u200e\u200f\u202a-\u202e\ufeff]")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


@dataclass(frozen=True)
class Page:
    number: int | None
    text: str


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = _INVISIBLE.sub("", text)
    text = _CONTROL.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = re.sub(r"[ \t\u00a0]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def decode_text(data: bytes) -> str:
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16")
    for encoding in ("utf-8-sig", "cp1256"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise DocumentLoadError("could not decode text file")


def _load_txt(path: Path) -> list[Page]:
    text = clean_text(decode_text(path.read_bytes()))
    if not text:
        raise DocumentLoadError("document contains no text")
    return [Page(number=None, text=text)]


def _load_pdf(path: Path) -> list[Page]:
    from pypdf import PdfReader
    from pypdf.errors import PyPdfError

    try:
        reader = PdfReader(io.BytesIO(path.read_bytes()))
        if reader.is_encrypted:
            try:
                unlocked = reader.decrypt("")
            except Exception as exc:
                raise DocumentLoadError("PDF is password protected") from exc
            if not unlocked:
                raise DocumentLoadError("PDF is password protected")
        pages: list[Page] = []
        for index, page in enumerate(reader.pages, start=1):
            try:
                text = clean_text(page.extract_text() or "")
            except Exception:
                text = ""
            if text:
                pages.append(Page(number=index, text=text))
    except DocumentLoadError:
        raise
    except (PyPdfError, ValueError, KeyError, TypeError, OSError, RecursionError) as exc:
        raise DocumentLoadError("PDF is corrupted or unreadable") from exc
    if not pages:
        raise DocumentLoadError("PDF has no extractable text (it may be scanned images)")
    return pages


def load_document(path: Path, file_type: str) -> list[Page]:
    if file_type == "pdf":
        return _load_pdf(path)
    if file_type == "txt":
        return _load_txt(path)
    raise DocumentLoadError(f"unsupported file type: {file_type}")
