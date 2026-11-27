import re
from pathlib import PurePosixPath, PureWindowsPath

from project_1_rag.app.core.errors import UploadRejected

ALLOWED_EXTENSIONS = {".pdf": "pdf", ".txt": "txt"}

_UNSAFE = re.compile(r"[^\w.\- \u0600-\u06FF]", re.UNICODE)


def sanitize_filename(name: str | None) -> str:
    raw = (name or "").replace("\x00", "")
    base = PureWindowsPath(PurePosixPath(raw).name).name
    cleaned = _UNSAFE.sub("_", base).strip(" .")
    if not cleaned:
        return "document"
    if len(cleaned) > 120:
        stem, dot, ext = cleaned.rpartition(".")
        cleaned = (stem[: 115 - len(ext)] + dot + ext) if dot else cleaned[:120]
    return cleaned


def detect_file_type(filename: str, data: bytes) -> str:
    suffix = PurePosixPath(filename.lower()).suffix
    file_type = ALLOWED_EXTENSIONS.get(suffix)
    if file_type is None:
        raise UploadRejected("unsupported_type", "only .pdf and .txt files are supported")
    if file_type == "pdf" and b"%PDF-" not in data[:1024]:
        raise UploadRejected("invalid_pdf", "file content is not a valid PDF")
    if file_type == "txt":
        has_bom = data.startswith((b"\xff\xfe", b"\xfe\xff"))
        if not has_bom and b"\x00" in data[:8192]:
            raise UploadRejected("binary_content", "file appears to contain binary data")
    return file_type


def validate_payload(filename: str, data: bytes, max_bytes: int) -> str:
    if not data or not data.strip():
        raise UploadRejected("empty_file", "file is empty")
    if len(data) > max_bytes:
        raise UploadRejected("file_too_large", f"file exceeds the {max_bytes // (1024 * 1024)} MB limit")
    return detect_file_type(filename, data)
