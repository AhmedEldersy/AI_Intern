import json
import os
import threading
from pathlib import Path

from project_1_rag.app.core.schemas import DocumentRecord


class DocumentRegistry:
    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = threading.RLock()
        self._records: dict[str, DocumentRecord] = {}
        path.parent.mkdir(parents=True, exist_ok=True)
        self._load()

    def _load(self) -> None:
        if not self._path.exists():
            return
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return
        for item in raw.get("documents", []):
            record = DocumentRecord.model_validate(item)
            self._records[record.doc_id] = record

    def _save(self) -> None:
        payload = {"documents": [r.model_dump(mode="json") for r in self._records.values()]}
        tmp = self._path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self._path)

    def get(self, doc_id: str) -> DocumentRecord | None:
        with self._lock:
            return self._records.get(doc_id)

    def list(self) -> list[DocumentRecord]:
        with self._lock:
            return sorted(self._records.values(), key=lambda r: r.uploaded_at)

    def put(self, record: DocumentRecord) -> None:
        with self._lock:
            self._records[record.doc_id] = record
            self._save()

    def delete(self, doc_id: str) -> bool:
        with self._lock:
            removed = self._records.pop(doc_id, None)
            if removed is not None:
                self._save()
            return removed is not None
