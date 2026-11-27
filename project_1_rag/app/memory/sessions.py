import threading
import time
import uuid
from collections import OrderedDict, deque
from dataclasses import dataclass


@dataclass(frozen=True)
class Turn:
    question: str
    answer: str
    abstained: bool


class SessionStore:
    def __init__(self, max_turns: int, max_sessions: int, ttl_seconds: float = 3600.0) -> None:
        self._max_turns = max(1, max_turns)
        self._max_sessions = max(1, max_sessions)
        self._ttl = ttl_seconds
        self._lock = threading.Lock()
        self._sessions: OrderedDict[str, tuple[float, deque[Turn]]] = OrderedDict()

    @staticmethod
    def new_id() -> str:
        return uuid.uuid4().hex

    def _expire(self, now: float) -> None:
        stale = [sid for sid, (touched, _) in self._sessions.items() if now - touched > self._ttl]
        for sid in stale:
            del self._sessions[sid]

    def history(self, session_id: str) -> list[Turn]:
        with self._lock:
            self._expire(time.monotonic())
            entry = self._sessions.get(session_id)
            return list(entry[1]) if entry else []

    def exists(self, session_id: str) -> bool:
        with self._lock:
            self._expire(time.monotonic())
            return session_id in self._sessions

    def append(self, session_id: str, turn: Turn) -> None:
        with self._lock:
            now = time.monotonic()
            self._expire(now)
            entry = self._sessions.get(session_id)
            turns = entry[1] if entry else deque(maxlen=self._max_turns)
            turns.append(turn)
            self._sessions[session_id] = (now, turns)
            self._sessions.move_to_end(session_id)
            while len(self._sessions) > self._max_sessions:
                self._sessions.popitem(last=False)

    def clear(self, session_id: str) -> bool:
        with self._lock:
            return self._sessions.pop(session_id, None) is not None

    def count(self) -> int:
        with self._lock:
            self._expire(time.monotonic())
            return len(self._sessions)
