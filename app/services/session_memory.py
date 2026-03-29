from collections import defaultdict
from threading import Lock

from app.models.schemas import ChatMessage

_MAX_TURNS = 12
_lock = Lock()
_sessions: dict[str, list[ChatMessage]] = defaultdict(list)


def get_history(session_id: str) -> list[ChatMessage]:
    with _lock:
        return list(_sessions.get(session_id, []))


def append_message(session_id: str, role: str, content: str) -> None:
    with _lock:
        hist = _sessions[session_id]
        hist.append(ChatMessage(role=role, content=content))
        if len(hist) > _MAX_TURNS * 2:
            _sessions[session_id] = hist[-_MAX_TURNS * 2 :]


def format_history(session_id: str, max_chars: int = 6000) -> str:
    lines: list[str] = []
    total = 0
    for m in get_history(session_id):
        prefix = "User" if m.role == "user" else "Assistant"
        piece = f"{prefix}: {m.content}\n"
        if total + len(piece) > max_chars:
            break
        lines.append(piece.strip())
        total += len(piece)
    return "\n".join(lines)
