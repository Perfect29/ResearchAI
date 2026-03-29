import json
from datetime import datetime, timezone

from app.core.config import get_settings


def log_interaction(
    question: str,
    retrieved_context: str,
    answer: str,
    mode: str,
    extra: dict | None = None,
) -> None:
    settings = get_settings()
    path = settings.logs_dir / "qa_log.jsonl"
    row = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "question": question,
        "retrieved_context": retrieved_context,
        "answer": answer,
    }
    if extra:
        row["extra"] = extra
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
