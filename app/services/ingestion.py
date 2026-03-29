import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import UploadFile

from app.core.config import get_settings
from app.deps import get_chroma_store
from app.models.schemas import DocumentInfo, IngestResponse
from app.rag.chunking import split_documents
from app.rag.vector_store import add_documents_to_store
from app.utils.loaders import load_file_documents


def _manifest_path() -> Path:
    return get_settings().uploads_dir / "manifest.json"


def read_manifest() -> list[DocumentInfo]:
    path = _manifest_path()
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    return [DocumentInfo.model_validate(x) for x in raw]


def _write_manifest(entries: list[DocumentInfo]) -> None:
    path = _manifest_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump([e.model_dump() for e in entries], f, indent=2)


def list_documents() -> list[DocumentInfo]:
    return sorted(read_manifest(), key=lambda x: x.ingested_at, reverse=True)


async def ingest_upload(file: UploadFile) -> IngestResponse:
    settings = get_settings()
    if not file.filename:
        raise ValueError("Missing filename")

    suffix = Path(file.filename).suffix.lower()
    if suffix not in (".pdf", ".txt", ".text", ".md", ".markdown"):
        raise ValueError("Only .pdf, .txt, and .md files are supported.")

    file_id = uuid.uuid4().hex
    safe_name = Path(file.filename).name
    stored = settings.uploads_dir / f"{file_id}_{safe_name}"
    content = await file.read()
    stored.write_bytes(content)

    docs = load_file_documents(stored, file_id=file_id, file_name=safe_name)
    chunks = split_documents(docs, settings)
    chroma = get_chroma_store()
    add_documents_to_store(chroma, chunks)

    now = datetime.now(timezone.utc).isoformat()
    entries = read_manifest()
    try:
        rel_stored = str(stored.relative_to(settings.project_root))
    except ValueError:
        rel_stored = str(stored)
    entries.append(
        DocumentInfo(
            file_id=file_id,
            file_name=safe_name,
            stored_path=rel_stored,
            ingested_at=now,
            chunk_count=len(chunks),
        )
    )
    _write_manifest(entries)

    return IngestResponse(
        file_id=file_id,
        file_name=safe_name,
        chunks_indexed=len(chunks),
        message="Ingested successfully.",
    )
