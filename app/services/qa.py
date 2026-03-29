from langchain_core.documents import Document

from app.core.config import Settings, get_settings
from app.deps import get_chroma_store
from app.models.schemas import Citation, RetrievedChunk
from app.rag.retriever import similarity_search_with_scores


def docs_to_retrieved_chunks(pairs: list[tuple[Document, float]]) -> list[RetrievedChunk]:
    out: list[RetrievedChunk] = []
    for doc, score in pairs:
        page = doc.metadata.get("page")
        page_display: int | None = None
        if page is not None:
            try:
                page_display = int(page) + 1
            except (TypeError, ValueError):
                page_display = None
        out.append(
            RetrievedChunk(
                file_name=str(doc.metadata.get("file_name", "unknown")),
                file_id=doc.metadata.get("file_id"),
                page=page_display,
                chunk_id=doc.metadata.get("chunk_id"),
                score=float(score) if score is not None else None,
                text=doc.page_content,
            )
        )
    return out


def build_citations_from_docs(docs: list[Document], excerpt_len: int = 220) -> list[Citation]:
    cites: list[Citation] = []
    for d in docs:
        page = d.metadata.get("page")
        page_display: int | None = None
        if page is not None:
            try:
                page_display = int(page) + 1
            except (TypeError, ValueError):
                page_display = None
        excerpt = d.page_content.strip().replace("\n", " ")
        if len(excerpt) > excerpt_len:
            excerpt = excerpt[: excerpt_len - 1] + "…"
        cites.append(
            Citation(
                file_name=str(d.metadata.get("file_name", "unknown")),
                page=page_display,
                chunk_id=str(d.metadata.get("chunk_id")) if d.metadata.get("chunk_id") else None,
                excerpt=excerpt,
            )
        )
    return cites


def _context_blob(docs: list[Document]) -> str:
    parts: list[str] = []
    for d in docs:
        parts.append(d.page_content.strip())
    return "\n\n".join(parts)


def retrieve_for_question(
    question: str,
    top_k: int | None = None,
    file_id: str | None = None,
    settings: Settings | None = None,
) -> tuple[list[Document], list[tuple[Document, float]]]:
    s = settings or get_settings()
    k = top_k if top_k is not None else s.retriever_top_k
    chroma = get_chroma_store()
    pairs = similarity_search_with_scores(chroma, question, k=k, file_id=file_id)
    docs = [p[0] for p in pairs]
    return docs, pairs


def retrieve_for_compare(
    question: str,
    file_id_a: str,
    file_id_b: str,
    top_k: int | None = None,
    settings: Settings | None = None,
) -> tuple[list[Document], list[tuple[Document, float]]]:
    s = settings or get_settings()
    k = top_k if top_k is not None else s.retriever_top_k
    half = max(1, k // 2)
    chroma = get_chroma_store()
    pa = similarity_search_with_scores(chroma, question, k=half, file_id=file_id_a)
    pb = similarity_search_with_scores(chroma, question, k=half, file_id=file_id_b)
    merged_pairs = pa + pb
    docs = [p[0] for p in merged_pairs]
    return docs, merged_pairs


def retrieve_broad(file_id: str | None, settings: Settings | None = None) -> tuple[list[Document], list[tuple[Document, float]]]:
    """Retrieval tuned for summarization / notes when there is no specific question."""
    probe = (
        "abstract introduction methodology results discussion conclusion "
        "definitions key concepts main arguments summary"
    )
    s = settings or get_settings()
    k = max(s.retriever_top_k, 8)
    return retrieve_for_question(probe, top_k=k, file_id=file_id, settings=s)
