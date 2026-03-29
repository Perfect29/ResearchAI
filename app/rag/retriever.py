from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStoreRetriever

from app.core.config import Settings, get_settings


def get_retriever(
    chroma: Chroma,
    top_k: int | None = None,
    file_id: str | None = None,
    settings: Settings | None = None,
) -> VectorStoreRetriever:
    s = settings or get_settings()
    k = top_k if top_k is not None else s.retriever_top_k
    search_kwargs: dict = {"k": k}
    if file_id:
        search_kwargs["filter"] = {"file_id": file_id}
    return chroma.as_retriever(search_kwargs=search_kwargs)


def similarity_search_with_scores(
    chroma: Chroma,
    query: str,
    k: int,
    file_id: str | None = None,
) -> list[tuple[Document, float]]:
    kwargs: dict = {"k": k}
    if file_id:
        kwargs["filter"] = {"file_id": file_id}
    return chroma.similarity_search_with_score(query, **kwargs)
