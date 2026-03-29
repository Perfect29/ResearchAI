from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.core.config import Settings, get_settings


def get_chroma(
    embeddings: Embeddings,
    settings: Settings | None = None,
) -> Chroma:
    s = settings or get_settings()
    return Chroma(
        collection_name=s.chroma_collection_name,
        embedding_function=embeddings,
        persist_directory=str(s.vectorstore_dir),
    )


def add_documents_to_store(
    chroma: Chroma,
    documents: list[Document],
) -> list[str]:
    if not documents:
        return []
    return chroma.add_documents(documents)
