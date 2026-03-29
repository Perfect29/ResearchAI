from functools import lru_cache

from langchain_community.vectorstores import Chroma

from app.core.config import get_settings
from app.rag.embeddings import get_embeddings
from app.rag.llm import get_chat_llm
from app.rag.vector_store import get_chroma


@lru_cache
def get_embeddings_cached():
    return get_embeddings()


@lru_cache
def get_chroma_store() -> Chroma:
    return get_chroma(get_embeddings_cached())


def get_llm():
    return get_chat_llm()
