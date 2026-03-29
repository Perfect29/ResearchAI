from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import Settings, get_settings


def make_text_splitter(settings: Settings | None = None) -> RecursiveCharacterTextSplitter:
    s = settings or get_settings()
    return RecursiveCharacterTextSplitter(
        chunk_size=s.chunk_size,
        chunk_overlap=s.chunk_overlap,
        length_function=len,
        add_start_index=True,
    )


def split_documents(docs: list[Document], settings: Settings | None = None) -> list[Document]:
    splitter = make_text_splitter(settings)
    chunks = splitter.split_documents(docs)
    for i, ch in enumerate(chunks):
        meta = dict(ch.metadata)
        meta["chunk_index"] = i
        fid = str(meta.get("file_id", "unknown"))
        start = meta.get("start_index", i)
        meta["chunk_id"] = f"{fid}_{start}_{i}"
        ch.metadata = meta
    return chunks
