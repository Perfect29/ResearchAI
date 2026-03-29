from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document


def load_file_documents(path: Path, file_id: str, file_name: str) -> list[Document]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        loader = PyPDFLoader(str(path))
        docs = loader.load()
        for d in docs:
            d.metadata["file_id"] = file_id
            d.metadata["file_name"] = file_name
            d.metadata["source"] = str(path)
        return docs
    if suffix in (".txt", ".text"):
        loader = TextLoader(str(path), encoding="utf-8")
        docs = loader.load()
        for d in docs:
            d.metadata["file_id"] = file_id
            d.metadata["file_name"] = file_name
            d.metadata["source"] = str(path)
            d.metadata["page"] = 0
        return docs
    if suffix in (".md", ".markdown"):
        loader = TextLoader(str(path), encoding="utf-8")
        docs = loader.load()
        for d in docs:
            d.metadata["file_id"] = file_id
            d.metadata["file_name"] = file_name
            d.metadata["source"] = str(path)
            d.metadata["page"] = 0
        return docs
    raise ValueError(f"Unsupported file type: {suffix}. Use .pdf, .txt, or .md.")
