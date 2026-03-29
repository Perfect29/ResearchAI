from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    openai_api_key: str = Field(default="", validation_alias="OPENAI_API_KEY")
    openai_chat_model: str = Field(default="gpt-4o-mini", validation_alias="OPENAI_CHAT_MODEL")
    openai_embedding_model: str = Field(
        default="text-embedding-3-small",
        validation_alias="OPENAI_EMBEDDING_MODEL",
    )

    chunk_size: int = Field(default=1000, validation_alias="CHUNK_SIZE")
    chunk_overlap: int = Field(default=150, validation_alias="CHUNK_OVERLAP")
    retriever_top_k: int = Field(default=5, validation_alias="RETRIEVER_TOP_K")

    project_root: Path = Field(default_factory=lambda: Path(__file__).resolve().parents[2])
    uploads_dir: Path = Field(default_factory=lambda: Path(__file__).resolve().parents[2] / "data" / "uploads")
    vectorstore_dir: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parents[2] / "data" / "vectorstore"
    )
    logs_dir: Path = Field(default_factory=lambda: Path(__file__).resolve().parents[2] / "data" / "logs")

    chroma_collection_name: str = Field(default="research_copilot", validation_alias="CHROMA_COLLECTION_NAME")

    api_host: str = Field(default="0.0.0.0", validation_alias="API_HOST")
    api_port: int = Field(default=8000, validation_alias="API_PORT")


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    s.uploads_dir.mkdir(parents=True, exist_ok=True)
    s.vectorstore_dir.mkdir(parents=True, exist_ok=True)
    s.logs_dir.mkdir(parents=True, exist_ok=True)
    return s
