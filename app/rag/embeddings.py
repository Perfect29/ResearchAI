from abc import ABC, abstractmethod
from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings

from app.core.config import Settings, get_settings


class EmbeddingsProvider(ABC):
    """Pluggable embeddings: implement `build` and register in EmbeddingsFactory."""

    @abstractmethod
    def build(self, settings: Settings) -> Embeddings:
        pass


class OpenAIEmbeddingsProvider(EmbeddingsProvider):
    def build(self, settings: Settings) -> Embeddings:
        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required for OpenAI embeddings.")
        return OpenAIEmbeddings(
            api_key=settings.openai_api_key,
            model=settings.openai_embedding_model,
        )


class EmbeddingsFactory:
    _registry: dict[str, type[EmbeddingsProvider]] = {
        "openai": OpenAIEmbeddingsProvider,
    }

    @classmethod
    def register(cls, name: str, provider: type[EmbeddingsProvider]) -> None:
        cls._registry[name] = provider

    @classmethod
    def create(cls, name: str, settings: Settings) -> Embeddings:
        key = name.lower().strip()
        if key not in cls._registry:
            raise ValueError(f"Unknown embeddings provider: {name}. Known: {list(cls._registry)}")
        return cls._registry[key]().build(settings)


def get_embeddings(settings: Settings | None = None, provider: str = "openai") -> Embeddings:
    s = settings or get_settings()
    return EmbeddingsFactory.create(provider, s)
