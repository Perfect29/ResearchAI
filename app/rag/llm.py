from abc import ABC, abstractmethod
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI

from app.core.config import Settings, get_settings


class LLMProvider(ABC):
    """Pluggable chat LLM: implement `build` and register in LLMFactory."""

    @abstractmethod
    def build(self, settings: Settings) -> BaseChatModel:
        pass


class OpenAIChatProvider(LLMProvider):
    def build(self, settings: Settings) -> BaseChatModel:
        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required for OpenAI chat models.")
        return ChatOpenAI(
            api_key=settings.openai_api_key,
            model=settings.openai_chat_model,
            temperature=0.2,
        )


class LLMFactory:
    _registry: dict[str, type[LLMProvider]] = {
        "openai": OpenAIChatProvider,
    }

    @classmethod
    def register(cls, name: str, provider: type[LLMProvider]) -> None:
        cls._registry[name] = provider

    @classmethod
    def create(cls, name: str, settings: Settings) -> BaseChatModel:
        key = name.lower().strip()
        if key not in cls._registry:
            raise ValueError(f"Unknown LLM provider: {name}. Known: {list(cls._registry)}")
        return cls._registry[key]().build(settings)


def get_chat_llm(settings: Settings | None = None, provider: str = "openai") -> BaseChatModel:
    s = settings or get_settings()
    return LLMFactory.create(provider, s)
