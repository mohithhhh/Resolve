"""Chat model factory."""

from functools import lru_cache

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel

from resolve.config import get_settings


@lru_cache
def get_chat_model() -> BaseChatModel:
    """Return the configured chat model, e.g. `anthropic:claude-sonnet-5-5`."""
    settings = get_settings()
    return init_chat_model(settings.llm_model, temperature=settings.llm_temperature)
