"""Tracing setup.

- Langfuse: production traces, cost and user feedback. Attached as a LangChain callback.
- LangSmith: development tracing. Turned on by the `LANGSMITH_TRACING` and
  `LANGSMITH_API_KEY` environment variables; LangChain picks them up on its own.
"""

import logging
import os
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler

from resolve.config import get_settings

logger = logging.getLogger(__name__)


def langfuse_callbacks() -> list[BaseCallbackHandler]:
    """Return the Langfuse callback handler when Langfuse keys are configured."""
    if not get_settings().langfuse_enabled:
        return []
    from langfuse.langchain import CallbackHandler

    return [CallbackHandler()]


def run_config(thread_id: str, user_id: str | None = None) -> dict[str, Any]:
    """Build the LangGraph run config for one conversation turn."""
    metadata: dict[str, Any] = {"langfuse_session_id": thread_id}
    if user_id:
        metadata["langfuse_user_id"] = user_id
    return {
        "configurable": {"thread_id": thread_id, "user_id": user_id},
        "callbacks": langfuse_callbacks(),
        "metadata": metadata,
        "run_name": "resolve-chat",
    }


def flush_traces() -> None:
    """Send buffered traces. Call before a serverless function returns."""
    if not get_settings().langfuse_enabled:
        return
    try:
        from langfuse import get_client

        get_client().flush()
    except Exception:  # tracing must never break a request
        logger.exception("Failed to flush Langfuse traces")


def tracing_status() -> dict[str, bool]:
    return {
        "langfuse": get_settings().langfuse_enabled,
        "langsmith": os.getenv("LANGSMITH_TRACING", "").lower() == "true"
        and bool(os.getenv("LANGSMITH_API_KEY")),
    }
