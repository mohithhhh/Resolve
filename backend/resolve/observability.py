"""Tracing setup.

- Langfuse: production traces, cost and user feedback. Attached as a LangChain callback.
  Emails, phone numbers and secrets are masked before traces leave the process.
- LangSmith: development tracing. Turned on by the `LANGSMITH_TRACING` and
  `LANGSMITH_API_KEY` environment variables; LangChain picks them up on its own.
"""

import logging
import os
from functools import lru_cache
from typing import Any
from uuid import uuid4

from langchain_core.callbacks import BaseCallbackHandler

from resolve.config import get_settings

logger = logging.getLogger(__name__)


@lru_cache
def langfuse_client() -> Any:
    """The process-wide Langfuse client, set up to mask PII. Needs Langfuse keys."""
    from langfuse import Langfuse

    from resolve.guardrails.pii import mask_trace

    settings = get_settings()
    return Langfuse(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key,
        mask=mask_trace,
    )


def new_trace_id() -> str:
    """A trace id in Langfuse's format (32 hex characters)."""
    return uuid4().hex


def langfuse_callbacks(trace_id: str | None = None) -> list[BaseCallbackHandler]:
    """Return the Langfuse callback handler when Langfuse keys are configured."""
    if not get_settings().langfuse_enabled:
        return []
    from langfuse.langchain import CallbackHandler

    langfuse_client()  # registers the masking client the handler then uses
    context = {"trace_id": trace_id} if trace_id else None
    return [CallbackHandler(public_key=get_settings().langfuse_public_key, trace_context=context)]


def run_config(
    thread_id: str, user_id: str | None = None, trace_id: str | None = None
) -> dict[str, Any]:
    """Build the LangGraph run config for one conversation turn.

    Each turn gets its own trace id, so feedback on an answer can be attached to its trace.
    """
    trace_id = trace_id or new_trace_id()
    metadata: dict[str, Any] = {"langfuse_session_id": thread_id}
    if user_id:
        metadata["langfuse_user_id"] = user_id
    return {
        "configurable": {"thread_id": thread_id, "user_id": user_id, "trace_id": trace_id},
        "callbacks": langfuse_callbacks(trace_id),
        "metadata": metadata,
        "run_name": "resolve-chat",
    }


def record_score(
    trace_id: str, name: str, value: float, comment: str | None = None, score_id: str | None = None
) -> bool:
    """Attach a score to a Langfuse trace. Returns False when Langfuse is off or fails."""
    if not get_settings().langfuse_enabled:
        return False
    try:
        client = langfuse_client()
        client.create_score(
            trace_id=trace_id, name=name, value=value, data_type="BOOLEAN",
            comment=comment, score_id=score_id,
        )
        client.flush()
    except Exception:  # feedback is still saved locally
        logger.exception("Failed to send the %s score to Langfuse", name)
        return False
    return True


def flush_traces() -> None:
    """Send buffered traces. Call before a serverless function returns."""
    if not get_settings().langfuse_enabled:
        return
    try:
        langfuse_client().flush()
    except Exception:  # tracing must never break a request
        logger.exception("Failed to flush Langfuse traces")


def tracing_status() -> dict[str, bool]:
    return {
        "langfuse": get_settings().langfuse_enabled,
        "langsmith": os.getenv("LANGSMITH_TRACING", "").lower() == "true"
        and bool(os.getenv("LANGSMITH_API_KEY")),
    }
