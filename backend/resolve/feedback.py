"""Customer ratings of answers (thumbs up or down).

Each rating is saved in the LangGraph store, under ("feedback", thread_id) and keyed by the
answer's message id, and sent to Langfuse as a `user-feedback` score on the trace of the turn
that produced the answer. Rating the same answer again replaces the earlier rating, in the
store and in Langfuse.
"""

from datetime import UTC, datetime
from typing import Any

from langgraph.store.base import BaseStore

from resolve.guardrails.pii import redact
from resolve.observability import record_score

SCORE_NAME = "user-feedback"


def _namespace(thread_id: str) -> tuple[str, ...]:
    return ("feedback", thread_id)


async def load(store: BaseStore, thread_id: str) -> dict[str, dict[str, Any]]:
    """Ratings in a conversation: message id -> {score, comment, trace_id, created_at}."""
    return {item.key: item.value for item in await store.asearch(_namespace(thread_id), limit=500)}


async def record(
    store: BaseStore, thread_id: str, message_id: str, trace_id: str, score: int,
    comment: str | None = None,
) -> bool:
    """Save a rating; returns whether it also reached Langfuse."""
    comment = redact(comment).text if comment else None
    await store.aput(_namespace(thread_id), message_id, {
        "score": score,
        "comment": comment,
        "trace_id": trace_id,
        "created_at": datetime.now(UTC).isoformat(),
    })
    return record_score(
        trace_id, SCORE_NAME, 1.0 if score > 0 else 0.0, comment,
        score_id=f"{trace_id}-{SCORE_NAME}",
    )
