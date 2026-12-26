"""POST /api/feedback   rate an answer: {thread_id, message_id, score: 1 | -1, comment?}"""

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException
from langgraph.graph.state import CompiledStateGraph
from langgraph.store.base import BaseStore
from pydantic import BaseModel, Field

from resolve import feedback
from resolve.agent import get_agent
from resolve.memory import get_store
from resolve.ratelimit import rate_limit
from resolve.routes.chat import ThreadId

router = APIRouter(prefix="/api")


class FeedbackRequest(BaseModel):
    thread_id: ThreadId
    message_id: str = Field(min_length=1, max_length=128)
    score: Literal[1, -1]
    comment: str | None = Field(default=None, max_length=1000)


class FeedbackResult(BaseModel):
    recorded: bool
    # Whether the score also reached Langfuse (False when Langfuse is off).
    langfuse: bool


@router.post(
    "/feedback",
    dependencies=[Depends(rate_limit("feedback"))],
    responses={404: {"description": "No such answer"}, 429: {"description": "Too many ratings"}},
)
async def rate_answer(
    request: FeedbackRequest,
    agent: Annotated[CompiledStateGraph, Depends(get_agent)],
    store: Annotated[BaseStore, Depends(get_store)],
) -> FeedbackResult:
    snapshot = await agent.aget_state({"configurable": {"thread_id": request.thread_id}})
    trace_id = ((snapshot.values or {}).get("traces") or {}).get(request.message_id)
    if trace_id is None:
        raise HTTPException(status_code=404, detail="No such answer in this conversation.")
    sent = await feedback.record(
        store, request.thread_id, request.message_id, trace_id, request.score, request.comment
    )
    return FeedbackResult(recorded=True, langfuse=sent)
