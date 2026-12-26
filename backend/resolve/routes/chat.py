"""Chat endpoints.

POST /api/chat                 stream one conversation turn as Server-Sent Events
GET  /api/threads/{thread_id}  return the saved messages of a conversation

Stream events:
    token        {"text": "..."}                     piece of the assistant's reply
    tool_call    {"name": "..."}                     the agent started calling a tool
    tool_result  {"name": "...", "content": "..."}   a tool returned
    triage       {"route", "intent", "sentiment", "escalate", "reason"}  supervisor's decision
    route        {"agent": "knowledge" | "account" | "action"}  the agent handling this turn
    sources      {"sources": [{number, title, section, source}]}  articles the answer cites
    approval     {"refund_id", "order_id", "amount", "reason", ...}  the turn paused for approval
    redacted     {"kinds": [...], "message": "..."}   sensitive data was removed from the message
    guardrail    {"type": "prompt_injection", "reason": "..."}  the message was not answered
    retract      {"unsupported": [...]}  drop the answer streamed so far; a checked one follows
    error        {"message": "..."}
    done         {"message_id": "..."}  id of the answer, for feedback (absent if none)
"""

import json
import logging
from collections.abc import AsyncIterator
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Path
from fastapi.responses import StreamingResponse
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage, ToolMessage
from langgraph.graph.state import CompiledStateGraph
from langgraph.store.base import BaseStore
from pydantic import BaseModel, Field

from resolve import feedback
from resolve.metrics import TurnRecorder
from resolve.ratelimit import rate_limit
from resolve.agent import get_agent
from resolve.graph.builder import AGENT_NODES
from resolve.guardrails.pii import redact_sensitive
from resolve.memory import get_store
from resolve.observability import flush_traces, run_config

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api")

ThreadId = Annotated[str, Field(min_length=8, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")]
Agent = Annotated[CompiledStateGraph, Depends(get_agent)]


class ChatRequest(BaseModel):
    thread_id: ThreadId
    message: str = Field(min_length=1, max_length=4000)
    # Random id kept by the browser; links conversations for long-term memory.
    user_id: ThreadId | None = None


class Source(BaseModel):
    number: int
    title: str
    section: str
    source: str


class ChatMessage(BaseModel):
    id: str | None = None
    role: Literal["user", "assistant", "tool"]
    content: str
    name: str | None = None
    sources: list[Source] = []
    # Answers can be rated: whether this one can, and the customer's rating (1 or -1).
    rateable: bool = False
    feedback: int | None = None


class PendingApproval(BaseModel):
    refund_id: str
    order_id: str
    amount: str
    reason: str


class ThreadResponse(BaseModel):
    thread_id: str
    messages: list[ChatMessage]
    # Set while the conversation is paused, waiting for a person to decide on a refund.
    pending_approval: PendingApproval | None = None


def pending_approvals(snapshot: Any) -> list[dict[str, Any]]:
    """Refund approvals a paused thread is waiting for."""
    return [
        i.value
        for i in getattr(snapshot, "interrupts", ()) or ()
        if isinstance(i.value, dict) and i.value.get("type") == "refund_approval"
    ]


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


async def _stream_turn(
    agent: CompiledStateGraph, request: ChatRequest, store: BaseStore | None = None
) -> AsyncIterator[str]:
    config = run_config(request.thread_id, request.user_id)
    recorder = TurnRecorder(request.thread_id, config["configurable"]["trace_id"])
    config["callbacks"] = [*config["callbacks"], recorder.usage]
    answer_id: str | None = None
    # Card numbers, passwords and the like never reach the model, the history or a trace.
    redaction = redact_sensitive(request.message)
    if redaction.changed:
        recorder.guardrails.append("pii_redacted")
        yield _sse("redacted", {"kinds": list(redaction.kinds), "message": redaction.text})
    try:
        async for mode, payload in agent.astream(
            {"messages": [HumanMessage(redaction.text)]},
            config,
            stream_mode=["messages", "updates"],
        ):
            if mode == "updates":
                for interrupt in payload.get("__interrupt__", ()):
                    if isinstance(interrupt.value, dict):
                        recorder.paused = True
                        yield _sse("approval", interrupt.value)
                for node, update in payload.items():
                    if node == "__interrupt__":
                        continue
                    update = update or {}
                    if node == "remember" and update.get("traces"):
                        answer_id = next(iter(update["traces"]))
                    if node == "guard" and update.get("guardrail"):
                        recorder.guardrails.append(update["guardrail"]["type"])
                        yield _sse("guardrail", update["guardrail"])
                    if node == "check" and update.get("guardrail"):
                        recorder.guardrails.append("ungrounded")
                        yield _sse("retract", {"unsupported": update["guardrail"]["unsupported"]})
                        # The safe reply, if the retry failed too: sent after the retraction.
                        for message in update.get("messages") or []:
                            if isinstance(message, AIMessage) and message.text:
                                yield _sse("token", {"text": str(message.text)})
                    if node == "supervisor" and update.get("triage"):
                        recorder.route = update["route"]
                        recorder.intent = update["triage"].get("intent")
                        recorder.escalated = bool(update.get("escalated"))
                        yield _sse("triage", update["triage"])
                        if not update.get("escalated"):
                            yield _sse("route", {"agent": update["route"]})
                    for cited in (update.get("citations") or {}).values():
                        yield _sse("sources", {"sources": cited})
                continue

            chunk, metadata = payload
            node = metadata.get("langgraph_node")
            # Streaming models send AIMessageChunks; others send one whole AIMessage.
            # Text comes only from the agents; `rewrite` adds retried searches.
            if isinstance(chunk, AIMessage) and node in (*AGENT_NODES, "rewrite", "handoff",
                                                         "blocked"):
                text = str(chunk.text)
                if text and node != "rewrite":
                    yield _sse("token", {"text": text})
                calls = (
                    chunk.tool_call_chunks
                    if isinstance(chunk, AIMessageChunk)
                    else chunk.tool_calls
                )
                for call in calls:
                    if call.get("name"):
                        yield _sse("tool_call", {"name": call["name"]})
            elif isinstance(chunk, ToolMessage):
                yield _sse("tool_result", {"name": chunk.name, "content": str(chunk.text)})
        yield _sse("done", {"message_id": answer_id} if answer_id else {})
    except Exception:
        recorder.error = True
        logger.exception("Chat turn failed for thread %s", request.thread_id)
        yield _sse("error", {"message": "Something went wrong. Please try again."})
    finally:
        flush_traces()
        if store is not None:
            try:
                await recorder.finish(store)
            except Exception:  # metrics must never break a turn
                logger.exception("Could not record metrics for thread %s", request.thread_id)


@router.post(
    "/chat",
    dependencies=[Depends(rate_limit("chat"))],
    responses={409: {"description": "Waiting for a refund decision"},
               429: {"description": "Too many messages"}},
)
async def chat(
    request: ChatRequest, agent: Agent, store: Annotated[BaseStore, Depends(get_store)]
) -> StreamingResponse:
    snapshot = await agent.aget_state({"configurable": {"thread_id": request.thread_id}})
    if pending_approvals(snapshot):
        raise HTTPException(
            status_code=409,
            detail="This conversation is waiting for the billing team to decide on a refund.",
        )
    return StreamingResponse(
        _stream_turn(agent, request, store),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _to_chat_message(
    message: BaseMessage, values: dict[str, Any], ratings: dict[str, int]
) -> ChatMessage | None:
    text = str(message.text)
    if isinstance(message, HumanMessage):
        return ChatMessage(id=message.id, role="user", content=text)
    if isinstance(message, AIMessage):
        # AI messages that only call tools have no text to show.
        if not text:
            return None
        key = message.id or ""
        sources = [Source(**s) for s in (values.get("citations") or {}).get(key, [])]
        return ChatMessage(
            id=message.id, role="assistant", content=text, sources=sources,
            rateable=key in (values.get("traces") or {}), feedback=ratings.get(key),
        )
    if isinstance(message, ToolMessage):
        return ChatMessage(id=message.id, role="tool", content=text, name=message.name)
    return None


@router.get("/threads/{thread_id}")
async def get_thread(
    thread_id: Annotated[str, Path(pattern=r"^[A-Za-z0-9_-]{8,64}$")],
    agent: Agent,
    store: Annotated[BaseStore, Depends(get_store)],
) -> ThreadResponse:
    snapshot = await agent.aget_state({"configurable": {"thread_id": thread_id}})
    values = snapshot.values or {}
    ratings = {key: f["score"] for key, f in (await feedback.load(store, thread_id)).items()}
    converted = [
        m for m in (_to_chat_message(msg, values, ratings) for msg in values.get("messages", []))
        if m
    ]
    pending = pending_approvals(snapshot)
    return ThreadResponse(
        thread_id=thread_id,
        messages=converted,
        pending_approval=PendingApproval(**pending[0]) if pending else None,
    )
