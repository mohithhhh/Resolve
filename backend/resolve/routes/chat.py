"""Chat endpoints.

POST /api/chat                 stream one conversation turn as Server-Sent Events
GET  /api/threads/{thread_id}  return the saved messages of a conversation

Stream events:
    token        {"text": "..."}                     piece of the assistant's reply
    tool_call    {"name": "..."}                     the agent started calling a tool
    tool_result  {"name": "...", "content": "..."}   a tool returned
    error        {"message": "..."}
    done         {}
"""

import json
import logging
from collections.abc import AsyncIterator
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, Path
from fastapi.responses import StreamingResponse
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage, ToolMessage
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, Field

from resolve.agent import get_agent
from resolve.observability import flush_traces, run_config

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api")

ThreadId = Annotated[str, Field(min_length=8, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")]
Agent = Annotated[CompiledStateGraph, Depends(get_agent)]


class ChatRequest(BaseModel):
    thread_id: ThreadId
    message: str = Field(min_length=1, max_length=4000)


class ChatMessage(BaseModel):
    role: Literal["user", "assistant", "tool"]
    content: str
    name: str | None = None


class ThreadResponse(BaseModel):
    thread_id: str
    messages: list[ChatMessage]


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


async def _stream_turn(agent: CompiledStateGraph, request: ChatRequest) -> AsyncIterator[str]:
    config = run_config(request.thread_id)
    try:
        async for chunk, metadata in agent.astream(
            {"messages": [HumanMessage(request.message)]},
            config,
            stream_mode="messages",
        ):
            node = metadata.get("langgraph_node")
            # Streaming models send AIMessageChunks; others send one whole AIMessage.
            # Text comes only from the agent; `rewrite` adds retried searches.
            if isinstance(chunk, AIMessage) and node in ("agent", "rewrite"):
                text = str(chunk.text)
                if text and node == "agent":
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
        yield _sse("done", {})
    except Exception:
        logger.exception("Chat turn failed for thread %s", request.thread_id)
        yield _sse("error", {"message": "Something went wrong. Please try again."})
    finally:
        flush_traces()


@router.post("/chat")
async def chat(request: ChatRequest, agent: Agent) -> StreamingResponse:
    return StreamingResponse(
        _stream_turn(agent, request),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _to_chat_message(message: BaseMessage) -> ChatMessage | None:
    text = str(message.text)
    if isinstance(message, HumanMessage):
        return ChatMessage(role="user", content=text)
    if isinstance(message, AIMessage):
        # AI messages that only call tools have no text to show.
        return ChatMessage(role="assistant", content=text) if text else None
    if isinstance(message, ToolMessage):
        return ChatMessage(role="tool", content=text, name=message.name)
    return None


@router.get("/threads/{thread_id}")
async def get_thread(
    thread_id: Annotated[str, Path(pattern=r"^[A-Za-z0-9_-]{8,64}$")],
    agent: Agent,
) -> ThreadResponse:
    snapshot = await agent.aget_state({"configurable": {"thread_id": thread_id}})
    messages = snapshot.values.get("messages", []) if snapshot.values else []
    converted = [m for m in map(_to_chat_message, messages) if m is not None]
    return ThreadResponse(thread_id=thread_id, messages=converted)
