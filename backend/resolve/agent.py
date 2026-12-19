"""Builds the agent graph once per process, with the configured checkpointer."""

from langgraph.graph.state import CompiledStateGraph

from resolve.checkpoint import get_checkpointer
from resolve.graph import build_graph
from resolve.llm import get_chat_model

_agent: CompiledStateGraph | None = None


async def get_agent() -> CompiledStateGraph:
    """FastAPI dependency returning the compiled graph."""
    global _agent
    if _agent is None:
        _agent = build_graph(get_chat_model(), checkpointer=await get_checkpointer())
    return _agent
