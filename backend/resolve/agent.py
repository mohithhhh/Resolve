"""Builds the agent graph once per process, with the configured checkpointer."""

from langgraph.graph.state import CompiledStateGraph

from resolve.checkpoint import get_checkpointer
from resolve.config import get_settings
from resolve.graph import build_graph
from resolve.graph.account_tools import load_mcp_account_tools
from resolve.llm import get_chat_model
from resolve.memory import get_store

_agent: CompiledStateGraph | None = None


async def get_agent() -> CompiledStateGraph:
    """FastAPI dependency returning the compiled graph."""
    global _agent
    if _agent is None:
        settings = get_settings()
        account_tools = None
        if settings.account_tools == "mcp":
            account_tools = await load_mcp_account_tools(settings.account_tools_mcp_url)
        _agent = build_graph(
            get_chat_model(),
            checkpointer=await get_checkpointer(),
            account_tools=account_tools,
            store=await get_store(),
        )
    return _agent
