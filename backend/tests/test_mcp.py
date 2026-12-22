"""The account tools served over MCP and loaded with langchain-mcp-adapters (stdio)."""

import asyncio

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from fakes import scripted
from resolve.graph import build_graph
from resolve.graph.account_tools import load_mcp_account_tools


@pytest.fixture(scope="module")
def mcp_tools():
    # The server subprocess inherits this environment; without DATABASE_URL it uses
    # in-memory demo data.
    with pytest.MonkeyPatch.context() as patch:
        patch.delenv("DATABASE_URL", raising=False)
        yield asyncio.run(load_mcp_account_tools())


def test_mcp_server_exposes_the_account_tools(mcp_tools):
    assert sorted(t.name for t in mcp_tools) == [
        "get_order", "list_orders", "lookup_customer", "request_refund",
    ]
    get_order = next(t for t in mcp_tools if t.name == "get_order")
    assert set(get_order.args) == {"email", "order_id"}


def test_mcp_tool_call_returns_the_service_result(mcp_tools):
    lookup = next(t for t in mcp_tools if t.name == "lookup_customer")
    result = asyncio.run(lookup.ainvoke({"email": "ava@acme.test"}))
    text = result if isinstance(result, str) else " ".join(
        part["text"] if isinstance(part, dict) else str(part) for part in result
    )
    assert "Ava Patel" in text and "Team (yearly)" in text


def test_agent_runs_with_mcp_tools(mcp_tools, retriever_provider):
    model = scripted(
        AIMessage(content="", tool_calls=[{
            "name": "get_order", "args": {"email": "chen@harbor.test", "order_id": "NW-1003"},
            "id": "c1",
        }]),
        AIMessage(content="That payment failed."),
    )
    graph = build_graph(model, retriever_provider=retriever_provider, account_tools=mcp_tools)
    state = asyncio.run(graph.ainvoke({"messages": [("user", "What happened to NW-1003?")]}))
    tool_message = next(m for m in state["messages"] if isinstance(m, ToolMessage))
    assert "payment failed" in str(tool_message.content)
    assert state["messages"][-1].content == "That payment failed."
