import asyncio

from langchain_core.messages import AIMessage, ToolMessage

from fakes import scripted
from resolve.graph import build_graph
from resolve.graph.knowledge import NO_RESULTS, format_sources, make_search_tool


def test_search_tool_returns_numbered_excerpts_and_sources(retriever_provider):
    tool = make_search_tool(retriever_provider)
    message = asyncio.run(tool.ainvoke({
        "type": "tool_call", "id": "1", "name": tool.name, "args": {"query": "refund yearly plan"},
    }))
    assert isinstance(message, ToolMessage)
    assert message.content.startswith("[1] Refund policy")
    assert "(billing/refund-policy)" in message.content
    assert message.artifact[0]["number"] == 1
    assert message.artifact[0]["source"] == "billing/refund-policy"


def test_format_sources_without_results():
    assert format_sources([]) == NO_RESULTS


def test_agent_can_call_the_search_tool(retriever_provider):
    model = scripted(
        AIMessage(content="", tool_calls=[
            {"name": "search_help_center", "args": {"query": "reset password"}, "id": "c1"},
        ]),
        AIMessage(content="Use the Forgot password link [1]."),
    )
    graph = build_graph(model, retriever_provider=retriever_provider)

    result = asyncio.run(graph.ainvoke({"messages": [("user", "I forgot my password")]}))

    tool_message = next(m for m in result["messages"] if isinstance(m, ToolMessage))
    assert "Reset your password" in tool_message.content
    # The second model call sees the search results.
    assert any(isinstance(m, ToolMessage) for m in model.calls[1])
