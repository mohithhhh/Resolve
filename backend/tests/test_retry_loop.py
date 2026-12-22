"""The corrective-RAG loop: grade search results, rewrite weak queries, retry."""

import asyncio

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from fakes import scripted
from resolve.graph import build_graph
from resolve.graph.builder import MAX_QUERY_REWRITES


def search(query: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[
        {"name": "search_help_center", "args": {"query": query}, "id": "call-1"},
    ])


def run_turn(retriever_provider, question: str, first_query: str):
    model = scripted(search(first_query), AIMessage(content="Here is what I found."))
    graph = build_graph(model, retriever_provider=retriever_provider)
    state = asyncio.run(graph.ainvoke({"messages": [("user", question)]}))
    searches = [m for m in state["messages"] if isinstance(m, ToolMessage)]
    queries = [
        call["args"]["query"]
        for m in state["messages"] if isinstance(m, AIMessage) for call in m.tool_calls
    ]
    return state, searches, queries, model


def test_relevant_results_are_used_without_retrying(retriever_provider):
    state, searches, queries, model = run_turn(
        retriever_provider, "How long do refunds take?", "refund how long"
    )
    assert queries == ["refund how long"]
    assert state["knowledge"] == "found"
    assert state["search_attempts"] == 1
    assert state["sources"][0]["source"] == "billing/refund-policy"
    assert len(model.calls) == 2  # search, then answer


def test_weak_results_trigger_a_rewritten_search(retriever_provider):
    state, searches, queries, _ = run_turn(
        retriever_provider, "Can I get my money back on an annual plan?", "money back annual"
    )
    assert queries == ["money back annual", "get refund yearly plan"]
    assert len(searches) == 2
    assert state["knowledge"] == "found"
    assert state["search_attempts"] == 2
    assert "billing/refund-policy" in [s["source"] for s in state["sources"]]


def test_retries_stop_after_the_limit(retriever_provider):
    state, searches, queries, model = run_turn(
        retriever_provider, "What is a good pasta recipe?", "pasta recipe"
    )
    assert len(searches) == 1 + MAX_QUERY_REWRITES
    assert len(set(queries)) == len(queries)  # every retry tries something new
    assert state["knowledge"] == "not_found"
    assert state["sources"] == []
    assert len(model.calls) == 2  # the model still answers once the retries are used up


def test_turn_state_resets_between_turns(retriever_provider):
    model = scripted(
        search("pasta recipe"), AIMessage(content="Sorry."),
        AIMessage(content="Hello again!"),
    )
    config = {"configurable": {"thread_id": "t"}}
    graph = build_graph(model, InMemorySaver(), retriever_provider=retriever_provider)
    asyncio.run(graph.ainvoke({"messages": [("user", "pasta?")]}, config))
    state = asyncio.run(graph.ainvoke({"messages": [("user", "hi")]}, config))
    assert state["search_attempts"] == 0
    assert state["knowledge"] == "none"


def test_order_lookups_are_not_graded(retriever_provider):
    model = scripted(
        AIMessage(content="", tool_calls=[
            {"name": "lookup_customer", "args": {"email": "ava@acme.test"}, "id": "c1"},
        ]),
        AIMessage(content="It is paid."),
    )
    graph = build_graph(model, retriever_provider=retriever_provider)
    state = asyncio.run(graph.ainvoke({"messages": [("user", "NW-1001?")]}))
    assert state["search_attempts"] == 0
    assert state["messages"][-1].content == "It is paid."


def system_text(call) -> str:
    return call[0].content


def test_agent_is_told_to_admit_it_does_not_know(retriever_provider):
    _, _, _, model = run_turn(retriever_provider, "What is a good pasta recipe?", "pasta recipe")
    final_call = model.calls[-1]
    assert "don't have that information" in system_text(final_call)
    assert "human agent" in system_text(final_call)


def test_no_extra_instruction_when_an_answer_was_found(retriever_provider):
    _, _, _, model = run_turn(retriever_provider, "How long do refunds take?", "refund how long")
    assert "don't have that information" not in system_text(model.calls[-1])
