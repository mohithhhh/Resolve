"""Checks the real Postgres code paths. Runs only when TEST_DATABASE_URL is set."""

import asyncio
import os
import uuid

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from fakes import scripted
from resolve import checkpoint, db
from resolve.config import get_settings
from resolve.graph import build_graph
from resolve.rag.embeddings import HashingEmbeddings
from resolve.rag.ingest import ingest
from resolve.rag.rerank import LexicalReranker
from resolve.rag.retriever import HybridRetriever
from resolve.rag.store import PostgresKnowledgeStore

DATABASE_URL = os.getenv("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not DATABASE_URL, reason="TEST_DATABASE_URL not set")


@pytest.fixture(autouse=True)
def _use_test_database(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", DATABASE_URL)
    monkeypatch.delenv("EMBEDDINGS_MODEL", raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_conversation_survives_a_new_process():
    thread = {"configurable": {"thread_id": f"pg-{uuid.uuid4().hex[:12]}"}}

    async def first_instance():
        saver = await checkpoint.get_checkpointer()
        graph = build_graph(scripted(AIMessage(content="Saved.")), saver)
        await graph.ainvoke({"messages": [HumanMessage("remember me")]}, thread)
        await checkpoint.close_checkpointer()

    async def second_instance():
        saver = await checkpoint.get_checkpointer()
        graph = build_graph(scripted(), saver)
        state = await graph.aget_state(thread)
        await checkpoint.close_checkpointer()
        return [m.content for m in state.values["messages"]]

    asyncio.run(first_instance())
    assert asyncio.run(second_instance()) == ["remember me", "Saved."]


def test_ingest_then_vector_and_keyword_search():
    async def run():
        try:
            count = await ingest(reset=True)
            assert await ingest() == count  # re-running does not duplicate rows
            store = PostgresKnowledgeStore(await db.get_pool())
            query = HashingEmbeddings().embed_query("refund for a yearly plan")
            vector_results = await store.vector_search(query, k=3)
            keyword_results = await store.keyword_search("Gantt timeline dependencies", k=3)
            assert await store.keyword_search("the and of", k=3) == []
            return count, vector_results, keyword_results
        finally:
            await db.close_pool()

    count, vector_results, keyword_results = asyncio.run(run())
    assert count > 50
    assert vector_results[0].chunk.source == "billing/refund-policy"
    assert 0 < vector_results[0].score <= 1
    assert keyword_results[0].chunk.source == "projects/timelines"


def test_retry_loop_with_the_postgres_retriever():
    """A weak first query is rewritten and the second search finds the refund policy."""
    from langchain_core.messages import ToolMessage

    async def run():
        try:
            await ingest()
            retriever = HybridRetriever(
                store=PostgresKnowledgeStore(await db.get_pool()),
                embeddings=HashingEmbeddings(),
                reranker=LexicalReranker(),
            )

            async def provide():
                return retriever

            model = scripted(
                AIMessage(content="", tool_calls=[{
                    "name": "search_help_center", "args": {"query": "money back annual"}, "id": "c1",
                }]),
                AIMessage(content="Yes, within 14 days [1]."),
            )
            graph = build_graph(model, retriever_provider=provide)
            return await graph.ainvoke(
                {"messages": [HumanMessage("Can I get my money back on an annual plan?")]}
            )
        finally:
            await db.close_pool()

    state = asyncio.run(run())
    searches = [m for m in state["messages"] if isinstance(m, ToolMessage)]
    assert len(searches) == 2
    assert state["knowledge"] == "found"
    assert state["sources"][0]["source"] == "billing/refund-policy"
    (cited,) = state["citations"].values()
    assert [(c["number"], c["source"]) for c in cited] == [(1, "billing/refund-policy")]


def test_refund_approval_survives_a_new_process():
    """A refund pauses on one server instance and is approved from another."""
    from resolve.accounts.repository import PostgresAccountRepository, create_schema, seed
    from resolve.routes.approvals import Decision, _decide

    thread = {"configurable": {"thread_id": f"pg-refund-{uuid.uuid4().hex[:8]}"}}
    ask = AIMessage(content="", tool_calls=[{
        "name": "request_refund", "id": "call-1",
        "args": {"email": "ava@acme.test", "order_id": "NW-1001", "reason": "Wrong plan"},
    }])

    def graph_for(model, saver, repo):
        async def provide():
            return repo

        return build_graph(model, saver, account_repository_provider=provide)

    async def first_instance():
        pool = await db.get_pool()
        await create_schema(pool)
        await seed(pool)
        repo = PostgresAccountRepository(pool)
        graph = graph_for(scripted(ask), await checkpoint.get_checkpointer(), repo)
        await graph.ainvoke(
            {"messages": [HumanMessage("I want a refund for NW-1001, ava@acme.test")]}, thread
        )
        state = await graph.aget_state(thread)
        await checkpoint.close_checkpointer()
        return state.next

    async def second_instance():
        pool = await db.get_pool()
        repo = PostgresAccountRepository(pool)
        graph = graph_for(
            scripted(AIMessage(content="Your refund was approved.")),
            await checkpoint.get_checkpointer(),
            repo,
        )
        [refund] = await repo.list_refunds("pending_approval")
        result = await _decide(refund.id, True, Decision(reviewer="sam"), repo, graph)
        order = await repo.get_order("NW-1001")
        state = await graph.aget_state(thread)
        await checkpoint.close_checkpointer()
        return refund.thread_id, result, order.status, state

    assert asyncio.run(first_instance()) == ("approval",)
    thread_id, result, order_status, state = asyncio.run(second_instance())
    assert thread_id == thread["configurable"]["thread_id"]
    assert (result.resumed, result.reply) == (True, "Your refund was approved.")
    assert result.approval.status == "approved"
    assert order_status == "refunded"
    assert state.next == ()
