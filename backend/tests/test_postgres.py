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
