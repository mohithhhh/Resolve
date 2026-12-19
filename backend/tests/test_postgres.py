"""Checks the real Postgres checkpointer. Runs only when TEST_DATABASE_URL is set."""

import asyncio
import os
import uuid

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from fakes import scripted
from resolve import checkpoint
from resolve.config import get_settings
from resolve.graph import build_graph

DATABASE_URL = os.getenv("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not DATABASE_URL, reason="TEST_DATABASE_URL not set")


def test_conversation_survives_a_new_process(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", DATABASE_URL)
    get_settings.cache_clear()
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

    try:
        asyncio.run(first_instance())
        assert asyncio.run(second_instance()) == ["remember me", "Saved."]
    finally:
        get_settings.cache_clear()
