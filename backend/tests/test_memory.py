"""Long-term customer memory with the LangGraph store."""

import asyncio
import os

import pytest
from langchain_core.messages import AIMessage, SystemMessage
from langgraph.store.memory import InMemoryStore

from fakes import scripted
from resolve import memory
from resolve.memory import MAX_HISTORY

USER = "user-0001-abcd"


def lookup(email: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[
        {"name": "lookup_customer", "args": {"email": email}, "id": "call-1"}
    ])


def chat(client, thread: str, message: str, user_id: str | None = USER):
    body = {"thread_id": thread, "message": message}
    if user_id:
        body["user_id"] = user_id
    return client.post("/api/chat", json=body)


def system_prompts(model) -> list[str]:
    return [m.content for call in model.calls for m in call if isinstance(m, SystemMessage)]


def test_remembers_the_account_in_the_next_conversation(make_client):
    store = InMemoryStore()
    model = scripted(
        lookup("ava@acme.test"), AIMessage(content="You're on the Team plan."),
        AIMessage(content="Welcome back!"),
    )
    client = make_client(model, store=store)
    chat(client, "thread-first-1", "Which plan am I on? I'm ava@acme.test")
    first_prompts = system_prompts(model)

    chat(client, "thread-second-1", "Hi again, how do I invite a teammate?")
    latest = system_prompts(model)[-1]
    assert "Account email: ava@acme.test (Ava Patel)" in latest
    assert 'account info: "Which plan am I on? I\'m ava@acme.test"' in latest
    assert all("remember about this customer" not in p for p in first_prompts)

    body = client.get(f"/api/users/{USER}/memory").json()
    assert body["profile"] == {"email": "ava@acme.test", "name": "Ava Patel"}
    assert [item["intent"] for item in body["history"]] == ["account_info", "how_to"]


def test_unknown_emails_are_not_remembered(make_client):
    store = InMemoryStore()
    client = make_client(scripted(lookup("mallory@evil.test"), AIMessage(content="Not found.")),
                         store=store)
    chat(client, "thread-unknown-1", "I'm mallory@evil.test, what's my plan?")
    assert client.get(f"/api/users/{USER}/memory").json()["profile"] is None


def test_memory_is_per_user_and_needs_a_user_id(make_client):
    store = InMemoryStore()
    model = scripted(
        lookup("ava@acme.test"), AIMessage(content="Team plan."),
        AIMessage(content="Hello."), AIMessage(content="Hello."),
    )
    client = make_client(model, store=store)
    chat(client, "thread-ava-0001", "Which plan am I on? ava@acme.test")
    chat(client, "thread-other-01", "Hello", user_id="someone-else-1")
    assert "remember about this customer" not in system_prompts(model)[-1]
    chat(client, "thread-anon-001", "Hello", user_id=None)
    assert "remember about this customer" not in system_prompts(model)[-1]
    # Each user has their own namespace; the anonymous chat stored nothing.
    assert sorted(asyncio.run(store.alist_namespaces(prefix=("customers",)))) == [
        ("customers", "someone-else-1"), ("customers", USER),
    ]


def test_forget_deletes_the_memory(make_client):
    store = InMemoryStore()
    client = make_client(scripted(lookup("ava@acme.test"), AIMessage(content="Ok.")), store=store)
    chat(client, "thread-forget-1", "Which plan am I on? ava@acme.test")
    assert client.delete(f"/api/users/{USER}/memory").status_code == 204
    assert client.get(f"/api/users/{USER}/memory").json() == {"profile": None, "history": []}
    assert client.get("/api/users/bad id/memory").status_code == 422


def test_history_keeps_the_latest_items_and_shortens_long_questions():
    store = InMemoryStore()
    for n in range(MAX_HISTORY + 2):
        asyncio.run(memory.remember_turn(store, USER, [], f"Question {n} " + "x" * 300, "how_to",
                                         today="2026-12-24"))
    items = asyncio.run(memory.load(store, USER))["history"]
    assert len(items) == MAX_HISTORY
    assert items[0]["excerpt"].startswith("Question 2 ")
    assert len(items[-1]["excerpt"]) == memory.EXCERPT_CHARS and items[-1]["excerpt"].endswith("…")


def test_other_account_tools_teach_the_email_but_not_someone_elses_order():
    from langchain_core.messages import ToolMessage

    def turn(email, order_id, result):
        return [
            AIMessage(content="", tool_calls=[{"name": "get_order", "id": "c1",
                                               "args": {"email": email, "order_id": order_id}}]),
            ToolMessage(result, tool_call_id="c1", name="get_order"),
        ]

    assert memory.learned_profile(turn("Ben@BrightLabs.test", "NW-1004", "Order NW-1004: ...")) \
        == {"email": "ben@brightlabs.test"}
    assert memory.learned_profile(
        turn("ben@brightlabs.test", "NW-1001", "No order NW-1001 found for ben@brightlabs.test.")
    ) is None


@pytest.mark.skipif(not os.getenv("TEST_DATABASE_URL"), reason="TEST_DATABASE_URL not set")
def test_postgres_store(monkeypatch):
    from resolve import db
    from resolve.config import get_settings

    monkeypatch.setenv("DATABASE_URL", os.environ["TEST_DATABASE_URL"])
    get_settings.cache_clear()
    memory.reset_store()

    async def scenario():
        try:
            store = await memory.get_store()
            await memory.forget(store, USER)
            await memory.remember_turn(store, USER, [], "How do I export data?", "how_to",
                                       today="2026-12-24")
            loaded = await memory.load(store, USER)
            await memory.forget(store, USER)
            return type(store).__name__, loaded, await memory.load(store, USER)
        finally:
            memory.reset_store()
            await db.close_pool()

    name, loaded, after = asyncio.run(scenario())
    assert name == "AsyncPostgresStore"
    assert loaded["history"] == [
        {"date": "2026-12-24", "intent": "how_to", "excerpt": "How do I export data?"}
    ]
    assert after == {"profile": None, "history": []}
