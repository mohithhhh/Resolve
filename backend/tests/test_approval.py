"""Refunds over $50 pause the graph with interrupt() until a person decides."""

import asyncio

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from fakes import scripted
from resolve.accounts import service
from resolve.accounts.repository import InMemoryAccountRepository
from resolve.agent import get_agent
from resolve.graph import build_graph
from resolve.main import app
from test_api import parse_events

THREAD = "thread-refund-1"
ASK = "I want a refund for NW-1001, ava@acme.test. We bought the wrong plan."


def refund_call(order_id="NW-1001", email="ava@acme.test", call_id="call-1") -> dict:
    return {
        "name": "request_refund",
        "args": {"email": email, "order_id": order_id, "reason": "Bought the wrong plan"},
        "id": call_id,
    }


class Setup:
    def __init__(self, retriever_provider, *replies: AIMessage):
        self.repo = InMemoryAccountRepository()

        async def provide():
            return self.repo

        self.graph = build_graph(
            scripted(*replies),
            checkpointer=InMemorySaver(),
            retriever_provider=retriever_provider,
            account_repository_provider=provide,
        )
        app.dependency_overrides[get_agent] = lambda: self.graph
        self.client = TestClient(app)
        self.config = {"configurable": {"thread_id": THREAD}}

    def resume(self, **decision):
        return asyncio.run(self.graph.ainvoke(Command(resume=decision), self.config))

    def state(self):
        return asyncio.run(self.graph.aget_state(self.config))


@pytest.fixture
def setup(retriever_provider):
    def _make(*replies):
        return Setup(retriever_provider, *replies)

    yield _make
    app.dependency_overrides.clear()


def test_large_refund_pauses_for_approval(setup):
    s = setup(AIMessage(content="", tool_calls=[refund_call()]))
    events = parse_events(s.client.post("/api/chat", json={"thread_id": THREAD, "message": ASK}).text)

    names = [name for name, _ in events]
    assert names[-2:] == ["approval", "done"]
    approval = events[-2][1]
    assert approval["order_id"] == "NW-1001" and approval["amount"] == "$480.00"

    refund = asyncio.run(s.repo.get_refund(approval["refund_id"]))
    assert (refund.status, refund.thread_id) == ("pending_approval", THREAD)
    assert asyncio.run(s.repo.get_order("NW-1001")).status == "paid"
    assert s.state().next == ("approval",)


def test_paused_thread_shows_the_pending_refund_and_refuses_new_messages(setup):
    s = setup(AIMessage(content="", tool_calls=[refund_call()]))
    s.client.post("/api/chat", json={"thread_id": THREAD, "message": ASK})

    thread = s.client.get(f"/api/threads/{THREAD}").json()
    assert thread["pending_approval"]["amount"] == "$480.00"
    response = s.client.post("/api/chat", json={"thread_id": THREAD, "message": "Any news?"})
    assert response.status_code == 409
    assert "waiting for the billing team" in response.json()["detail"]


def test_approving_resumes_the_conversation(setup):
    s = setup(
        AIMessage(content="", tool_calls=[refund_call()]),
        AIMessage(content="Good news: your refund was approved."),
    )
    s.client.post("/api/chat", json={"thread_id": THREAD, "message": ASK})
    state = s.resume(approved=True, reviewer="sam@northwind.test")

    tool_message = next(m for m in state["messages"] if isinstance(m, ToolMessage))
    assert "of $480.00 for NW-1001 was approved by the billing team" in tool_message.content
    assert state["messages"][-1].content == "Good news: your refund was approved."
    assert asyncio.run(s.repo.get_order("NW-1001")).status == "refunded"
    [refund] = asyncio.run(s.repo.list_refunds())
    assert (refund.status, refund.decided_by) == ("approved", "sam@northwind.test")
    assert s.client.get(f"/api/threads/{THREAD}").json()["pending_approval"] is None


def test_rejecting_keeps_the_order_and_passes_on_the_note(setup):
    s = setup(
        AIMessage(content="", tool_calls=[refund_call()]),
        AIMessage(content="Sorry, the refund was not approved."),
    )
    s.client.post("/api/chat", json={"thread_id": THREAD, "message": ASK})
    state = s.resume(approved=False, reviewer="sam", note="Past the refund window.")

    tool_message = next(m for m in state["messages"] if isinstance(m, ToolMessage))
    assert "was not approved by the billing team. Note from the team: Past the refund window." \
        in tool_message.content
    assert asyncio.run(s.repo.get_order("NW-1001")).status == "paid"
    assert asyncio.run(s.repo.list_refunds("rejected"))[0].note == "Past the refund window."


def test_small_refunds_do_not_pause(setup):
    s = setup(
        AIMessage(content="", tool_calls=[refund_call("NW-1011", "ben@brightlabs.test")]),
        AIMessage(content="Done."),
    )
    events = parse_events(s.client.post(
        "/api/chat", json={"thread_id": THREAD, "message": "Refund my duplicate charge NW-1011"}
    ).text)
    assert "approval" not in [name for name, _ in events]
    assert asyncio.run(s.repo.get_order("NW-1011")).status == "refunded"


def test_other_tool_calls_run_after_the_decision(setup):
    s = setup(
        AIMessage(content="", tool_calls=[
            {"name": "get_order", "args": {"email": "ava@acme.test", "order_id": "NW-1001"},
             "id": "call-0"},
            refund_call(),
        ]),
        AIMessage(content="All done."),
    )
    s.client.post("/api/chat", json={"thread_id": THREAD, "message": ASK})
    assert not [m for m in s.state().values["messages"] if isinstance(m, ToolMessage)]

    state = s.resume(approved=True, reviewer="sam")
    tool_messages = {m.tool_call_id: m for m in state["messages"] if isinstance(m, ToolMessage)}
    assert set(tool_messages) == {"call-0", "call-1"}
    assert "NW-1001: Team (yearly)" in tool_messages["call-0"].content


def test_asking_again_reuses_the_pending_refund():
    repo = InMemoryAccountRepository()
    first = asyncio.run(service.refund_needing_approval(
        repo, "ava@acme.test", "NW-1001", "Wrong plan", "t1"))
    again = asyncio.run(service.refund_needing_approval(
        repo, "ava@acme.test", "nw-1001", "Still wrong", "t2"))
    assert first.id == again.id
    assert len(asyncio.run(repo.list_refunds())) == 1
    # Not eligible, or another customer's order: handled by the tool, not held.
    assert asyncio.run(service.refund_needing_approval(
        repo, "dana@pixelforge.test", "NW-1005", "x", None)) is None
    assert asyncio.run(service.refund_needing_approval(
        repo, "ben@brightlabs.test", "NW-1001", "x", None)) is None


def test_deciding_twice_keeps_the_first_decision():
    repo = InMemoryAccountRepository()
    refund = asyncio.run(service.refund_needing_approval(
        repo, "ava@acme.test", "NW-1001", "Wrong plan", None))
    asyncio.run(repo.decide_refund(refund.id, False, "sam", "No"))
    again = asyncio.run(repo.decide_refund(refund.id, True, "alex"))
    assert (again.status, again.decided_by) == ("rejected", "sam")
    assert asyncio.run(repo.get_order("NW-1001")).status == "paid"
