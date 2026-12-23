"""Refunds over $50 pause the graph with interrupt() until a person decides."""

import asyncio

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from fakes import scripted
from resolve.accounts import service
from resolve.accounts.repository import InMemoryAccountRepository, get_account_repository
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
        app.dependency_overrides[get_account_repository] = provide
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


def test_two_large_refunds_in_one_message_pause_one_after_the_other(setup):
    s = setup(
        AIMessage(content="", tool_calls=[
            refund_call(),
            refund_call("NW-1006", "eli@northstar.test", call_id="call-2"),
        ]),
        AIMessage(content="Both are decided."),
    )
    s.client.post("/api/chat", json={"thread_id": THREAD, "message": ASK})
    first = s.state().interrupts[0].value
    assert first["order_id"] == "NW-1001"

    s.resume(approved=True, reviewer="sam")
    second = s.state().interrupts[0].value
    assert second["order_id"] == "NW-1006"
    assert s.client.get(f"/api/threads/{THREAD}").json()["pending_approval"]["order_id"] == "NW-1006"

    state = s.resume(approved=False, reviewer="sam", note="Ask the account owner.")
    results = {m.tool_call_id: m.content for m in state["messages"] if isinstance(m, ToolMessage)}
    assert "was approved" in results["call-1"]
    assert "was not approved" in results["call-2"]
    assert state["messages"][-1].content == "Both are decided."
    assert len(asyncio.run(s.repo.list_refunds())) == 2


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


# Approval API


def ask_for_refund(s: Setup) -> str:
    events = parse_events(s.client.post("/api/chat", json={"thread_id": THREAD, "message": ASK}).text)
    return events[-2][1]["refund_id"]


def test_list_pending_approvals(setup):
    s = setup(AIMessage(content="", tool_calls=[refund_call()]))
    refund_id = ask_for_refund(s)

    [item] = s.client.get("/api/approvals").json()
    assert item["refund_id"] == refund_id
    assert (item["customer_name"], item["customer_email"]) == ("Ava Patel", "ava@acme.test")
    assert (item["order_description"], item["amount"]) == ("Team (yearly)", "$480.00")
    assert (item["status"], item["thread_id"]) == ("pending_approval", THREAD)
    assert s.client.get("/api/approvals", params={"status": "approved"}).json() == []
    assert len(s.client.get("/api/approvals", params={"status": "all"}).json()) == 1


def test_approve_resumes_the_conversation(setup):
    s = setup(
        AIMessage(content="", tool_calls=[refund_call()]),
        AIMessage(content="Good news: your refund was approved."),
    )
    refund_id = ask_for_refund(s)

    body = s.client.post(f"/api/approvals/{refund_id}/approve", json={"reviewer": "sam"}).json()
    assert body["resumed"] is True
    assert body["reply"] == "Good news: your refund was approved."
    assert (body["approval"]["status"], body["approval"]["decided_by"]) == ("approved", "sam")

    thread = s.client.get(f"/api/threads/{THREAD}").json()
    assert thread["pending_approval"] is None
    assert thread["messages"][-1]["content"] == "Good news: your refund was approved."
    assert s.client.get("/api/approvals").json() == []
    assert asyncio.run(s.repo.get_order("NW-1001")).status == "refunded"

    again = s.client.post(f"/api/approvals/{refund_id}/approve", json={"reviewer": "sam"})
    assert again.status_code == 409


def test_reject_with_a_note(setup):
    s = setup(
        AIMessage(content="", tool_calls=[refund_call()]),
        AIMessage(content="Sorry, it was not approved."),
    )
    refund_id = ask_for_refund(s)
    body = s.client.post(
        f"/api/approvals/{refund_id}/reject", json={"reviewer": "sam", "note": "Used for 6 days."}
    ).json()
    assert (body["approval"]["status"], body["approval"]["note"]) == ("rejected", "Used for 6 days.")
    assert body["reply"] == "Sorry, it was not approved."
    assert asyncio.run(s.repo.get_order("NW-1001")).status == "paid"


def test_refunds_without_a_paused_conversation_are_just_recorded(setup):
    s = setup()
    text = asyncio.run(service.request_refund(s.repo, "ava@acme.test", "NW-1001", "Wrong plan"))
    assert "waiting for approval" in text
    [refund] = asyncio.run(s.repo.list_refunds())

    body = s.client.post(f"/api/approvals/{refund.id}/approve", json={"reviewer": "sam"}).json()
    assert (body["resumed"], body["reply"]) == (False, None)
    assert body["approval"]["status"] == "approved"


def test_bad_requests(setup):
    s = setup()
    assert s.client.post("/api/approvals/R-00000000/approve", json={"reviewer": "sam"}).status_code == 404
    assert s.client.post("/api/approvals/nope/approve", json={"reviewer": "sam"}).status_code == 422
    assert s.client.post("/api/approvals/R-00000000/approve", json={"reviewer": ""}).status_code == 422


def test_admin_token_is_required_when_set(setup, monkeypatch):
    from resolve.config import get_settings

    monkeypatch.setenv("ADMIN_TOKEN", "s3cret")
    get_settings.cache_clear()
    s = setup()
    assert s.client.get("/api/approvals").status_code == 401
    wrong = {"Authorization": "Bearer nope"}
    assert s.client.get("/api/approvals", headers=wrong).status_code == 401
    right = {"Authorization": "Bearer s3cret"}
    assert s.client.get("/api/approvals", headers=right).status_code == 200
    # The customer chat doesn't need the admin token.
    assert s.client.get(f"/api/threads/{THREAD}").status_code == 200
