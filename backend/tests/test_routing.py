import asyncio

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from fakes import scripted
from resolve.accounts.repository import InMemoryAccountRepository
from resolve.graph import build_graph
from resolve.graph.prompts import HANDOFF_MESSAGE
from resolve.graph.routing import KeywordRouter, LLMRouter, Triage


def triage(text: str, previous=None) -> Triage:
    return asyncio.run(KeywordRouter().triage([HumanMessage(text)], previous))


def route(text: str, previous=None) -> str:
    return triage(text, previous).route


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("How do I reset my password?", "knowledge"),
        ("What is your refund policy for yearly plans?", "knowledge"),
        ("Can I get my money back on an annual plan?", "knowledge"),
        ("What's the status of NW-1001?", "account"),
        ("I'm ava@acme.test, which plan am I on?", "account"),
        ("Why was my card charged twice?", "account"),
        ("I want a refund for NW-1001", "action"),
        ("Please refund my last payment", "action"),
        ("Could you process my money back request", "action"),
    ],
)
def test_keyword_router(text, expected):
    assert route(text) == expected


def test_short_follow_ups_stay_with_the_previous_agent():
    assert route("yes please", previous="action") == "action"
    assert route("yes please") == "knowledge"
    assert route("How do I export my data from the workspace?", previous="action") == "knowledge"


class Structured:
    def __init__(self, result):
        self.result = result

    async def ainvoke(self, messages):
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def llm_router(result) -> LLMRouter:
    router = LLMRouter.__new__(LLMRouter)
    router.model = Structured(result)
    router.fallback = KeywordRouter()
    return router


@pytest.mark.parametrize(
    ("text", "intent", "sentiment", "escalate"),
    [
        ("How do I invite a teammate?", "how_to", "neutral", False),
        ("How much does the Team plan cost?", "pricing", "neutral", False),
        ("What's the status of NW-1001?", "order_status", "neutral", False),
        ("I want a refund for NW-1001, you charged me twice", "refund_request", "negative", False),
        ("Thanks, that was great", "how_to", "positive", False),
        ("This is ridiculous, let me talk to a real person!!", "human_request", "frustrated", True),
        ("I think my account was hacked", "human_request", "neutral", True),
        ("I'll file a chargeback with my bank", "human_request", "neutral", True),
    ],
)
def test_keyword_triage(text, intent, sentiment, escalate):
    result = triage(text)
    assert (result.intent, result.sentiment, result.escalate) == (intent, sentiment, escalate)


def test_llm_router_uses_the_structured_decision():
    decision = Triage(route="action", intent="refund_request", sentiment="neutral",
                      escalate=False, reason="Confirms the refund offered earlier.")
    messages = [HumanMessage("Refund NW-1001?"), AIMessage("Shall I request it?"), HumanMessage("ok")]
    assert asyncio.run(llm_router(decision).triage(messages, None)) == decision


def test_llm_router_falls_back_to_keywords():
    messages = [HumanMessage("What's the status of NW-1001?")]
    assert asyncio.run(llm_router(RuntimeError("down")).triage(messages, None)).route == "account"


def test_triage_schema_is_strict_json():
    schema = Triage.model_json_schema()
    assert set(schema["required"]) == {"route", "intent", "sentiment", "escalate", "reason"}


def run_graph(question: str, *replies: AIMessage, retriever_provider):
    repository = InMemoryAccountRepository()

    async def provide_repository():
        return repository

    graph = build_graph(
        scripted(*replies),
        retriever_provider=retriever_provider,
        account_repository_provider=provide_repository,
    )
    return asyncio.run(graph.ainvoke({"messages": [("user", question)]}))


def test_supervisor_sends_account_questions_to_the_account_agent(retriever_provider):
    state = run_graph(
        "What's the status of NW-1001? I'm ava@acme.test",
        AIMessage(content="", tool_calls=[{
            "name": "get_order", "args": {"email": "ava@acme.test", "order_id": "NW-1001"},
            "id": "c1",
        }]),
        AIMessage(content="It is paid."),
        retriever_provider=retriever_provider,
    )
    assert state["route"] == "account"
    assert "NW-1001: Team (yearly)" in next(
        m.content for m in state["messages"] if isinstance(m, ToolMessage)
    )


def test_agents_cannot_run_tools_they_were_not_given(retriever_provider):
    state = run_graph(
        "How do refunds work?",  # knowledge agent: search only
        AIMessage(content="", tool_calls=[{
            "name": "request_refund",
            "args": {"email": "ava@acme.test", "order_id": "NW-1001", "reason": "x"},
            "id": "c1",
        }]),
        AIMessage(content="Sorry."),
        retriever_provider=retriever_provider,
    )
    assert state["route"] == "knowledge"
    tool_message = next(m for m in state["messages"] if isinstance(m, ToolMessage))
    assert tool_message.status == "error"
    assert "request_refund is not a valid tool" in tool_message.content


def test_action_agent_can_request_a_refund(retriever_provider):
    state = run_graph(
        "I want a refund for NW-1011, I was charged twice. ben@brightlabs.test",
        AIMessage(content="", tool_calls=[{
            "name": "request_refund",
            "args": {"email": "ben@brightlabs.test", "order_id": "NW-1011", "reason": "Duplicate"},
            "id": "c1",
        }]),
        AIMessage(content="Done, your refund was approved."),
        retriever_provider=retriever_provider,
    )
    assert state["route"] == "action"
    assert "was approved" in next(m.content for m in state["messages"] if isinstance(m, ToolMessage))


def test_escalation_hands_off_without_calling_an_agent(retriever_provider):
    state = run_graph(
        "My account was hacked, I need a human now",
        retriever_provider=retriever_provider,
    )
    assert state["escalated"] is True
    assert state["triage"]["intent"] == "human_request"
    assert state["messages"][-1].content == HANDOFF_MESSAGE
