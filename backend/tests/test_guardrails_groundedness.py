import asyncio

from langchain_core.messages import AIMessage

from resolve.graph.prompts import UNGROUNDED_MESSAGE
from resolve.guardrails.groundedness import (
    LexicalGroundednessChecker,
    LLMGroundednessChecker,
    facts,
)
from tests.fakes import scripted
from tests.test_api import parse_events, tool_call

CONTEXTS = [
    "[1] Refund policy › Yearly plans (billing/refund-policy)\n"
    "Yearly plans can be refunded within 14 days of payment. Pro costs $29 per month.",
    "Order NW-1001: Team (yearly), $480.00, paid on 2026-12-18. Customer ava@acme.test",
]


def check(answer, checker=None, question="How do refunds work?"):
    return asyncio.run((checker or LexicalGroundednessChecker()).check(question, answer, CONTEXTS))


def test_facts_ignore_citations_and_list_numbers():
    assert facts("1. Open Billing [2]\n2. Pick a plan for $29 within 14 days.") == ["$29", "14"]


def test_supported_facts_pass():
    assert check("Yearly plans can be refunded within 14 days [1].").grounded
    assert check("Your order NW-1001 for $480 was paid on 2026-12-18.").grounded
    assert check("I can help with that. What's your email?").grounded
    assert check("You said 25 seats.", question="We have 25 seats").grounded


def test_invented_facts_are_reported():
    result = check("Refunds are possible within 30 days, and NW-1009 was refunded.")
    assert not result.grounded
    assert result.unsupported == ["30", "NW-1009"]
    assert check("Pro is $29 a month, so you save 17% yearly.").unsupported == ["17%"]


class Checker:
    def __init__(self, claims=None, error=False):
        self.claims, self.error = claims or [], error

    def with_structured_output(self, schema, **kwargs):
        outer = self

        class Runnable:
            async def ainvoke(self, prompt):
                if outer.error:
                    raise RuntimeError("down")
                assert "Sources:" in prompt
                return schema(unsupported_claims=outer.claims)

        return Runnable()


def test_llm_checker_and_its_fallback():
    result = check("Refunds take 5 days.", LLMGroundednessChecker(Checker(["Refunds take 5 days"])))
    assert result.unsupported == ["Refunds take 5 days"]
    assert check("Within 14 days.", LLMGroundednessChecker(Checker([]))).grounded
    assert not check("Within 30 days.", LLMGroundednessChecker(Checker(error=True))).grounded


QUESTION = "How long do I have to get a refund on a yearly plan?"


def search():
    return tool_call("search_help_center", query="yearly plan refund window")


def test_ungrounded_answer_is_retracted_and_retried(make_client):
    model = scripted(search(), AIMessage(content="You have 30 days [1]."),
                     AIMessage(content="You have 14 days from payment [1]."))
    client = make_client(model)

    events = parse_events(client.post(
        "/api/chat", json={"thread_id": "thread-grnd-1", "message": QUESTION}).text)

    names = [name for name, _ in events]
    assert names.count("retract") == 1
    assert events[names.index("retract")][1] == {"unsupported": ["30"]}
    after = "".join(d["text"] for n, d in events[names.index("retract"):] if n == "token")
    assert after == "You have 14 days from payment [1]."
    assert "30" in str(model.calls[-1][0].content)  # the retry was told what was wrong

    history = client.get("/api/threads/thread-grnd-1").json()["messages"]
    answers = [m["content"] for m in history if m["role"] == "assistant"]
    assert answers == ["You have 14 days from payment [1]."]


def test_answer_that_stays_ungrounded_is_replaced(make_client):
    model = scripted(search(), AIMessage(content="You have 30 days."),
                     AIMessage(content="You have 60 days."))
    client = make_client(model)

    events = parse_events(client.post(
        "/api/chat", json={"thread_id": "thread-grnd-2", "message": QUESTION}).text)

    assert [name for name, _ in events].count("retract") == 2
    names = [name for name, _ in events]
    last_retract = len(names) - 1 - names[::-1].index("retract")
    streamed = "".join(d["text"] for n, d in events[last_retract:] if n == "token")
    assert streamed == UNGROUNDED_MESSAGE
    history = client.get("/api/threads/thread-grnd-2").json()["messages"]
    assert [m["content"] for m in history if m["role"] == "assistant"] == [UNGROUNDED_MESSAGE]


def test_answers_without_tool_results_are_not_checked(make_client):
    client = make_client(scripted(AIMessage(content="Our Pro plan is $99.")))
    events = parse_events(client.post(
        "/api/chat", json={"thread_id": "thread-grnd-3", "message": "hello there"}).text)
    assert "retract" not in [name for name, _ in events]
