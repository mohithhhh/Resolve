"""Triage: the supervisor's structured decision for each turn.

Route (which agent handles the turn):
- knowledge: how-to questions and policies, answered from the help center
- account:   questions about the customer's own account, orders or subscription
- action:    the customer wants something done (a refund)

It also labels the intent and sentiment, and decides whether to escalate to a human.

The LLM version reads the recent conversation (`TRIAGE=llm`, the default). The keyword
version needs no model and is used for tests and keyless runs (`TRIAGE=keyword`).
"""

import logging
import re
from typing import Literal, Protocol

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

Route = Literal["knowledge", "account", "action"]
ROUTES: tuple[Route, ...] = ("knowledge", "account", "action")
Intent = Literal[
    "how_to", "pricing", "policy", "order_status", "billing", "account_info",
    "refund_request", "human_request", "complaint", "other",
]
Sentiment = Literal["positive", "neutral", "negative", "frustrated"]


class Triage(BaseModel):
    """How to handle the customer's latest message."""

    route: Route = Field(description="knowledge, account or action")
    intent: Intent = Field(description="What the customer wants.")
    sentiment: Sentiment = Field(description="The customer's mood in the latest message.")
    escalate: bool = Field(
        description="True if a human should take over: the customer asks for a person, "
        "mentions legal action, a chargeback or a security incident, or is frustrated "
        "after the assistant failed to help."
    )
    reason: str = Field(description="One short sentence explaining the decision.")


class Router(Protocol):
    async def triage(self, messages: list[BaseMessage], previous: Route | None) -> Triage: ...


_ORDER_ID = re.compile(r"\bnw-\d+\b")
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")
_ACCOUNT = re.compile(
    r"\bmy (order|orders|account|plan|subscription|invoice|payment|card|charge|bill|seats?)\b"
)
_ACTION = re.compile(
    r"\b(i want|i'd like|i would like|please|can you|could you|request|process|issue)\b"
    r".*\b(refund|money back|reimburse)"
    r"|\brefund (my|me|it|this|that|order|nw-)"
)
_FOLLOW_UP_WORDS = 4
# "How do I cancel my subscription?" asks how something works, not about this account.
_HOW_TO = re.compile(r"^(how (do|can|would) i|where (do|can) i|why can'?t i|can i|is it possible)\b")
_ESCALATE = re.compile(
    r"\b(human|real person|speak to (someone|a person)|talk to (someone|a person)|manager|"
    r"lawyer|legal action|sue|chargeback|dispute the charge|hacked|compromised|fraud)\b"
)
_FRUSTRATED = re.compile(
    r"\b(ridiculous|terrible|worst|furious|angry|unacceptable|useless|fed up)\b|!!"
)
_NEGATIVE = re.compile(
    r"\b(not working|doesn't work|broken|problem|issue|disappointed|annoyed|can't|cannot|"
    r"unable|wrong|twice|failed)\b"
)
_POSITIVE = re.compile(r"\b(thanks|thank you|great|love|awesome|perfect|appreciate)\b")


def _latest_text(messages: list[BaseMessage]) -> str:
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return str(message.text)
    return ""


class KeywordRouter:
    async def triage(self, messages: list[BaseMessage], previous: Route | None) -> Triage:
        text = _latest_text(messages).lower()
        route = self._route(text, previous)
        sentiment: Sentiment = (
            "frustrated" if _FRUSTRATED.search(text)
            else "negative" if _NEGATIVE.search(text)
            else "positive" if _POSITIVE.search(text)
            else "neutral"
        )
        escalate = bool(_ESCALATE.search(text))
        intent: Intent = (
            "human_request" if escalate
            else "refund_request" if route == "action"
            else "order_status" if route == "account" and _ORDER_ID.search(text)
            else "account_info" if route == "account"
            else "pricing" if re.search(r"\b(price|pricing|cost|plans?)\b", text)
            else "how_to"
        )
        reason = (
            "Asked for a person or raised a security, legal or payment dispute."
            if escalate
            else f"Keyword rules matched the {route} agent."
        )
        return Triage(route=route, intent=intent, sentiment=sentiment, escalate=escalate,
                      reason=reason)

    @staticmethod
    def _route(text: str, previous: Route | None) -> Route:
        if _ACTION.search(text):
            return "action"
        if _ORDER_ID.search(text) or _EMAIL.search(text):
            return "account"
        if _ACCOUNT.search(text) and not _HOW_TO.search(text):
            return "account"
        # Short follow-ups ("yes please", "go ahead") stay with the previous agent.
        if previous and len(text.split()) <= _FOLLOW_UP_WORDS:
            return previous
        return "knowledge"


ROUTER_PROMPT = """You route a customer-support conversation for Northwind Cloud, a \
project-management SaaS, to one of three agents. Decide from the customer's latest message, \
using earlier messages for context (for example "yes, do it" after a refund was offered).

- knowledge: how the product works, plans, prices and policies (including what the refund \
policy is). No account data needed.
- account: questions about the customer's own account, orders, payments or subscription.
- action: the customer wants something done on their account, such as a refund.

Also label the intent and sentiment, and set escalate=true when a human should take over: \
the customer asks for a person, mentions legal action, a chargeback or a security incident \
(for example a hacked account), or is clearly frustrated after the assistant failed to help."""


def _transcript(messages: list[BaseMessage], limit: int = 6) -> str:
    lines = []
    for message in messages:
        if isinstance(message, HumanMessage):
            lines.append(f"Customer: {message.text}")
        elif isinstance(message, AIMessage) and str(message.text):
            lines.append(f"Assistant: {message.text}")
    return "\n".join(lines[-limit:])


class LLMRouter:
    def __init__(self, model: BaseChatModel) -> None:
        self.model = model.with_structured_output(Triage, method="json_schema")
        self.fallback = KeywordRouter()

    async def triage(self, messages: list[BaseMessage], previous: Route | None) -> Triage:
        try:
            return await self.model.ainvoke(
                [SystemMessage(ROUTER_PROMPT), HumanMessage(_transcript(messages))]
            )
        except Exception:
            logger.exception("LLM triage failed; using the keyword rules")
            return await self.fallback.triage(messages, previous)


def default_router(model: BaseChatModel) -> Router:
    from resolve.config import get_settings

    if get_settings().triage == "keyword":
        return KeywordRouter()
    return LLMRouter(model)
