"""The supervisor's routing decision: which agent handles this turn.

- knowledge: how-to questions and policies, answered from the help center
- account:   questions about the customer's own account, orders or subscription
- action:    the customer wants something done (a refund)

The LLM router reads the recent conversation (`TRIAGE=llm`, the default). The keyword
router needs no model and is used for tests and keyless runs (`TRIAGE=keyword`).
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


class Router(Protocol):
    async def route(self, messages: list[BaseMessage], previous: Route | None) -> Route: ...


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


def _latest_text(messages: list[BaseMessage]) -> str:
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return str(message.text)
    return ""


class KeywordRouter:
    async def route(self, messages: list[BaseMessage], previous: Route | None) -> Route:
        text = _latest_text(messages).lower()
        if _ACTION.search(text):
            return "action"
        if _ORDER_ID.search(text) or _EMAIL.search(text) or _ACCOUNT.search(text):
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
- action: the customer wants something done on their account, such as a refund."""


class RouteDecision(BaseModel):
    """Which agent should handle the customer's latest message."""

    route: Route = Field(description="knowledge, account or action")
    reason: str = Field(description="One short sentence explaining the choice.")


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
        self.model = model.with_structured_output(RouteDecision, method="json_schema")
        self.fallback = KeywordRouter()

    async def route(self, messages: list[BaseMessage], previous: Route | None) -> Route:
        try:
            decision = await self.model.ainvoke(
                [SystemMessage(ROUTER_PROMPT), HumanMessage(_transcript(messages))]
            )
            return decision.route
        except Exception:
            logger.exception("LLM routing failed; using the keyword router")
            return await self.fallback.route(messages, previous)


def default_router(model: BaseChatModel) -> Router:
    from resolve.config import get_settings

    if get_settings().triage == "keyword":
        return KeywordRouter()
    return LLMRouter(model)
