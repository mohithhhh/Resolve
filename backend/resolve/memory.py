"""Long-term customer memory, kept across conversations with the LangGraph store.

Each browser sends a random `user_id`. Under ("customers", user_id) the store keeps:

- profile: the email and name of the account the customer was helped with. It is saved
  only after an account tool found that account, never just because someone typed an email.
- history: the last few things they asked about (date, intent, a short excerpt).

The next conversation starts with this in the system prompt, so a returning customer
doesn't have to repeat their email. Postgres-backed when `DATABASE_URL` is set.
"""

import asyncio
import logging
import re
from datetime import UTC, datetime
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

from resolve.db import get_pool

logger = logging.getLogger(__name__)

NAMESPACE = "customers"
MAX_HISTORY = 5
EXCERPT_CHARS = 140
ACCOUNT_TOOLS = frozenset({"lookup_customer", "list_orders", "get_order", "request_refund"})
_CUSTOMER_LINE = re.compile(r"^Customer \S+: (?P<name>.+?) <(?P<email>[^>]+)>")


def namespace(user_id: str) -> tuple[str, str]:
    return (NAMESPACE, user_id)


async def load(store: BaseStore, user_id: str) -> dict[str, Any]:
    profile = await store.aget(namespace(user_id), "profile")
    history = await store.aget(namespace(user_id), "history")
    return {
        "profile": profile.value if profile else None,
        "history": history.value.get("items", []) if history else [],
    }


def describe(memory: dict[str, Any]) -> str:
    """Memory as text for the system prompt; empty if there is nothing to say."""
    lines = []
    profile = memory.get("profile")
    if profile:
        name = f" ({profile['name']})" if profile.get("name") else ""
        lines.append(f"- Account email: {profile['email']}{name}")
    for item in memory.get("history", []):
        lines.append(f"- {item['date']}: {item['intent'].replace('_', ' ')}: \"{item['excerpt']}\"")
    return "\n".join(lines)


def learned_profile(turn: list[BaseMessage]) -> dict[str, str] | None:
    """The account an account tool successfully looked up during this turn, if any."""
    calls = {
        call["id"]: call
        for message in turn
        if isinstance(message, AIMessage)
        for call in message.tool_calls
        if call["name"] in ACCOUNT_TOOLS and call["args"].get("email")
    }
    profile = None
    for message in turn:
        if not isinstance(message, ToolMessage) or message.tool_call_id not in calls:
            continue
        text = str(message.text)
        if message.status == "error" or text.startswith("No "):
            continue  # unknown email or someone else's order
        match = _CUSTOMER_LINE.match(text)
        if match:
            profile = {"email": match["email"], "name": match["name"]}
        elif profile is None:
            profile = {"email": calls[message.tool_call_id]["args"]["email"].strip().lower()}
    return profile


async def remember_turn(
    store: BaseStore,
    user_id: str,
    turn: list[BaseMessage],
    question: str,
    intent: str,
    today: str | None = None,
) -> None:
    ns = namespace(user_id)
    profile = learned_profile(turn)
    if profile:
        existing = await store.aget(ns, "profile")
        if existing and existing.value.get("email") == profile["email"] and "name" not in profile:
            profile = {**existing.value, **profile}
        await store.aput(ns, "profile", profile)

    if question:
        excerpt = " ".join(question.split())
        if len(excerpt) > EXCERPT_CHARS:
            excerpt = excerpt[: EXCERPT_CHARS - 1].rstrip() + "…"
        item = {
            "date": today or datetime.now(UTC).date().isoformat(),
            "intent": intent,
            "excerpt": excerpt,
        }
        existing = await store.aget(ns, "history")
        items = existing.value.get("items", []) if existing else []
        await store.aput(ns, "history", {"items": [*items, item][-MAX_HISTORY:]})


async def forget(store: BaseStore, user_id: str) -> None:
    for key in ("profile", "history"):
        await store.adelete(namespace(user_id), key)


def latest_turn(messages: list[BaseMessage]) -> tuple[str, list[BaseMessage]]:
    """The customer's latest message and everything after it."""
    for index in range(len(messages) - 1, -1, -1):
        if isinstance(messages[index], HumanMessage):
            return str(messages[index].text), messages[index + 1 :]
    return "", messages


_store: BaseStore | None = None
_lock = asyncio.Lock()


async def get_store() -> BaseStore:
    global _store
    if _store is None:
        async with _lock:
            if _store is None:
                pool = await get_pool()
                if pool is None:
                    _store = InMemoryStore()
                else:
                    from langgraph.store.postgres.aio import AsyncPostgresStore

                    store = AsyncPostgresStore(pool)
                    await store.setup()
                    _store = store
    return _store


def reset_store() -> None:
    global _store
    _store = None
