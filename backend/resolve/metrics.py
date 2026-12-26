"""Per-turn metrics for the admin dashboard: latency, tokens, cost, route and guardrails.

Every chat turn is recorded in the LangGraph store under ("metrics", "turns"), keyed by its
trace id. Token usage is counted across every model call in the turn (agents, triage,
grading and guardrail checks) and priced with MODEL_PRICES, so cost per conversation is an
estimate made in the app: Langfuse shows the billed numbers when it is on.
"""

import json
import math
from collections import Counter, defaultdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from langchain_core.callbacks import UsageMetadataCallbackHandler
from langgraph.store.base import BaseStore

from resolve.config import get_settings

NAMESPACE = ("metrics", "turns")
EVAL_HISTORY = Path(__file__).resolve().parents[2] / "evals" / "history.jsonl"

# US dollars per million tokens (input, output), first-party API prices of 2026-12.
# Cache reads cost a tenth of the input price and cache writes 1.25 times it.
MODEL_PRICES: dict[str, tuple[float, float]] = {
    "claude-opus-5-6": (4.00, 20.00),
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-6": (2.00, 10.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}


def price_for(model: str) -> tuple[float, float]:
    """Prices for a model id (with or without a provider prefix); settings override them."""
    settings = get_settings()
    if settings.llm_input_price is not None and settings.llm_output_price is not None:
        return settings.llm_input_price, settings.llm_output_price
    name = model.split(":")[-1]
    for known, prices in MODEL_PRICES.items():
        if name.startswith(known):
            return prices
    return (0.0, 0.0)


def usage_cost(usage: dict[str, dict[str, Any]], default_model: str) -> dict[str, float]:
    """Tokens and estimated dollars from a UsageMetadataCallbackHandler's usage_metadata."""
    totals = {"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}
    for model, data in usage.items():
        input_price, output_price = price_for(model or default_model)
        details = data.get("input_token_details") or {}
        cache_read = details.get("cache_read") or 0
        cache_write = details.get("cache_creation") or 0
        fresh = max(data.get("input_tokens", 0) - cache_read - cache_write, 0)
        output = data.get("output_tokens", 0)
        totals["input_tokens"] += data.get("input_tokens", 0)
        totals["output_tokens"] += output
        totals["cost_usd"] += (
            fresh * input_price + cache_read * input_price * 0.1
            + cache_write * input_price * 1.25 + output * output_price
        ) / 1_000_000
    return totals


class TurnRecorder:
    """Collects what happens in one chat turn; `finish` saves it."""

    def __init__(self, thread_id: str, trace_id: str) -> None:
        self.thread_id = thread_id
        self.trace_id = trace_id
        self.started = datetime.now(UTC)
        self.usage = UsageMetadataCallbackHandler()
        self.route: str | None = None
        self.intent: str | None = None
        self.escalated = False
        self.guardrails: list[str] = []
        self.paused = False
        self.error = False

    async def finish(self, store: BaseStore) -> dict[str, Any]:
        latency_ms = (datetime.now(UTC) - self.started).total_seconds() * 1000
        record = {
            "thread_id": self.thread_id,
            "at": self.started.isoformat(),
            "latency_ms": round(latency_ms),
            "route": "handoff" if self.escalated else self.route,
            "intent": self.intent,
            "guardrails": self.guardrails,
            "paused": self.paused,
            "error": self.error,
            **usage_cost(self.usage.usage_metadata, get_settings().llm_model),
        }
        await store.aput(NAMESPACE, self.trace_id, record)
        return record


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, math.ceil(q * len(ordered)) - 1)]


def eval_history(path: Path = EVAL_HISTORY) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


async def dashboard(store: BaseStore, days: int = 14) -> dict[str, Any]:
    """Everything the admin dashboard shows, for the last `days` days."""
    since = datetime.now(UTC) - timedelta(days=days)
    items = await store.asearch(NAMESPACE, limit=10_000)
    turns = [i.value for i in items if datetime.fromisoformat(i.value["at"]) >= since]
    turns.sort(key=lambda t: t["at"])

    conversations: dict[str, float] = defaultdict(float)
    by_day: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for turn in turns:
        conversations[turn["thread_id"]] += turn["cost_usd"]
        by_day[turn["at"][:10]].append(turn)

    ratings = [item.value for item in await store.asearch(("feedback",), limit=10_000)
               if datetime.fromisoformat(item.value["created_at"]) >= since]
    latencies = [t["latency_ms"] for t in turns if not t["error"]]
    total_cost = sum(t["cost_usd"] for t in turns)
    up = sum(1 for r in ratings if r["score"] > 0)

    return {
        "days": days,
        "totals": {
            "conversations": len(conversations),
            "turns": len(turns),
            "cost_usd": round(total_cost, 4),
            "cost_per_conversation_usd": (
                round(total_cost / len(conversations), 4) if conversations else None
            ),
            "latency_ms_p50": _percentile(latencies, 0.5),
            "latency_ms_p95": _percentile(latencies, 0.95),
            "input_tokens": sum(t["input_tokens"] for t in turns),
            "output_tokens": sum(t["output_tokens"] for t in turns),
            "errors": sum(1 for t in turns if t["error"]),
        },
        "daily": [
            {
                "date": day,
                "conversations": len({t["thread_id"] for t in day_turns}),
                "turns": len(day_turns),
                "cost_usd": round(sum(t["cost_usd"] for t in day_turns), 4),
                "latency_ms_p50": _percentile([t["latency_ms"] for t in day_turns], 0.5),
                "latency_ms_p95": _percentile([t["latency_ms"] for t in day_turns], 0.95),
            }
            for day, day_turns in sorted(by_day.items())
        ],
        "routes": dict(Counter(t["route"] or "none" for t in turns)),
        "guardrails": dict(Counter(g for t in turns for g in t["guardrails"])),
        "feedback": {
            "up": up,
            "down": len(ratings) - up,
            "satisfaction": round(up / len(ratings), 3) if ratings else None,
        },
        "evals": eval_history(),
        "recent": list(reversed(turns[-10:])),
    }
