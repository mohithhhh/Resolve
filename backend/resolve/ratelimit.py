"""Rate limiting for the public endpoints, with Upstash Redis or in memory.

Each client (by IP address) gets a fixed number of requests per minute and per day for each
limited action. With UPSTASH_REDIS_REST_URL and UPSTASH_REDIS_REST_TOKEN set, the counters
live in Upstash Redis, shared by every serverless instance; without them they live in this
process, which is enough for local development. If Upstash can't be reached, requests are
let through rather than failing the app.
"""

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Protocol

import httpx
from fastapi import HTTPException, Request

from resolve.config import get_settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Window:
    name: str
    seconds: int
    limit: int


class Counter(Protocol):
    async def hit(self, key: str, seconds: int) -> int:
        """Count one request in the window and return the count so far."""
        ...


class MemoryCounter:
    def __init__(self) -> None:
        self._counts: dict[str, tuple[float, int]] = {}
        self._lock = asyncio.Lock()

    async def hit(self, key: str, seconds: int) -> int:
        async with self._lock:
            now = time.monotonic()
            expires, count = self._counts.get(key, (now + seconds, 0))
            if now >= expires:
                expires, count = now + seconds, 0
            self._counts[key] = (expires, count + 1)
            if len(self._counts) > 50_000:  # drop expired windows now and then
                self._counts = {k: v for k, v in self._counts.items() if v[0] > now}
            return count + 1


class UpstashCounter:
    """INCR plus EXPIRE NX in one pipeline call to the Upstash REST API."""

    def __init__(self, url: str, token: str, client: httpx.AsyncClient | None = None) -> None:
        self.url = url.rstrip("/")
        self.token = token
        self.client = client or httpx.AsyncClient(timeout=2.0)

    async def hit(self, key: str, seconds: int) -> int:
        response = await self.client.post(
            f"{self.url}/pipeline",
            headers={"Authorization": f"Bearer {self.token}"},
            json=[["INCR", key], ["EXPIRE", key, str(seconds), "NX"]],
        )
        response.raise_for_status()
        return int(response.json()[0]["result"])


_counter: Counter | None = None


def get_counter() -> Counter:
    global _counter
    if _counter is None:
        settings = get_settings()
        if settings.upstash_redis_rest_url and settings.upstash_redis_rest_token:
            _counter = UpstashCounter(settings.upstash_redis_rest_url,
                                      settings.upstash_redis_rest_token)
        else:
            _counter = MemoryCounter()
    return _counter


def reset_counter() -> None:
    global _counter
    _counter = None


def client_ip(request: Request) -> str:
    """The caller's IP: the first X-Forwarded-For hop (set by Vercel), else the socket peer."""
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded.split(",")[0].strip():
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def windows(action: str) -> list[Window]:
    settings = get_settings()
    per_minute = settings.rate_limit_per_minute
    per_day = settings.rate_limit_per_day
    if action != "chat":  # cheap actions (ratings) get more room
        per_minute, per_day = per_minute * 3, per_day * 3
    return [w for w in (Window("minute", 60, per_minute), Window("day", 86_400, per_day))
            if w.limit > 0]


def rate_limit(action: str):
    """A FastAPI dependency that answers 429 once a client is over its limit."""

    async def check(request: Request) -> None:
        if not get_settings().rate_limit_enabled:
            return
        ip = client_ip(request)
        for window in windows(action):
            bucket = int(time.time() // window.seconds)
            key = f"resolve:rl:{action}:{window.name}:{ip}:{bucket}"
            try:
                count = await get_counter().hit(key, window.seconds)
            except Exception:  # never take the app down with the limiter
                logger.exception("Rate limiter unavailable; letting the request through")
                return
            if count > window.limit:
                retry = window.seconds - int(time.time()) % window.seconds
                raise HTTPException(
                    status_code=429,
                    detail=f"Too many messages. Please wait {_human(retry)} and try again.",
                    headers={"Retry-After": str(retry)},
                )

    return check


def _human(seconds: int) -> str:
    if seconds < 90:
        return f"{seconds} seconds"
    if seconds < 5400:
        return f"{round(seconds / 60)} minutes"
    return f"{round(seconds / 3600)} hours"
