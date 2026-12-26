import asyncio

import httpx
import pytest
from langchain_core.messages import AIMessage

from resolve import ratelimit
from resolve.config import get_settings
from tests.fakes import ScriptedChatModel


def chatty():
    from itertools import cycle

    return ScriptedChatModel(replies=cycle([AIMessage(content="Hi!")]), calls=[])


def limit(monkeypatch, per_minute, per_day=200):
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", str(per_minute))
    monkeypatch.setenv("RATE_LIMIT_PER_DAY", str(per_day))
    get_settings.cache_clear()
    ratelimit.reset_counter()


def send(client, ip="203.0.113.7", thread="thread-rl-1"):
    return client.post("/api/chat", json={"thread_id": thread, "message": "hello"},
                       headers={"X-Forwarded-For": f"{ip}, 10.0.0.1"})


def test_chat_is_limited_per_client(make_client, monkeypatch):
    limit(monkeypatch, per_minute=3)
    client = make_client(chatty())
    assert [send(client).status_code for _ in range(3)] == [200, 200, 200]
    blocked = send(client)
    assert blocked.status_code == 429
    assert 0 < int(blocked.headers["Retry-After"]) <= 60
    assert "Too many messages" in blocked.json()["detail"]
    assert send(client, ip="198.51.100.9").status_code == 200  # someone else is fine


def test_daily_limit(make_client, monkeypatch):
    limit(monkeypatch, per_minute=100, per_day=2)
    client = make_client(chatty())
    assert [send(client).status_code for _ in range(3)] == [200, 200, 429]
    assert "hours" in send(client).json()["detail"]


def test_ratings_get_more_room_and_limits_can_be_turned_off(make_client, monkeypatch):
    assert [w.limit for w in ratelimit.windows("chat")] == [1000, 200]
    assert [w.limit for w in ratelimit.windows("feedback")] == [3000, 600]
    limit(monkeypatch, per_minute=1)
    monkeypatch.setenv("RATE_LIMIT_ENABLED", "false")
    get_settings.cache_clear()
    client = make_client(chatty())
    assert [send(client).status_code for _ in range(3)] == [200, 200, 200]


def test_memory_counter_window_expires(monkeypatch):
    counter = ratelimit.MemoryCounter()
    now = [1000.0]
    monkeypatch.setattr(ratelimit.time, "monotonic", lambda: now[0])
    assert [asyncio.run(counter.hit("k", 60)) for _ in range(3)] == [1, 2, 3]
    now[0] += 61
    assert asyncio.run(counter.hit("k", 60)) == 1


def test_upstash_counter_uses_one_pipeline_call():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((str(request.url), request.headers["authorization"], request.read()))
        return httpx.Response(200, json=[{"result": 4}, {"result": 1}])

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    counter = ratelimit.UpstashCounter("https://example.upstash.io/", "tok", client)
    assert asyncio.run(counter.hit("resolve:rl:x", 60)) == 4
    url, auth, body = seen[0]
    assert url == "https://example.upstash.io/pipeline" and auth == "Bearer tok"
    assert body == b'[["INCR","resolve:rl:x"],["EXPIRE","resolve:rl:x","60","NX"]]'


def test_upstash_is_used_when_configured_and_outages_fail_open(make_client, monkeypatch):
    monkeypatch.setenv("UPSTASH_REDIS_REST_URL", "https://example.upstash.io")
    monkeypatch.setenv("UPSTASH_REDIS_REST_TOKEN", "tok")
    limit(monkeypatch, per_minute=1)
    assert isinstance(ratelimit.get_counter(), ratelimit.UpstashCounter)

    class Down:
        async def hit(self, key, seconds):
            raise httpx.ConnectError("unreachable")

    monkeypatch.setattr(ratelimit, "_counter", Down())
    client = make_client(chatty())
    assert [send(client).status_code for _ in range(3)] == [200, 200, 200]


@pytest.mark.parametrize(("seconds", "text"), [(30, "30 seconds"), (600, "10 minutes"),
                                               (36_000, "10 hours")])
def test_wait_wording(seconds, text):
    assert ratelimit._human(seconds) == text
