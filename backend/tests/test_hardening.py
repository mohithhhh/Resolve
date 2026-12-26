from fastapi import APIRouter

from resolve.hardening import MAX_BODY_BYTES
from tests.fakes import scripted


def test_security_headers_on_every_api_response(make_client):
    client = make_client(scripted())
    response = client.get("/api/health")
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["cache-control"] == "no-store"
    assert client.get("/api/nothing-here").headers["x-content-type-options"] == "nosniff"


def test_oversized_requests_are_refused(make_client):
    client = make_client(scripted())
    body = '{"thread_id": "thread-big-1", "message": "' + "a" * MAX_BODY_BYTES + '"}'
    response = client.post("/api/chat", content=body, headers={"Content-Type": "application/json"})
    assert response.status_code == 413
    assert response.headers["x-frame-options"] == "DENY"


def test_streamed_oversized_body_is_refused(make_client):
    client = make_client(scripted())

    def chunks():
        for _ in range(5):
            yield b"a" * (MAX_BODY_BYTES // 4)

    response = client.post("/api/chat", content=chunks(),
                           headers={"Content-Type": "application/json"})
    assert response.status_code == 413


def test_unexpected_errors_do_not_leak_details(make_client):
    from fastapi.testclient import TestClient

    client = make_client(scripted())
    router = APIRouter()

    @router.get("/api/boom")
    async def boom() -> None:
        raise RuntimeError("database password is hunter2")

    client.app.include_router(router)
    response = TestClient(client.app, raise_server_exceptions=False).get("/api/boom")
    assert response.status_code == 500
    assert "hunter2" not in response.text and "try again" in response.json()["detail"]


def test_cors_allows_only_the_methods_and_headers_used(make_client):
    client = make_client(scripted())
    preflight = client.options("/api/chat", headers={
        "Origin": "http://localhost:5173",
        "Access-Control-Request-Method": "PUT",
    })
    assert preflight.status_code == 400
    ok = client.options("/api/chat", headers={
        "Origin": "http://localhost:5173",
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "content-type",
    })
    assert ok.status_code == 200
