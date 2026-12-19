import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

from resolve.agent import get_agent
from resolve.graph import build_graph
from resolve.main import app


@pytest.fixture(autouse=True)
def _no_tracing(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGSMITH_TRACING"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def make_client():
    """Return a factory that builds a TestClient backed by the given chat model."""

    def _make(model) -> TestClient:
        graph = build_graph(model, checkpointer=InMemorySaver())
        app.dependency_overrides[get_agent] = lambda: graph
        return TestClient(app)

    yield _make
    app.dependency_overrides.clear()
