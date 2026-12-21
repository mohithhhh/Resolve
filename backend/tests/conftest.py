import asyncio

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

from resolve.agent import get_agent
from resolve.graph import build_graph
from resolve.main import app
from resolve.rag.documents import load_chunks
from resolve.rag.embeddings import HashingEmbeddings
from resolve.rag.rerank import LexicalReranker
from resolve.rag.retriever import HybridRetriever
from resolve.rag.store import InMemoryKnowledgeStore


@pytest.fixture(scope="session")
def retriever() -> HybridRetriever:
    """In-memory retriever over the real help articles, with no external services."""
    embeddings = HashingEmbeddings()
    store = asyncio.run(InMemoryKnowledgeStore.from_chunks(load_chunks(), embeddings))
    return HybridRetriever(store=store, embeddings=embeddings, reranker=LexicalReranker())


@pytest.fixture(scope="session")
def retriever_provider(retriever):
    async def provide():
        return retriever

    return provide


@pytest.fixture(autouse=True)
def _no_tracing(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGSMITH_TRACING"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def make_client(retriever_provider):
    """Return a factory that builds a TestClient backed by the given chat model."""

    def _make(model) -> TestClient:
        graph = build_graph(
            model, checkpointer=InMemorySaver(), retriever_provider=retriever_provider
        )
        app.dependency_overrides[get_agent] = lambda: graph
        return TestClient(app)

    yield _make
    app.dependency_overrides.clear()
