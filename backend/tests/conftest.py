import asyncio

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from resolve.accounts.repository import InMemoryAccountRepository
from resolve.agent import get_agent
from resolve.config import get_settings
from resolve.graph import build_graph
from resolve.main import app
from resolve.memory import get_store
from resolve.rag.documents import load_chunks
from resolve.rag.embeddings import HashingEmbeddings
from resolve.rag.rerank import LexicalReranker
from resolve.rag.retriever import HybridRetriever
from resolve.rag.store import InMemoryKnowledgeStore
from resolve.ratelimit import reset_counter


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
def _offline_settings(monkeypatch: pytest.MonkeyPatch):
    """No tracing and no model calls for grading: tests run without any API keys."""
    for name in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGSMITH_TRACING"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("RAG_GRADING", "lexical")
    monkeypatch.setenv("TRIAGE", "keyword")
    monkeypatch.setenv("GROUNDEDNESS_CHECK", "lexical")
    for name in ("UPSTASH_REDIS_REST_URL", "UPSTASH_REDIS_REST_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "1000")
    get_settings.cache_clear()
    reset_counter()
    yield
    get_settings.cache_clear()
    reset_counter()


@pytest.fixture
def make_client(retriever_provider):
    """Return a factory that builds a TestClient backed by the given chat model."""

    def _make(model, repository=None, store=None) -> TestClient:
        repository = repository or InMemoryAccountRepository()
        store = store or InMemoryStore()

        async def provide_repository():
            return repository

        graph = build_graph(
            model,
            checkpointer=InMemorySaver(),
            retriever_provider=retriever_provider,
            account_repository_provider=provide_repository,
            store=store,
        )
        app.dependency_overrides[get_agent] = lambda: graph
        app.dependency_overrides[get_store] = lambda: store
        return TestClient(app)

    yield _make
    app.dependency_overrides.clear()
