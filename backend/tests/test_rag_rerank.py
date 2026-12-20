import asyncio
import json

import httpx
import pytest

from resolve.config import get_settings
from resolve.rag.documents import Chunk, load_chunks
from resolve.rag.embeddings import HashingEmbeddings
from resolve.rag.rerank import CohereReranker, LexicalReranker, get_reranker
from resolve.rag.retriever import HybridRetriever
from resolve.rag.store import InMemoryKnowledgeStore, ScoredChunk


def item(chunk_id: str, title: str, content: str) -> ScoredChunk:
    return ScoredChunk(Chunk(chunk_id, chunk_id, title, "c", "", content), 0.0)


CANDIDATES = [
    item("a", "Slack", "Connect Slack to a channel."),
    item("b", "Refund policy", "Yearly plans get a full refund within 14 days."),
    item("c", "Invoices", "Download invoices as PDF."),
]


def test_lexical_reranker_prefers_chunks_covering_the_question():
    reranked = asyncio.run(LexicalReranker().rerank("refund yearly plan", CANDIDATES, top_n=2))
    assert [r.chunk.id for r in reranked] == ["b", "a"]


def test_lexical_reranker_keeps_order_for_questions_without_keywords():
    reranked = asyncio.run(LexicalReranker().rerank("the and of", CANDIDATES, top_n=3))
    assert [r.chunk.id for r in reranked] == ["a", "b", "c"]


def test_reranking_lifts_the_pricing_article_into_the_top_results():
    embeddings = HashingEmbeddings()
    store = asyncio.run(InMemoryKnowledgeStore.from_chunks(load_chunks(), embeddings))
    question = "how many users does the Team plan allow"

    def sources(reranker):
        retriever = HybridRetriever(store=store, embeddings=embeddings, reranker=reranker, k=4)
        return [d.metadata["source"] for d in asyncio.run(retriever.ainvoke(question))]

    assert "billing/plans-and-pricing" not in sources(None)
    assert "billing/plans-and-pricing" in sources(LexicalReranker())


def cohere_client(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def test_cohere_reranker_uses_the_api_order_and_scores():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"results": [
            {"index": 2, "relevance_score": 0.91},
            {"index": 0, "relevance_score": 0.40},
        ]})

    reranker = CohereReranker("key-123", "rerank-v3.5", client=cohere_client(handler))
    reranked = asyncio.run(reranker.rerank("invoice pdf", CANDIDATES, top_n=2))

    assert [(r.chunk.id, r.score) for r in reranked] == [("c", 0.91), ("a", 0.40)]
    assert seen["auth"] == "Bearer key-123"
    assert seen["body"]["model"] == "rerank-v3.5"
    assert seen["body"]["top_n"] == 2
    assert len(seen["body"]["documents"]) == 3


def test_cohere_reranker_falls_back_when_the_api_fails():
    reranker = CohereReranker("key", "m", client=cohere_client(lambda r: httpx.Response(503)))
    reranked = asyncio.run(reranker.rerank("refund yearly plan", CANDIDATES, top_n=1))
    assert [r.chunk.id for r in reranked] == ["b"]


@pytest.mark.parametrize(("key", "expected"), [(None, LexicalReranker), ("k", CohereReranker)])
def test_get_reranker_picks_by_configuration(monkeypatch, key, expected):
    if key:
        monkeypatch.setenv("COHERE_API_KEY", key)
    else:
        monkeypatch.delenv("COHERE_API_KEY", raising=False)
    get_settings.cache_clear()
    get_reranker.cache_clear()
    try:
        assert isinstance(get_reranker(), expected)
    finally:
        get_settings.cache_clear()
        get_reranker.cache_clear()
