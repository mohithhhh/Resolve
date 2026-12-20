import asyncio

import pytest

from resolve.rag.documents import Chunk, load_chunks
from resolve.rag.embeddings import HashingEmbeddings
from resolve.rag.retriever import HybridRetriever, reciprocal_rank_fusion
from resolve.rag.store import InMemoryKnowledgeStore, ScoredChunk


def scored(*ids: str) -> list[ScoredChunk]:
    return [ScoredChunk(Chunk(i, "s", "t", "c", "", "x"), 1.0) for i in ids]


def test_rrf_rewards_chunks_found_by_both_searches():
    fused = reciprocal_rank_fusion([scored("a", "b", "c"), scored("c", "d")], k=60)
    # "b" and "d" tie on rank 2; ties keep the order in which chunks were first seen.
    assert [item.chunk.id for item in fused] == ["c", "a", "b", "d"]
    assert fused[0].score == pytest.approx(1 / 63 + 1 / 61)


def test_rrf_handles_empty_lists():
    assert reciprocal_rank_fusion([[], []]) == []
    assert [i.chunk.id for i in reciprocal_rank_fusion([scored("a"), []])] == ["a"]


@pytest.fixture(scope="module")
def retriever() -> HybridRetriever:
    embeddings = HashingEmbeddings()
    store = asyncio.run(InMemoryKnowledgeStore.from_chunks(load_chunks(), embeddings))
    return HybridRetriever(store=store, embeddings=embeddings, k=4)


@pytest.mark.parametrize(
    ("question", "expected_source"),
    [
        ("Can I get my money back on an annual plan?", "billing/refund-policy"),
        ("my card was declined at renewal", "billing/failed-payments"),
        ("set up SAML with Okta", "security/single-sign-on"),
    ],
)
def test_hybrid_retriever_returns_documents_with_metadata(retriever, question, expected_source):
    documents = asyncio.run(retriever.ainvoke(question))
    assert 0 < len(documents) <= 4
    assert expected_source in [d.metadata["source"] for d in documents]
    top = documents[0]
    assert top.id and top.page_content
    assert {"source", "title", "section", "category", "score"} <= top.metadata.keys()


def test_hybrid_retriever_is_async_only(retriever):
    with pytest.raises(NotImplementedError):
        retriever.invoke("hello")
