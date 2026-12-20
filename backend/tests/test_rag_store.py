import asyncio

import pytest

from resolve.rag.documents import load_chunks
from resolve.rag.embeddings import HashingEmbeddings
from resolve.rag.store import InMemoryKnowledgeStore


@pytest.fixture(scope="module")
def store() -> InMemoryKnowledgeStore:
    return asyncio.run(InMemoryKnowledgeStore.from_chunks(load_chunks(), HashingEmbeddings()))


@pytest.mark.parametrize(
    ("question", "expected_source"),
    [
        ("refund for a yearly plan", "billing/refund-policy"),
        ("reset my password", "account/reset-your-password"),
        ("connect slack channel notifications", "integrations/slack"),
    ],
)
def test_vector_search_finds_the_right_article(store, question, expected_source):
    query = HashingEmbeddings().embed_query(question)
    results = asyncio.run(store.vector_search(query, k=3))
    assert results[0].chunk.source == expected_source
    assert results[0].score >= results[-1].score


def test_vector_search_respects_k(store):
    results = asyncio.run(store.vector_search(HashingEmbeddings().embed_query("plan"), k=5))
    assert len(results) == 5


def test_in_memory_store_rejects_mismatched_inputs():
    with pytest.raises(ValueError):
        InMemoryKnowledgeStore(load_chunks()[:2], [[1.0]])
