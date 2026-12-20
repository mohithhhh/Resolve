"""Hybrid retrieval: vector search + keyword search, merged with reciprocal rank fusion,
then reranked."""

import asyncio
from typing import Any

from langchain_core.callbacks import AsyncCallbackManagerForRetrieverRun, CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict

from resolve.db import get_pool
from resolve.rag.documents import load_chunks
from resolve.rag.embeddings import get_embeddings
from resolve.rag.rerank import get_reranker
from resolve.rag.store import InMemoryKnowledgeStore, KnowledgeStore, PostgresKnowledgeStore, ScoredChunk

RRF_K = 60


def reciprocal_rank_fusion(rankings: list[list[ScoredChunk]], k: int = RRF_K) -> list[ScoredChunk]:
    """Merge ranked lists: each chunk scores sum(1 / (k + rank)) over the lists it appears in.

    Ranks are comparable across lists even when their raw scores are not (cosine similarity
    versus text-search rank), which is why fusion works on ranks only.
    """
    fused: dict[str, float] = {}
    chunks = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            fused[item.chunk.id] = fused.get(item.chunk.id, 0.0) + 1.0 / (k + rank)
            chunks[item.chunk.id] = item.chunk
    ordered = sorted(fused.items(), key=lambda pair: pair[1], reverse=True)
    return [ScoredChunk(chunks[chunk_id], score) for chunk_id, score in ordered]


def to_document(item: ScoredChunk) -> Document:
    chunk = item.chunk
    return Document(
        id=chunk.id,
        page_content=chunk.content,
        metadata={
            "source": chunk.source,
            "title": chunk.title,
            "section": chunk.section,
            "category": chunk.category,
            "score": item.score,
        },
    )


class HybridRetriever(BaseRetriever):
    """LangChain retriever over the knowledge base."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    store: Any  # KnowledgeStore
    embeddings: Embeddings
    reranker: Any | None = None  # Reranker; None skips reranking
    k: int = 4
    candidates: int = 20  # results taken from each search before fusion
    rerank_candidates: int = 12  # fused results passed to the reranker

    async def search(self, query: str) -> list[ScoredChunk]:
        embedding = await self.embeddings.aembed_query(query)
        vector_hits, keyword_hits = await asyncio.gather(
            self.store.vector_search(embedding, self.candidates),
            self.store.keyword_search(query, self.candidates),
        )
        fused = reciprocal_rank_fusion([vector_hits, keyword_hits])
        if self.reranker is None:
            return fused[: self.k]
        return await self.reranker.rerank(query, fused[: self.rerank_candidates], self.k)

    async def _aget_relevant_documents(
        self, query: str, *, run_manager: AsyncCallbackManagerForRetrieverRun
    ) -> list[Document]:
        return [to_document(item) for item in await self.search(query)]

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        raise NotImplementedError("HybridRetriever is async only; use `ainvoke`.")


_retriever: HybridRetriever | None = None
_lock = asyncio.Lock()


async def get_retriever() -> HybridRetriever:
    """Postgres-backed retriever when `DATABASE_URL` is set, otherwise an in-memory one."""
    global _retriever
    if _retriever is not None:
        return _retriever
    async with _lock:
        if _retriever is None:
            embeddings = get_embeddings()
            pool = await get_pool()
            store: KnowledgeStore = (
                PostgresKnowledgeStore(pool)
                if pool is not None
                else await InMemoryKnowledgeStore.from_chunks(load_chunks(), embeddings)
            )
            _retriever = HybridRetriever(
                store=store, embeddings=embeddings, reranker=get_reranker()
            )
    return _retriever
