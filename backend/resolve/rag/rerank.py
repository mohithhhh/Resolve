"""Rerankers: reorder the fused candidates by how well each one answers the question.

Set `COHERE_API_KEY` to use Cohere's rerank model. Without it, a local reranker scores
how many of the question's words each chunk covers, giving extra weight to its title and
section heading.
"""

import logging
from functools import lru_cache
from typing import Protocol

import httpx

from resolve.config import get_settings
from resolve.rag.store import ScoredChunk
from resolve.rag.text import tokenize

logger = logging.getLogger(__name__)


class Reranker(Protocol):
    async def rerank(self, query: str, items: list[ScoredChunk], top_n: int) -> list[ScoredChunk]: ...


class LexicalReranker:
    """Query-term coverage over the chunk, with heading matches counting extra."""

    heading_weight = 0.5
    rank_weight = 0.1  # small tie-breaker that keeps the fused order

    async def rerank(self, query: str, items: list[ScoredChunk], top_n: int) -> list[ScoredChunk]:
        terms = set(tokenize(query))
        if not terms or not items:
            return items[:top_n]
        scored = []
        for rank, item in enumerate(items):
            chunk = item.chunk
            body = set(tokenize(chunk.content))
            heading = set(tokenize(f"{chunk.title} {chunk.section}"))
            coverage = len(terms & (body | heading)) / len(terms)
            heading_cover = len(terms & heading) / len(terms)
            prior = 1 - rank / len(items)
            score = coverage + self.heading_weight * heading_cover + self.rank_weight * prior
            scored.append(ScoredChunk(chunk, score))
        return sorted(scored, key=lambda s: s.score, reverse=True)[:top_n]


class CohereReranker:
    """Cohere's hosted rerank model (https://docs.cohere.com/reference/rerank)."""

    url = "https://api.cohere.com/v2/rerank"

    def __init__(self, api_key: str, model: str, client: httpx.AsyncClient | None = None) -> None:
        self.api_key = api_key
        self.model = model
        self.client = client or httpx.AsyncClient(timeout=10.0)
        self.fallback = LexicalReranker()

    async def rerank(self, query: str, items: list[ScoredChunk], top_n: int) -> list[ScoredChunk]:
        if not items:
            return []
        try:
            response = await self.client.post(
                self.url,
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={
                    "model": self.model,
                    "query": query,
                    "documents": [item.chunk.text_for_embedding for item in items],
                    "top_n": top_n,
                },
            )
            response.raise_for_status()
            results = response.json()["results"]
            return [ScoredChunk(items[r["index"]].chunk, float(r["relevance_score"])) for r in results]
        except (httpx.HTTPError, KeyError, IndexError, ValueError):
            # Retrieval must keep working when the rerank service is down.
            logger.exception("Cohere rerank failed; using the local reranker")
            return await self.fallback.rerank(query, items, top_n)


@lru_cache
def get_reranker() -> Reranker:
    settings = get_settings()
    if settings.cohere_api_key:
        return CohereReranker(settings.cohere_api_key, settings.rerank_model)
    return LexicalReranker()
