"""Knowledge-base storage: pgvector in Postgres, or in memory when there is no database."""

import math
from collections import Counter
from dataclasses import dataclass
from typing import Protocol

from langchain_core.embeddings import Embeddings
from psycopg_pool import AsyncConnectionPool

from resolve.rag.documents import Chunk
from resolve.rag.text import keywords, tokenize


@dataclass(frozen=True)
class ScoredChunk:
    chunk: Chunk
    score: float


class KnowledgeStore(Protocol):
    async def vector_search(self, embedding: list[float], k: int) -> list[ScoredChunk]: ...

    async def keyword_search(self, query: str, k: int) -> list[ScoredChunk]: ...


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


class _BM25:
    """Okapi BM25 over the chunks' title, section and content."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(t)) for t in texts]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_length = sum(self.lengths) / len(self.lengths) if self.lengths else 0.0
        document_frequency: Counter[str] = Counter()
        for doc in self.docs:
            document_frequency.update(doc.keys())
        n = len(self.docs)
        self.idf = {
            term: math.log(1 + (n - df + 0.5) / (df + 0.5)) for term, df in document_frequency.items()
        }

    def scores(self, query: str) -> list[float]:
        terms = set(tokenize(query))
        results = []
        for doc, length in zip(self.docs, self.lengths, strict=True):
            score = 0.0
            for term in terms:
                tf = doc.get(term, 0)
                if tf:
                    norm = tf + self.k1 * (1 - self.b + self.b * length / self.avg_length)
                    score += self.idf[term] * tf * (self.k1 + 1) / norm
            results.append(score)
        return results


class InMemoryKnowledgeStore:
    """Brute-force search over a small corpus. Used for local development and tests."""

    def __init__(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        self.chunks = chunks
        self.vectors = vectors
        self._bm25 = _BM25([c.text_for_embedding for c in chunks])

    @classmethod
    async def from_chunks(cls, chunks: list[Chunk], embeddings: Embeddings) -> "InMemoryKnowledgeStore":
        vectors = await embeddings.aembed_documents([c.text_for_embedding for c in chunks])
        return cls(chunks, vectors)

    async def vector_search(self, embedding: list[float], k: int) -> list[ScoredChunk]:
        pairs = zip(self.chunks, self.vectors, strict=True)
        scored = [ScoredChunk(c, _cosine(embedding, v)) for c, v in pairs]
        return sorted(scored, key=lambda s: s.score, reverse=True)[:k]

    async def keyword_search(self, query: str, k: int) -> list[ScoredChunk]:
        scored = [
            ScoredChunk(c, score)
            for c, score in zip(self.chunks, self._bm25.scores(query), strict=True)
            if score > 0
        ]
        return sorted(scored, key=lambda s: s.score, reverse=True)[:k]


def _vector_literal(vector: list[float]) -> str:
    return "[" + ",".join(f"{x:.7g}" for x in vector) + "]"


class PostgresKnowledgeStore:
    """Chunks and embeddings in a `kb_chunks` table, searched with pgvector."""

    TABLE = "kb_chunks"

    def __init__(self, pool: AsyncConnectionPool) -> None:
        self.pool = pool

    async def setup(self, dimensions: int, reset: bool = False) -> None:
        async with self.pool.connection() as conn:
            await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            if reset:
                await conn.execute(f"DROP TABLE IF EXISTS {self.TABLE}")
            await conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self.TABLE} (
                    id text PRIMARY KEY,
                    source text NOT NULL,
                    title text NOT NULL,
                    category text NOT NULL,
                    section text NOT NULL,
                    content text NOT NULL,
                    embedding vector({int(dimensions)}) NOT NULL,
                    updated_at timestamptz NOT NULL DEFAULT now()
                )
                """
            )
            row = await (
                await conn.execute(
                    "SELECT atttypmod FROM pg_attribute "
                    "WHERE attrelid = %s::regclass AND attname = 'embedding'",
                    (self.TABLE,),
                )
            ).fetchone()
            if row and row["atttypmod"] != dimensions:
                raise RuntimeError(
                    f"{self.TABLE}.embedding has {row['atttypmod']} dimensions but the "
                    f"embedding model returns {dimensions}. Re-run the ingest with --reset."
                )
            await conn.execute(
                f"CREATE INDEX IF NOT EXISTS {self.TABLE}_embedding_idx "
                f"ON {self.TABLE} USING hnsw (embedding vector_cosine_ops)"
            )
            # Full-text search: title and section weigh more than body text.
            await conn.execute(
                f"""
                ALTER TABLE {self.TABLE} ADD COLUMN IF NOT EXISTS search tsvector
                GENERATED ALWAYS AS (
                    setweight(to_tsvector('english', title), 'A') ||
                    setweight(to_tsvector('english', section), 'B') ||
                    setweight(to_tsvector('english', content), 'C')
                ) STORED
                """
            )
            await conn.execute(
                f"CREATE INDEX IF NOT EXISTS {self.TABLE}_search_idx "
                f"ON {self.TABLE} USING gin (search)"
            )

    async def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        """Insert or update chunks, and delete chunks whose article was removed or shortened."""
        rows = [
            (c.id, c.source, c.title, c.category, c.section, c.content, _vector_literal(v))
            for c, v in zip(chunks, vectors, strict=True)
        ]
        async with self.pool.connection() as conn, conn.transaction():
            async with conn.cursor() as cur:
                await cur.executemany(
                    f"""
                        INSERT INTO {self.TABLE}
                            (id, source, title, category, section, content, embedding)
                        VALUES (%s, %s, %s, %s, %s, %s, %s::vector)
                        ON CONFLICT (id) DO UPDATE SET
                            source = EXCLUDED.source, title = EXCLUDED.title,
                            category = EXCLUDED.category, section = EXCLUDED.section,
                            content = EXCLUDED.content, embedding = EXCLUDED.embedding,
                            updated_at = now()
                        """,
                    rows,
                )
            await conn.execute(
                f"DELETE FROM {self.TABLE} WHERE NOT (id = ANY(%s))", ([c.id for c in chunks],)
            )

    async def count(self) -> int:
        async with self.pool.connection() as conn:
            row = await (await conn.execute(f"SELECT count(*) AS n FROM {self.TABLE}")).fetchone()
            return row["n"]

    async def vector_search(self, embedding: list[float], k: int) -> list[ScoredChunk]:
        async with self.pool.connection() as conn:
            rows = await (
                await conn.execute(
                    f"""
                    SELECT id, source, title, category, section, content,
                           1 - (embedding <=> %s::vector) AS score
                    FROM {self.TABLE}
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s
                    """,
                    (_vector_literal(embedding), _vector_literal(embedding), k),
                )
            ).fetchall()
        return [_row_to_scored(row) for row in rows]


    async def keyword_search(self, query: str, k: int) -> list[ScoredChunk]:
        words = keywords(query)
        if not words:
            return []
        # Match any of the words; ranking rewards chunks that contain more of them.
        tsquery = " | ".join(words)
        async with self.pool.connection() as conn:
            rows = await (
                await conn.execute(
                    f"""
                    SELECT id, source, title, category, section, content,
                           ts_rank_cd(search, to_tsquery('english', %s), 32) AS score
                    FROM {self.TABLE}
                    WHERE search @@ to_tsquery('english', %s)
                    ORDER BY score DESC
                    LIMIT %s
                    """,
                    (tsquery, tsquery, k),
                )
            ).fetchall()
        return [_row_to_scored(row) for row in rows]


def _row_to_scored(row: dict) -> ScoredChunk:
    chunk = Chunk(
        id=row["id"],
        source=row["source"],
        title=row["title"],
        category=row["category"],
        section=row["section"],
        content=row["content"],
    )
    return ScoredChunk(chunk, float(row["score"]))
