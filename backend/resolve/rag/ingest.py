"""Load the help-center articles into Postgres.

    PYTHONPATH=backend python -m resolve.rag.ingest [--reset]

Re-running is safe: chunks are upserted and chunks of removed articles are deleted.
Use --reset after changing the embedding model, since the vector size may change.
"""

import argparse
import asyncio
import time

from resolve.db import close_pool, get_pool
from resolve.rag.documents import load_chunks
from resolve.rag.embeddings import get_embeddings
from resolve.rag.store import PostgresKnowledgeStore


async def ingest(reset: bool = False) -> int:
    pool = await get_pool()
    if pool is None:
        raise SystemExit("DATABASE_URL is not set; nothing to ingest into.")

    chunks = load_chunks()
    vectors = await get_embeddings().aembed_documents([c.text_for_embedding for c in chunks])

    store = PostgresKnowledgeStore(pool)
    await store.setup(dimensions=len(vectors[0]), reset=reset)
    await store.upsert(chunks, vectors)
    return await store.count()


async def _main(reset: bool) -> None:
    started = time.perf_counter()
    try:
        count = await ingest(reset=reset)
    finally:
        await close_pool()
    print(f"Ingested {count} chunks in {time.perf_counter() - started:.1f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reset", action="store_true", help="drop and recreate the table")
    asyncio.run(_main(parser.parse_args().reset))


if __name__ == "__main__":
    main()
