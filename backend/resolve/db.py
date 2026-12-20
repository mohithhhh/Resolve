"""Shared Postgres connection pool, created lazily once per process."""

import asyncio

from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from resolve.config import get_settings

_lock = asyncio.Lock()
_pool: AsyncConnectionPool | None = None


async def get_pool() -> AsyncConnectionPool | None:
    """Return the pool, or None when `DATABASE_URL` is not set."""
    global _pool
    if _pool is not None:
        return _pool
    database_url = get_settings().database_url
    if not database_url:
        return None
    async with _lock:
        if _pool is None:
            pool = AsyncConnectionPool(
                conninfo=database_url,
                max_size=5,
                open=False,
                kwargs={
                    "autocommit": True,
                    # Neon's pooled endpoint runs PgBouncer in transaction mode,
                    # which does not support prepared statements.
                    "prepare_threshold": None,
                    "row_factory": dict_row,
                },
            )
            await pool.open()
            _pool = pool
    return _pool


async def close_pool() -> None:
    global _pool
    if _pool is not None:
        await _pool.close()
    _pool = None
