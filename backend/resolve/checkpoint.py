"""Conversation memory (LangGraph checkpointer).

Uses Postgres when `DATABASE_URL` is set, otherwise an in-memory saver (local dev and tests).
The saver is created lazily so a serverless instance opens its pool once and reuses it.
"""

import asyncio
import logging

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver

from resolve.config import get_settings

logger = logging.getLogger(__name__)

_lock = asyncio.Lock()
_saver: BaseCheckpointSaver | None = None
_pool = None


async def get_checkpointer() -> BaseCheckpointSaver:
    global _saver, _pool
    if _saver is not None:
        return _saver

    async with _lock:
        if _saver is not None:
            return _saver

        database_url = get_settings().database_url
        if not database_url:
            logger.info("DATABASE_URL not set; keeping conversations in memory")
            _saver = InMemorySaver()
            return _saver

        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
        from psycopg.rows import dict_row
        from psycopg_pool import AsyncConnectionPool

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
        saver = AsyncPostgresSaver(pool)
        await saver.setup()  # creates checkpoint tables if they are missing
        _pool, _saver = pool, saver
        return _saver


async def close_checkpointer() -> None:
    global _saver, _pool
    if _pool is not None:
        await _pool.close()
    _saver, _pool = None, None
