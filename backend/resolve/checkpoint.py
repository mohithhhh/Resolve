"""Conversation memory (LangGraph checkpointer).

Uses Postgres when `DATABASE_URL` is set, otherwise an in-memory saver (local dev and tests).
The saver is created lazily so a serverless instance sets it up once and reuses it.
"""

import asyncio
import logging

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver

from resolve.db import close_pool, get_pool

logger = logging.getLogger(__name__)

_lock = asyncio.Lock()
_saver: BaseCheckpointSaver | None = None


async def get_checkpointer() -> BaseCheckpointSaver:
    global _saver
    if _saver is not None:
        return _saver

    async with _lock:
        if _saver is not None:
            return _saver

        pool = await get_pool()
        if pool is None:
            logger.info("DATABASE_URL not set; keeping conversations in memory")
            _saver = InMemorySaver()
            return _saver

        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

        saver = AsyncPostgresSaver(pool)
        await saver.setup()  # creates checkpoint tables if they are missing
        _saver = saver
        return _saver


async def close_checkpointer() -> None:
    global _saver
    _saver = None
    await close_pool()
