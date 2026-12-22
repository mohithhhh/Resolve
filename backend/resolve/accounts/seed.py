"""Create the account tables and load the demo customers.

    PYTHONPATH=backend python -m resolve.accounts.seed

Safe to re-run: it resets the demo data, including clearing refunds.
"""

import asyncio

from resolve.accounts.repository import create_schema, seed
from resolve.db import close_pool, get_pool


async def _main() -> None:
    pool = await get_pool()
    if pool is None:
        raise SystemExit("DATABASE_URL is not set; nothing to seed.")
    try:
        await create_schema(pool)
        await seed(pool)
    finally:
        await close_pool()
    print("Seeded demo customers, subscriptions and orders.")


if __name__ == "__main__":
    asyncio.run(_main())
