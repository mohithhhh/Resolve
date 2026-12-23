"""Account storage: Postgres when `DATABASE_URL` is set, otherwise in memory."""

import asyncio
from dataclasses import replace
from datetime import UTC, datetime
from typing import Protocol
from uuid import uuid4

from psycopg_pool import AsyncConnectionPool

from resolve.accounts.models import Customer, Order, Refund, RefundStatus, Subscription
from resolve.accounts.seed_data import seed_records
from resolve.db import get_pool


class AccountRepository(Protocol):
    async def get_customer_by_email(self, email: str) -> Customer | None: ...
    async def get_customer(self, customer_id: str) -> Customer | None: ...
    async def get_subscription(self, customer_id: str) -> Subscription | None: ...
    async def list_orders(self, customer_id: str) -> list[Order]: ...
    async def get_order(self, order_id: str) -> Order | None: ...
    async def create_refund(
        self,
        order: Order,
        amount_cents: int,
        reason: str,
        status: RefundStatus,
        thread_id: str | None = None,
    ) -> Refund: ...
    async def list_refunds(self, status: RefundStatus | None = None) -> list[Refund]: ...
    async def get_refund(self, refund_id: str) -> Refund | None: ...
    async def decide_refund(
        self, refund_id: str, approved: bool, reviewer: str, note: str | None = None
    ) -> Refund | None: ...


def _new_refund_id() -> str:
    return f"R-{uuid4().hex[:8].upper()}"


def _normalise_email(email: str) -> str:
    return email.strip().lower()


class InMemoryAccountRepository:
    """Seed data held in dictionaries. Used for local development and tests."""

    def __init__(self, now: datetime | None = None) -> None:
        customers, subscriptions, orders = seed_records(now)
        self.customers = {c.id: c for c in customers}
        self.subscriptions = {s.customer_id: s for s in subscriptions}
        self.orders = {o.id: o for o in orders}
        self.refunds: dict[str, Refund] = {}

    async def get_customer_by_email(self, email: str) -> Customer | None:
        wanted = _normalise_email(email)
        return next((c for c in self.customers.values() if c.email == wanted), None)

    async def get_customer(self, customer_id: str) -> Customer | None:
        return self.customers.get(customer_id)

    async def get_subscription(self, customer_id: str) -> Subscription | None:
        return self.subscriptions.get(customer_id)

    async def list_orders(self, customer_id: str) -> list[Order]:
        orders = [o for o in self.orders.values() if o.customer_id == customer_id]
        return sorted(orders, key=lambda o: o.created_at, reverse=True)

    async def get_order(self, order_id: str) -> Order | None:
        return self.orders.get(order_id.strip().upper())

    async def create_refund(
        self,
        order: Order,
        amount_cents: int,
        reason: str,
        status: RefundStatus,
        thread_id: str | None = None,
    ) -> Refund:
        refund = Refund(_new_refund_id(), order.id, order.customer_id, amount_cents, reason,
                        status, datetime.now(UTC), thread_id=thread_id)
        self.refunds[refund.id] = refund
        if status == "approved":
            self.orders[order.id] = replace(self.orders[order.id], status="refunded")
        return refund

    async def list_refunds(self, status: RefundStatus | None = None) -> list[Refund]:
        refunds = [r for r in self.refunds.values() if status is None or r.status == status]
        return sorted(refunds, key=lambda r: r.requested_at, reverse=True)

    async def get_refund(self, refund_id: str) -> Refund | None:
        return self.refunds.get(refund_id)

    async def decide_refund(
        self, refund_id: str, approved: bool, reviewer: str, note: str | None = None
    ) -> Refund | None:
        refund = self.refunds.get(refund_id)
        if refund is None or refund.status != "pending_approval":
            return refund
        refund = replace(refund, status="approved" if approved else "rejected",
                         decided_at=datetime.now(UTC), decided_by=reviewer, note=note)
        self.refunds[refund_id] = refund
        if approved:
            self.orders[refund.order_id] = replace(self.orders[refund.order_id], status="refunded")
        return refund


SCHEMA = """
CREATE TABLE IF NOT EXISTS customers (
    id text PRIMARY KEY,
    name text NOT NULL,
    email text NOT NULL UNIQUE
);
CREATE TABLE IF NOT EXISTS subscriptions (
    id text PRIMARY KEY,
    customer_id text NOT NULL UNIQUE REFERENCES customers(id),
    plan text NOT NULL CHECK (plan IN ('free', 'pro', 'team', 'business')),
    billing_period text NOT NULL CHECK (billing_period IN ('monthly', 'yearly')),
    status text NOT NULL CHECK (status IN ('active', 'past_due', 'cancelled')),
    seats integer NOT NULL CHECK (seats > 0),
    started_on date NOT NULL,
    renews_on date
);
CREATE TABLE IF NOT EXISTS orders (
    id text PRIMARY KEY,
    customer_id text NOT NULL REFERENCES customers(id),
    description text NOT NULL,
    billing_period text NOT NULL CHECK (billing_period IN ('monthly', 'yearly')),
    amount_cents integer NOT NULL CHECK (amount_cents >= 0),
    status text NOT NULL CHECK (status IN ('paid', 'refunded', 'payment_failed')),
    created_at timestamptz NOT NULL
);
CREATE INDEX IF NOT EXISTS orders_customer_idx ON orders (customer_id, created_at DESC);
CREATE TABLE IF NOT EXISTS refunds (
    id text PRIMARY KEY,
    order_id text NOT NULL REFERENCES orders(id),
    customer_id text NOT NULL REFERENCES customers(id),
    amount_cents integer NOT NULL CHECK (amount_cents > 0),
    reason text NOT NULL,
    status text NOT NULL CHECK (status IN ('pending_approval', 'approved', 'rejected')),
    requested_at timestamptz NOT NULL DEFAULT now(),
    decided_at timestamptz,
    decided_by text,
    note text,
    thread_id text
);
ALTER TABLE refunds ADD COLUMN IF NOT EXISTS thread_id text;
CREATE INDEX IF NOT EXISTS refunds_status_idx ON refunds (status, requested_at DESC);
"""


class PostgresAccountRepository:
    def __init__(self, pool: AsyncConnectionPool) -> None:
        self.pool = pool

    async def _one(self, sql: str, params: tuple) -> dict | None:
        async with self.pool.connection() as conn:
            return await (await conn.execute(sql, params)).fetchone()

    async def _all(self, sql: str, params: tuple = ()) -> list[dict]:
        async with self.pool.connection() as conn:
            return await (await conn.execute(sql, params)).fetchall()

    async def get_customer_by_email(self, email: str) -> Customer | None:
        row = await self._one(
            "SELECT id, name, email FROM customers WHERE email = %s", (_normalise_email(email),)
        )
        return Customer(**row) if row else None

    async def get_customer(self, customer_id: str) -> Customer | None:
        row = await self._one(
            "SELECT id, name, email FROM customers WHERE id = %s", (customer_id,)
        )
        return Customer(**row) if row else None

    async def get_subscription(self, customer_id: str) -> Subscription | None:
        row = await self._one(
            "SELECT id, customer_id, plan, billing_period, status, seats, started_on, renews_on "
            "FROM subscriptions WHERE customer_id = %s",
            (customer_id,),
        )
        return Subscription(**row) if row else None

    _ORDER_COLUMNS = "id, customer_id, description, billing_period, amount_cents, status, created_at"

    async def list_orders(self, customer_id: str) -> list[Order]:
        rows = await self._all(
            f"SELECT {self._ORDER_COLUMNS} FROM orders WHERE customer_id = %s "
            "ORDER BY created_at DESC",
            (customer_id,),
        )
        return [Order(**row) for row in rows]

    async def get_order(self, order_id: str) -> Order | None:
        row = await self._one(
            f"SELECT {self._ORDER_COLUMNS} FROM orders WHERE id = %s", (order_id.strip().upper(),)
        )
        return Order(**row) if row else None

    async def create_refund(
        self,
        order: Order,
        amount_cents: int,
        reason: str,
        status: RefundStatus,
        thread_id: str | None = None,
    ) -> Refund:
        refund_id = _new_refund_id()
        async with self.pool.connection() as conn:
            async with conn.transaction():
                row = await (
                    await conn.execute(
                        "INSERT INTO refunds "
                        "(id, order_id, customer_id, amount_cents, reason, status, thread_id) "
                        "VALUES (%s, %s, %s, %s, %s, %s, %s) RETURNING *",
                        (refund_id, order.id, order.customer_id, amount_cents, reason, status,
                         thread_id),
                    )
                ).fetchone()
                if status == "approved":
                    await conn.execute(
                        "UPDATE orders SET status = 'refunded' WHERE id = %s", (order.id,)
                    )
        return Refund(**row)

    async def list_refunds(self, status: RefundStatus | None = None) -> list[Refund]:
        if status is None:
            rows = await self._all("SELECT * FROM refunds ORDER BY requested_at DESC")
        else:
            rows = await self._all(
                "SELECT * FROM refunds WHERE status = %s ORDER BY requested_at DESC", (status,)
            )
        return [Refund(**row) for row in rows]

    async def get_refund(self, refund_id: str) -> Refund | None:
        row = await self._one("SELECT * FROM refunds WHERE id = %s", (refund_id,))
        return Refund(**row) if row else None

    async def decide_refund(
        self, refund_id: str, approved: bool, reviewer: str, note: str | None = None
    ) -> Refund | None:
        status = "approved" if approved else "rejected"
        async with self.pool.connection() as conn:
            async with conn.transaction():
                row = await (
                    await conn.execute(
                        "UPDATE refunds SET status = %s, decided_at = now(), decided_by = %s, "
                        "note = %s WHERE id = %s AND status = 'pending_approval' RETURNING *",
                        (status, reviewer, note, refund_id),
                    )
                ).fetchone()
                if row and approved:
                    await conn.execute(
                        "UPDATE orders SET status = 'refunded' WHERE id = %s", (row["order_id"],)
                    )
        if row is None:
            return await self.get_refund(refund_id)
        return Refund(**row)


async def create_schema(pool: AsyncConnectionPool) -> None:
    async with pool.connection() as conn:
        await conn.execute(SCHEMA)


async def seed(pool: AsyncConnectionPool, now: datetime | None = None) -> None:
    """Insert or reset the demo customers. Refunds are cleared so the demo starts fresh."""
    customers, subscriptions, orders = seed_records(now)
    async with pool.connection() as conn:
        async with conn.transaction():
            await conn.execute("DELETE FROM refunds")
            async with conn.cursor() as cur:
                await cur.executemany(
                    "INSERT INTO customers (id, name, email) VALUES (%s, %s, %s) "
                    "ON CONFLICT (id) DO UPDATE SET name = EXCLUDED.name, email = EXCLUDED.email",
                    [(c.id, c.name, c.email) for c in customers],
                )
                await cur.executemany(
                    "INSERT INTO subscriptions VALUES (%s, %s, %s, %s, %s, %s, %s, %s) "
                    "ON CONFLICT (id) DO UPDATE SET plan = EXCLUDED.plan, "
                    "billing_period = EXCLUDED.billing_period, status = EXCLUDED.status, "
                    "seats = EXCLUDED.seats, started_on = EXCLUDED.started_on, "
                    "renews_on = EXCLUDED.renews_on",
                    [(s.id, s.customer_id, s.plan, s.billing_period, s.status, s.seats,
                      s.started_on, s.renews_on) for s in subscriptions],
                )
                await cur.executemany(
                    "INSERT INTO orders VALUES (%s, %s, %s, %s, %s, %s, %s) "
                    "ON CONFLICT (id) DO UPDATE SET description = EXCLUDED.description, "
                    "billing_period = EXCLUDED.billing_period, "
                    "amount_cents = EXCLUDED.amount_cents, status = EXCLUDED.status, "
                    "created_at = EXCLUDED.created_at",
                    [(o.id, o.customer_id, o.description, o.billing_period, o.amount_cents,
                      o.status, o.created_at) for o in orders],
                )


_repository: AccountRepository | None = None
_lock = asyncio.Lock()


async def get_account_repository() -> AccountRepository:
    global _repository
    if _repository is None:
        async with _lock:
            if _repository is None:
                pool = await get_pool()
                _repository = (
                    PostgresAccountRepository(pool) if pool else InMemoryAccountRepository()
                )
    return _repository
