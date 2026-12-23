import asyncio
import os
from datetime import UTC, datetime

import pytest

from resolve import db
from resolve.accounts.policy import needs_approval, refund_eligibility
from resolve.accounts.repository import (
    InMemoryAccountRepository,
    PostgresAccountRepository,
    create_schema,
    seed,
)
from resolve.config import get_settings

NOW = datetime(2026, 6, 15, 12, 0, tzinfo=UTC)
TEST_DATABASE_URL = os.getenv("TEST_DATABASE_URL")


def run(coro):
    return asyncio.get_event_loop().run_until_complete(coro)


@pytest.fixture(scope="module", autouse=True)
def loop():
    """One event loop for the module, so a Postgres pool can be reused across calls."""
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    yield loop
    loop.close()
    asyncio.set_event_loop(None)


@pytest.fixture(params=["memory", "postgres"])
def repo(request, loop, monkeypatch):
    if request.param == "memory":
        yield InMemoryAccountRepository(now=NOW)
        return
    if not TEST_DATABASE_URL:
        pytest.skip("TEST_DATABASE_URL not set")
    monkeypatch.setenv("DATABASE_URL", TEST_DATABASE_URL)
    get_settings.cache_clear()
    pool = run(db.get_pool())
    run(create_schema(pool))
    run(seed(pool, now=NOW))
    yield PostgresAccountRepository(pool)
    run(db.close_pool())
    get_settings.cache_clear()


def test_find_customer_by_email_ignores_case_and_spaces(repo):
    customer = run(repo.get_customer_by_email("  Ava@Acme.TEST "))
    assert customer.id == "C-1001"
    assert run(repo.get_customer_by_email("nobody@example.test")) is None


def test_subscription_and_orders(repo):
    subscription = run(repo.get_subscription("C-1002"))
    assert (subscription.plan, subscription.billing_period, subscription.seats) == ("pro", "monthly", 4)
    orders = run(repo.list_orders("C-1002"))
    assert [o.id for o in orders] == ["NW-1011", "NW-1004", "NW-1002"]  # newest first


def test_get_order_normalises_the_id(repo):
    order = run(repo.get_order(" nw-1003 "))
    assert (order.status, order.amount_cents) == ("payment_failed", 120000)
    assert run(repo.get_order("NW-9999")) is None


def test_approved_refund_marks_the_order_refunded(repo):
    order = run(repo.get_order("NW-1011"))
    refund = run(repo.create_refund(order, 2900, "Duplicate charge", "approved"))
    assert refund.id.startswith("R-") and refund.status == "approved"
    assert run(repo.get_order("NW-1011")).status == "refunded"
    assert [r.id for r in run(repo.list_refunds("approved"))] == [refund.id]


def test_pending_refund_leaves_the_order_paid(repo):
    order = run(repo.get_order("NW-1001"))
    refund = run(repo.create_refund(order, 48000, "Changed our mind", "pending_approval"))
    assert run(repo.get_order("NW-1001")).status == "paid"
    assert [r.id for r in run(repo.list_refunds("pending_approval"))] == [refund.id]
    assert run(repo.list_refunds("rejected")) == []


def test_deciding_a_pending_refund(repo):
    order = run(repo.get_order("NW-1001"))
    refund = run(repo.create_refund(order, 48000, "Wrong plan", "pending_approval", "thread-1"))
    assert run(repo.get_refund(refund.id)).thread_id == "thread-1"

    approved = run(repo.decide_refund(refund.id, True, "sam", "OK"))
    assert (approved.status, approved.decided_by, approved.note) == ("approved", "sam", "OK")
    assert approved.decided_at is not None
    assert run(repo.get_order("NW-1001")).status == "refunded"
    # A decided refund can't be decided again; unknown ids return None.
    assert run(repo.decide_refund(refund.id, False, "alex")).status == "approved"
    assert run(repo.decide_refund("R-NOPE", True, "sam")) is None


@pytest.mark.parametrize(
    ("order_id", "eligible", "reason_part"),
    [
        ("NW-1001", True, "within 14 days"),  # yearly, 6 days old
        ("NW-1002", False, "already been refunded"),
        ("NW-1003", False, "payment failed"),
        ("NW-1004", False, "Monthly plans"),
        ("NW-1005", False, "only be refunded within 14 days"),  # yearly, 30 days old
        ("NW-1007", True, "Duplicate charge"),  # second identical charge an hour later
        ("NW-1011", True, "Duplicate charge"),  # monthly duplicate is still refundable
    ],
)
def test_refund_policy(order_id, eligible, reason_part):
    repo = InMemoryAccountRepository(now=NOW)
    order = run(repo.get_order(order_id))
    result = refund_eligibility(order, run(repo.list_orders(order.customer_id)), now=NOW)
    assert result.eligible is eligible
    assert reason_part in result.reason
    assert result.max_amount_cents == (order.amount_cents if eligible else 0)


def test_refunds_over_fifty_dollars_need_approval():
    assert not needs_approval(5000)
    assert needs_approval(5001)
