import asyncio
from datetime import UTC, datetime

import pytest

from resolve.accounts.repository import InMemoryAccountRepository
from resolve.graph.account_tools import make_account_tools

NOW = datetime.now(UTC)


@pytest.fixture
def tools():
    repository = InMemoryAccountRepository(now=NOW)

    async def provide():
        return repository

    tools = {t.name: t for t in make_account_tools(provide)}
    tools["_repo"] = repository
    return tools


def call(tools, name, **args) -> str:
    return asyncio.run(tools[name].ainvoke(args))


def test_lookup_customer_shows_plan(tools):
    text = call(tools, "lookup_customer", email="ava@acme.test")
    assert "Ava Patel" in text
    assert "Team (yearly), 18 seats, status active" in text


def test_unknown_email(tools):
    assert (call(tools, "list_orders", email="x@y.test")
            == "No Northwind Cloud account uses the email x@y.test.")


def test_list_orders_newest_first(tools):
    lines = call(tools, "list_orders", email="ben@brightlabs.test").splitlines()
    assert [line.split(":")[0] for line in lines[1:]] == ["NW-1011", "NW-1004", "NW-1002"]


def test_get_order_includes_refund_eligibility(tools):
    text = call(tools, "get_order", email="dana@pixelforge.test", order_id="nw-1005")
    assert "NW-1005: Pro (yearly), $290.00, paid" in text
    assert "Refund: not eligible. Yearly plans can only be refunded within 14 days" in text


def test_orders_are_only_shown_to_their_owner(tools):
    text = call(tools, "get_order", email="ben@brightlabs.test", order_id="NW-1001")
    assert text == "No order NW-1001 found for ben@brightlabs.test."
    assert "$480" not in text


def test_small_eligible_refund_is_approved_right_away(tools):
    text = call(tools, "request_refund", email="ben@brightlabs.test", order_id="NW-1011",
                reason="Charged twice")
    assert "of $29.00 for NW-1011 was approved" in text
    assert asyncio.run(tools["_repo"].get_order("NW-1011")).status == "refunded"


def test_large_refund_waits_for_approval_and_is_not_duplicated(tools):
    first = call(tools, "request_refund", email="ava@acme.test", order_id="NW-1001",
                 reason="Bought the wrong plan")
    assert "of $480.00 for NW-1001 is waiting for approval" in first
    again = call(tools, "request_refund", email="ava@acme.test", order_id="NW-1001", reason="x")
    assert "is already waiting for approval" in again
    assert asyncio.run(tools["_repo"].get_order("NW-1001")).status == "paid"


def test_ineligible_refund_is_refused(tools):
    text = call(tools, "request_refund", email="fatima@studio.test", order_id="NW-1008", reason="x")
    assert text.startswith("Refund not possible for NW-1008. Monthly plans are not refunded")
    assert asyncio.run(tools["_repo"].list_refunds()) == []
