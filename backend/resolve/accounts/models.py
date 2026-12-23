"""Account records. Money is stored in cents."""

from dataclasses import dataclass
from datetime import date, datetime
from typing import Literal

Plan = Literal["free", "pro", "team", "business"]
BillingPeriod = Literal["monthly", "yearly"]
SubscriptionStatus = Literal["active", "past_due", "cancelled"]
OrderStatus = Literal["paid", "refunded", "payment_failed"]
RefundStatus = Literal["pending_approval", "approved", "rejected"]


@dataclass(frozen=True)
class Customer:
    id: str
    name: str
    email: str


@dataclass(frozen=True)
class Subscription:
    id: str
    customer_id: str
    plan: Plan
    billing_period: BillingPeriod
    status: SubscriptionStatus
    seats: int
    started_on: date
    renews_on: date | None


@dataclass(frozen=True)
class Order:
    id: str
    customer_id: str
    description: str
    billing_period: BillingPeriod
    amount_cents: int
    status: OrderStatus
    created_at: datetime


@dataclass(frozen=True)
class Refund:
    id: str
    order_id: str
    customer_id: str
    amount_cents: int
    reason: str
    status: RefundStatus
    requested_at: datetime
    decided_at: datetime | None = None
    decided_by: str | None = None
    note: str | None = None
    # The conversation that asked for the refund, so an approval can resume it.
    thread_id: str | None = None


def money(cents: int) -> str:
    return f"${cents / 100:,.2f}"
