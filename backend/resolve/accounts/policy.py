"""Refund rules, matching the help center's refund policy article."""

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from resolve.accounts.models import Order

REFUND_WINDOW = timedelta(days=14)
DUPLICATE_WINDOW = timedelta(days=1)
APPROVAL_THRESHOLD_CENTS = 5000  # refunds above $50 need a human's approval


@dataclass(frozen=True)
class Eligibility:
    eligible: bool
    reason: str
    max_amount_cents: int = 0


def is_duplicate(order: Order, customer_orders: list[Order]) -> bool:
    """A second identical charge within a day of an earlier one."""
    return any(
        other.id != order.id
        and other.status in ("paid", "refunded")
        and other.description == order.description
        and other.amount_cents == order.amount_cents
        and timedelta(0) <= order.created_at - other.created_at <= DUPLICATE_WINDOW
        for other in customer_orders
    )


def refund_eligibility(
    order: Order, customer_orders: list[Order], now: datetime | None = None
) -> Eligibility:
    now = now or datetime.now(UTC)
    if order.status == "refunded":
        return Eligibility(False, "This order has already been refunded.")
    if order.status == "payment_failed":
        return Eligibility(False, "This payment failed, so there was no charge to refund.")
    if is_duplicate(order, customer_orders):
        return Eligibility(True, "Duplicate charge: refunded in full.", order.amount_cents)
    if order.billing_period == "monthly":
        return Eligibility(
            False, "Monthly plans are not refunded. The customer can cancel at any time."
        )
    if now - order.created_at <= REFUND_WINDOW:
        return Eligibility(
            True, "Yearly plan within 14 days of purchase: full refund.", order.amount_cents
        )
    return Eligibility(False, "Yearly plans can only be refunded within 14 days of purchase.")


def needs_approval(amount_cents: int) -> bool:
    return amount_cents > APPROVAL_THRESHOLD_CENTS
