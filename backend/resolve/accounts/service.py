"""Account operations used by the agent's tools and the MCP server.

Every lookup is scoped to the customer's email, so one customer can never see another
customer's orders. Results are short plain-text summaries for the model to read.
"""

from resolve.accounts.models import Order, money
from resolve.accounts.policy import needs_approval, refund_eligibility
from resolve.accounts.repository import AccountRepository

NOT_FOUND = "No Northwind Cloud account uses the email {email}."


def _order_line(order: Order) -> str:
    status = order.status.replace("_", " ")
    return (
        f"{order.id}: {order.description}, {money(order.amount_cents)}, {status}, "
        f"{order.created_at:%Y-%m-%d}"
    )


async def customer_overview(repo: AccountRepository, email: str) -> str:
    customer = await repo.get_customer_by_email(email)
    if customer is None:
        return NOT_FOUND.format(email=email)
    lines = [f"Customer {customer.id}: {customer.name} <{customer.email}>"]
    subscription = await repo.get_subscription(customer.id)
    if subscription:
        renews = f", renews {subscription.renews_on:%Y-%m-%d}" if subscription.renews_on else ""
        lines.append(
            f"Plan: {subscription.plan.title()} ({subscription.billing_period}), "
            f"{subscription.seats} seats, status {subscription.status.replace('_', ' ')}{renews}"
        )
    return "\n".join(lines)


async def list_orders(repo: AccountRepository, email: str) -> str:
    customer = await repo.get_customer_by_email(email)
    if customer is None:
        return NOT_FOUND.format(email=email)
    orders = await repo.list_orders(customer.id)
    if not orders:
        return f"{customer.name} has no orders."
    return "Orders, newest first:\n" + "\n".join(_order_line(o) for o in orders)


async def _customer_order(repo: AccountRepository, email: str, order_id: str):
    customer = await repo.get_customer_by_email(email)
    order = await repo.get_order(order_id)
    if customer is None or order is None or order.customer_id != customer.id:
        return None, None
    return customer, order


async def order_details(repo: AccountRepository, email: str, order_id: str) -> str:
    customer, order = await _customer_order(repo, email, order_id)
    if order is None:
        return f"No order {order_id.strip().upper()} found for {email}."
    eligibility = refund_eligibility(order, await repo.list_orders(customer.id))
    refund = (
        f"Refund: eligible, up to {money(eligibility.max_amount_cents)}. {eligibility.reason}"
        if eligibility.eligible
        else f"Refund: not eligible. {eligibility.reason}"
    )
    return f"Order {_order_line(order)}\n{refund}"


async def request_refund(repo: AccountRepository, email: str, order_id: str, reason: str) -> str:
    customer, order = await _customer_order(repo, email, order_id)
    if order is None:
        return f"No order {order_id.strip().upper()} found for {email}."
    pending = [r for r in await repo.list_refunds("pending_approval") if r.order_id == order.id]
    if pending:
        return f"Refund {pending[0].id} for {order.id} is already waiting for approval."
    eligibility = refund_eligibility(order, await repo.list_orders(customer.id))
    if not eligibility.eligible:
        return f"Refund not possible for {order.id}. {eligibility.reason}"

    amount = eligibility.max_amount_cents
    if needs_approval(amount):
        refund = await repo.create_refund(order, amount, reason, "pending_approval")
        return (
            f"Refund {refund.id} of {money(amount)} for {order.id} is waiting for approval by "
            "the billing team. The customer will get an email when it is decided."
        )
    refund = await repo.create_refund(order, amount, reason, "approved")
    return (
        f"Refund {refund.id} of {money(amount)} for {order.id} was approved. It usually "
        "appears within 5 to 10 business days."
    )
