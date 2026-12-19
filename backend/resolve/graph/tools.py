"""Agent tools.

The order data below is a placeholder. It is replaced by SQL-backed tools in week 3.
"""

from langchain_core.tools import tool

_ORDERS: dict[str, dict[str, str]] = {
    "NW-1001": {"plan": "Team (annual)", "status": "paid", "amount": "$480.00"},
    "NW-1002": {"plan": "Pro (monthly)", "status": "refunded", "amount": "$29.00"},
    "NW-1003": {"plan": "Business (annual)", "status": "payment failed", "amount": "$1,200.00"},
}


@tool
def lookup_order(order_id: str) -> str:
    """Look up a Northwind Cloud order by its ID (for example NW-1001)."""
    order = _ORDERS.get(order_id.strip().upper())
    if order is None:
        return f"No order found with ID {order_id}."
    return (
        f"Order {order_id.upper()}: plan {order['plan']}, "
        f"amount {order['amount']}, status {order['status']}."
    )


TOOLS = [lookup_order]
