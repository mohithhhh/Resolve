"""MCP server exposing the account tools.

    PYTHONPATH=backend python -m resolve.mcp_server          # stdio, for local MCP clients
    PYTHONPATH=backend python -m resolve.mcp_server --http   # streamable HTTP on :8765/mcp

The agent can load these tools through `langchain-mcp-adapters` (ACCOUNT_TOOLS=mcp).
The HTTP transport has no authentication: run it only on a private network.
"""

import argparse

from mcp.server.fastmcp import FastMCP

from resolve.accounts import service
from resolve.accounts.repository import get_account_repository

mcp = FastMCP("northwind-accounts", instructions="Northwind Cloud customer accounts.")


@mcp.tool()
async def lookup_customer(email: str) -> str:
    """Look up a customer's account and subscription by their email address."""
    return await service.customer_overview(await get_account_repository(), email)


@mcp.tool()
async def list_orders(email: str) -> str:
    """List a customer's orders (newest first) by their email address."""
    return await service.list_orders(await get_account_repository(), email)


@mcp.tool()
async def get_order(email: str, order_id: str) -> str:
    """Get one order (for example NW-1001) and whether it can be refunded. Needs the
    customer's email; orders are only shown to the customer who placed them."""
    return await service.order_details(await get_account_repository(), email, order_id)


@mcp.tool()
async def request_refund(email: str, order_id: str, reason: str) -> str:
    """Request a refund for a customer's order. Only call this after the customer has
    clearly asked for a refund. The refund policy is applied automatically; refunds
    over $50 wait for approval by the billing team."""
    return await service.request_refund(await get_account_repository(), email, order_id, reason)


def main() -> None:
    parser = argparse.ArgumentParser(description="Northwind Cloud accounts MCP server")
    parser.add_argument("--http", action="store_true", help="serve streamable HTTP")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if args.http:
        mcp.settings.port = args.port
        mcp.run(transport="streamable-http")
    else:
        mcp.run()


if __name__ == "__main__":
    main()
