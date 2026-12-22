"""LangChain tools over the account service."""

from collections.abc import Awaitable, Callable

from langchain_core.tools import BaseTool, tool

from resolve.accounts import service
from resolve.accounts.repository import AccountRepository, get_account_repository

RepositoryProvider = Callable[[], Awaitable[AccountRepository]]

READ_TOOL_NAMES = ("lookup_customer", "list_orders", "get_order")
ACTION_TOOL_NAMES = ("request_refund",)


def make_account_tools(provider: RepositoryProvider = get_account_repository) -> list[BaseTool]:
    @tool
    async def lookup_customer(email: str) -> str:
        """Look up a customer's account and subscription by their email address."""
        return await service.customer_overview(await provider(), email)

    @tool
    async def list_orders(email: str) -> str:
        """List a customer's orders (newest first) by their email address."""
        return await service.list_orders(await provider(), email)

    @tool
    async def get_order(email: str, order_id: str) -> str:
        """Get one order (for example NW-1001) and whether it can be refunded. Needs the
        customer's email; orders are only shown to the customer who placed them."""
        return await service.order_details(await provider(), email, order_id)

    @tool
    async def request_refund(email: str, order_id: str, reason: str) -> str:
        """Request a refund for a customer's order. Only call this after the customer has
        clearly asked for a refund. The refund policy is applied automatically; refunds
        over $50 wait for approval by the billing team."""
        return await service.request_refund(await provider(), email, order_id, reason)

    return [lookup_customer, list_orders, get_order, request_refund]


async def load_mcp_account_tools(url: str | None = None) -> list[BaseTool]:
    """Load the account tools from the MCP server with `langchain-mcp-adapters`.

    With `url`, connects over streamable HTTP. Otherwise starts the server as a
    subprocess over stdio, passing this process's environment (for DATABASE_URL).
    """
    import os
    import sys
    from pathlib import Path

    from langchain_mcp_adapters.client import MultiServerMCPClient

    if url:
        connection = {"transport": "streamable_http", "url": url}
    else:
        backend_dir = str(Path(__file__).resolve().parents[2])
        env = {**os.environ, "PYTHONPATH": backend_dir}
        connection = {
            "transport": "stdio",
            "command": sys.executable,
            "args": ["-m", "resolve.mcp_server"],
            "env": env,
        }
    client = MultiServerMCPClient({"accounts": connection})
    return await client.get_tools()
