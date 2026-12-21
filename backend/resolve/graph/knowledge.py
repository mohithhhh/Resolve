"""The help-center search tool."""

import re
from collections.abc import Awaitable, Callable
from typing import Any

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.tools import BaseTool, tool

from resolve.rag.retriever import get_retriever

SEARCH_TOOL_NAME = "search_help_center"
NO_RESULTS = "No help-center articles matched this search."

RetrieverProvider = Callable[[], Awaitable[BaseRetriever]]


def source_from_document(number: int, document: Document) -> dict[str, Any]:
    meta = document.metadata
    return {
        "number": number,
        "title": meta.get("title", ""),
        "section": meta.get("section", ""),
        "source": meta.get("source", ""),
        "content": document.page_content,
    }


_CITATION = re.compile(r"\[(\d+)\]")


def cited_sources(answer: str, sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The sources an answer cites as [n], without their full text."""
    numbers = {int(n) for n in _CITATION.findall(answer)}
    return [
        {key: s[key] for key in ("number", "title", "section", "source")}
        for s in sources
        if s["number"] in numbers
    ]


def format_sources(sources: list[dict[str, Any]]) -> str:
    """Numbered excerpts the model can cite as [1], [2], ..."""
    if not sources:
        return NO_RESULTS
    blocks = []
    for s in sources:
        heading = f"{s['title']} › {s['section']}" if s["section"] else s["title"]
        blocks.append(f"[{s['number']}] {heading} ({s['source']})\n{s['content']}")
    return "\n\n".join(blocks)


def make_search_tool(retriever_provider: RetrieverProvider = get_retriever) -> BaseTool:
    @tool(SEARCH_TOOL_NAME, response_format="content_and_artifact")
    async def search_help_center(query: str) -> tuple[str, list[dict[str, Any]]]:
        """Search the Northwind Cloud help center for how-to guides and policies (plans and
        pricing, billing, refunds, account, security, projects, integrations, team settings).
        Use a short, specific search query."""
        retriever = await retriever_provider()
        documents = await retriever.ainvoke(query)
        sources = [source_from_document(i, d) for i, d in enumerate(documents, start=1)]
        return format_sources(sources), sources

    return search_help_center
