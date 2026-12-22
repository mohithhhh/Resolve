"""The Resolve agent graph.

    START -> start_turn -> agent --(tool calls?)--> tools --> agent ... --> END
                                                      |
                                    help-center search? --> grade --(relevant)--> agent
                                                              |
                                                     (weak results) --> rewrite --> tools

Every help-center search is graded. Weak results trigger a rewritten search, up to
MAX_QUERY_REWRITES times per turn.
"""

from typing import Annotated, Any, Literal
from uuid import uuid4

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import Command

from resolve.graph.knowledge import (
    SEARCH_TOOL_NAME,
    RetrieverProvider,
    cited_sources,
    make_search_tool,
)
from resolve.graph.prompts import system_prompt
from resolve.graph.account_tools import RepositoryProvider, make_account_tools
from resolve.rag.grading import DocumentGrader, QueryRewriter, default_grading
from resolve.accounts.repository import get_account_repository
from resolve.rag.retriever import get_retriever

MAX_QUERY_REWRITES = 2


def _merge(left: dict | None, right: dict | None) -> dict:
    return {**(left or {}), **(right or {})}


class AgentState(MessagesState):
    # Reset at the start of every turn.
    search_attempts: int
    knowledge: Literal["none", "found", "not_found"]
    sources: list[dict[str, Any]]
    # Kept for the whole conversation: assistant message id -> sources it cites.
    citations: Annotated[dict[str, list[dict[str, Any]]], _merge]


def _current_turn(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Messages after the customer's latest message."""
    for index in range(len(messages) - 1, -1, -1):
        if isinstance(messages[index], HumanMessage):
            return messages[index + 1 :]
    return messages


def _latest_question(messages: list[BaseMessage]) -> str:
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return str(message.text)
    return ""


def _search_queries(messages: list[BaseMessage]) -> list[str]:
    """Help-center queries already tried in the current turn."""
    return [
        call["args"].get("query", "")
        for message in _current_turn(messages)
        if isinstance(message, AIMessage)
        for call in message.tool_calls
        if call["name"] == SEARCH_TOOL_NAME
    ]


def _latest_search(messages: list[BaseMessage]) -> tuple[ToolMessage, str] | None:
    """The newest search result in the last tool round, with the query that produced it."""
    queries = {
        call["id"]: call["args"].get("query", "")
        for message in messages
        if isinstance(message, AIMessage)
        for call in message.tool_calls
    }
    for message in reversed(messages):
        if not isinstance(message, ToolMessage):
            break
        if message.name == SEARCH_TOOL_NAME:
            return message, queries.get(message.tool_call_id, "")
    return None


def build_graph(
    model: BaseChatModel,
    checkpointer: BaseCheckpointSaver | None = None,
    *,
    retriever_provider: RetrieverProvider = get_retriever,
    account_repository_provider: RepositoryProvider = get_account_repository,
    account_tools: list[BaseTool] | None = None,
    grader: DocumentGrader | None = None,
    rewriter: QueryRewriter | None = None,
) -> CompiledStateGraph:
    if grader is None or rewriter is None:
        default_grader, default_rewriter = default_grading(model)
        grader = grader or default_grader
        rewriter = rewriter or default_rewriter

    if account_tools is None:
        account_tools = make_account_tools(account_repository_provider)
    tools = [*account_tools, make_search_tool(retriever_provider)]
    model_with_tools = model.bind_tools(tools)

    async def start_turn(state: AgentState) -> dict:
        return {"search_attempts": 0, "knowledge": "none", "sources": []}

    async def agent(state: AgentState) -> dict:
        prompt = system_prompt(state.get("knowledge", "none"))
        messages = [SystemMessage(prompt), *state["messages"]]
        response = await model_with_tools.ainvoke(messages)
        update: dict[str, Any] = {"messages": [response]}
        sources = state.get("sources") or []
        if sources and not response.tool_calls:
            response.id = response.id or str(uuid4())
            cited = cited_sources(str(response.text), sources)
            if cited:
                update["citations"] = {response.id: cited}
        return update

    def after_tools(state: AgentState) -> Literal["grade", "agent"]:
        return "grade" if _latest_search(state["messages"]) else "agent"

    async def grade(state: AgentState) -> Command[Literal["agent", "rewrite"]]:
        tool_message, query = _latest_search(state["messages"])
        sources = tool_message.artifact or []
        attempts = state.get("search_attempts", 0) + 1
        relevant = await grader.grade(_latest_question(state["messages"]), query, sources)
        if relevant:
            return Command(
                goto="agent",
                update={"search_attempts": attempts, "knowledge": "found", "sources": sources},
            )
        if attempts <= MAX_QUERY_REWRITES:
            return Command(goto="rewrite", update={"search_attempts": attempts})
        return Command(
            goto="agent",
            update={"search_attempts": attempts, "knowledge": "not_found", "sources": []},
        )

    async def rewrite(state: AgentState) -> dict:
        messages = state["messages"]
        query = await rewriter.rewrite(_latest_question(messages), _search_queries(messages))
        call = {"name": SEARCH_TOOL_NAME, "args": {"query": query}, "id": f"rewrite-{uuid4().hex}"}
        return {"messages": [AIMessage(content="", tool_calls=[call])]}

    builder = StateGraph(AgentState)
    builder.add_node("start_turn", start_turn)
    builder.add_node("agent", agent)
    builder.add_node("tools", ToolNode(tools))
    builder.add_node("grade", grade)
    builder.add_node("rewrite", rewrite)

    builder.add_edge(START, "start_turn")
    builder.add_edge("start_turn", "agent")
    builder.add_conditional_edges("agent", tools_condition)
    builder.add_conditional_edges("tools", after_tools)
    builder.add_edge("rewrite", "tools")

    return builder.compile(checkpointer=checkpointer)
