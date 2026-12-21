"""The Resolve agent graph.

    START -> agent -> (tool calls?) -> tools -> agent -> ... -> END
"""

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import SystemMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from resolve.graph.knowledge import RetrieverProvider, make_search_tool
from resolve.graph.prompts import SYSTEM_PROMPT
from resolve.graph.tools import lookup_order
from resolve.rag.retriever import get_retriever


def build_graph(
    model: BaseChatModel,
    checkpointer: BaseCheckpointSaver | None = None,
    *,
    retriever_provider: RetrieverProvider = get_retriever,
) -> CompiledStateGraph:
    tools = [lookup_order, make_search_tool(retriever_provider)]
    model_with_tools = model.bind_tools(tools)

    async def agent(state: MessagesState) -> dict:
        messages = [SystemMessage(SYSTEM_PROMPT), *state["messages"]]
        response = await model_with_tools.ainvoke(messages)
        return {"messages": [response]}

    builder = StateGraph(MessagesState)
    builder.add_node("agent", agent)
    builder.add_node("tools", ToolNode(tools))
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", tools_condition)
    builder.add_edge("tools", "agent")

    return builder.compile(checkpointer=checkpointer)
