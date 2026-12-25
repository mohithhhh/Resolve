r"""The Resolve agent graph.

    START -> start_turn -> guard -> supervisor --> knowledge_agent / account_agent / action_agent
                             |                \--> handoff (escalated to a human) --> remember
                             \--> blocked (prompt injection) --> remember

    <name>_agent --(tool calls?)--> <name>_tools --> <name>_agent ... --> remember --> END
                                         |
                       help-center search? --> grade --(relevant)--> <name>_agent
                                                 |
                                        (weak results) --> rewrite --> <name>_tools

    action_agent --(tool calls?)--> review --> action_tools
                                          \--> approval (paused until a person decides)

    <name>_agent --(final answer)--> check --(grounded)--> remember
                                       \--(unsupported claims)--> <name>_agent (retry once)

`guard` screens the customer's message for prompt injection; a flagged message gets a fixed
reply from `blocked` and never reaches an agent or a tool. The supervisor picks one agent per turn. Each agent has its own prompt and tools, and its
own tool node, so it can only run the tools it was given. Every help-center search is
graded; weak results trigger a rewritten search, up to MAX_QUERY_REWRITES times per turn.

Before an answer that used tools is final, `check` makes sure the tool results support it.
If not, the draft is removed and the agent tries once more with the unsupported claims
pointed out; if the retry fails too, the customer gets a safe reply offering a person.

Refunds over $50 stop at `approval`: `review` saves a pending refund, and the graph pauses with
`interrupt()`. A person approves or rejects it through the approval API, which resumes
the graph with `Command(resume={"approved": ..., "reviewer": ..., "note": ...})`.

With a store and a `user_id` in the run config, `start_turn` loads what is remembered about
the customer from earlier conversations, and `remember` saves what this turn taught us.
"""

from typing import Annotated, Any, Literal
from uuid import uuid4

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.store.base import BaseStore
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command, interrupt

from resolve.graph.knowledge import (
    SEARCH_TOOL_NAME,
    RetrieverProvider,
    cited_sources,
    make_search_tool,
)
from resolve.graph.prompts import (
    BLOCKED_MESSAGE,
    HANDOFF_MESSAGE,
    UNGROUNDED_MESSAGE,
    agent_prompt,
)
from resolve.guardrails.groundedness import GroundednessChecker, default_groundedness_checker
from resolve.guardrails.injection import InjectionDetector, default_injection_detector
from resolve.graph.routing import ROUTES, Route, Router, default_router
from resolve.graph.account_tools import (
    ACTION_TOOL_NAMES,
    READ_TOOL_NAMES,
    RepositoryProvider,
    make_account_tools,
)
from resolve.rag.grading import DocumentGrader, QueryRewriter, default_grading
from resolve import memory as customer_memory
from resolve.accounts import service
from resolve.accounts.models import money
from resolve.accounts.repository import get_account_repository
from resolve.rag.retriever import get_retriever

MAX_QUERY_REWRITES = 2
MAX_GROUNDING_RETRIES = 1
AGENT_NODES = tuple(f"{r}_agent" for r in ROUTES)


def _merge(left: dict | None, right: dict | None) -> dict:
    return {**(left or {}), **(right or {})}


class AgentState(MessagesState):
    # Reset at the start of every turn.
    search_attempts: int
    knowledge: Literal["none", "found", "not_found"]
    sources: list[dict[str, Any]]
    # The agent handling the current turn; kept so follow-ups can stay with it.
    route: Route
    # The supervisor's triage of the latest message (intent, sentiment, escalation).
    triage: dict[str, Any]
    escalated: bool
    # Set when a guardrail stopped the turn, e.g. {"type": "prompt_injection", "reason": ...}.
    guardrail: dict[str, Any] | None
    # Groundedness retries this turn, and the claims the last draft couldn't support.
    grounding_attempts: int
    unsupported: list[str]
    # Long-term memory: who the customer is (from the run config) and what we remember.
    user_id: str | None
    memory: str
    # Refund calls waiting for a person: tool call id -> what the approver is shown.
    held_refunds: dict[str, dict[str, Any]]
    # Kept for the whole conversation: assistant message id -> sources it cites.
    citations: Annotated[dict[str, list[dict[str, Any]]], _merge]
    # Assistant message id -> the trace of the turn that wrote it (for feedback scores).
    traces: Annotated[dict[str, str], _merge]


def _current_turn(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Messages after the customer's latest message."""
    for index in range(len(messages) - 1, -1, -1):
        if isinstance(messages[index], HumanMessage):
            return messages[index + 1 :]
    return messages


def _final_answer(messages: list[BaseMessage]) -> AIMessage | None:
    """The assistant's answer in the current turn: its last message with text."""
    for message in reversed(_current_turn(messages)):
        if isinstance(message, AIMessage) and message.text:
            return message
    return None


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
    router: Router | None = None,
    grader: DocumentGrader | None = None,
    rewriter: QueryRewriter | None = None,
    store: BaseStore | None = None,
    injection_detector: InjectionDetector | None = None,
    groundedness_checker: GroundednessChecker | None = None,
) -> CompiledStateGraph:
    router = router or default_router(model)
    injection_detector = injection_detector or default_injection_detector(model)
    groundedness_checker = groundedness_checker or default_groundedness_checker(model)
    if grader is None or rewriter is None:
        default_grader, default_rewriter = default_grading(model)
        grader = grader or default_grader
        rewriter = rewriter or default_rewriter

    if account_tools is None:
        account_tools = make_account_tools(account_repository_provider)
    by_name = {t.name: t for t in account_tools}
    search = make_search_tool(retriever_provider)
    agent_tools: dict[Route, list[BaseTool]] = {
        "knowledge": [search],
        "account": [*(by_name[n] for n in READ_TOOL_NAMES), search],
        "action": [*(by_name[n] for n in READ_TOOL_NAMES + ACTION_TOOL_NAMES), search],
    }

    async def start_turn(state: AgentState, config: RunnableConfig) -> dict:
        update: dict[str, Any] = {
            "search_attempts": 0, "knowledge": "none", "sources": [], "guardrail": None,
            "grounding_attempts": 0, "unsupported": [],
        }
        user_id = (config.get("configurable") or {}).get("user_id")
        update["user_id"] = user_id
        update["memory"] = ""
        if store is not None and user_id:
            update["memory"] = customer_memory.describe(await customer_memory.load(store, user_id))
        return update

    async def remember(state: AgentState, config: RunnableConfig) -> dict:
        user_id = state.get("user_id")
        if store is not None and user_id:
            question, turn = customer_memory.latest_turn(state["messages"])
            intent = (state.get("triage") or {}).get("intent", "other")
            await customer_memory.remember_turn(store, user_id, turn, question, intent)
        trace_id = (config.get("configurable") or {}).get("trace_id")
        answer = _final_answer(state["messages"])
        if trace_id and answer is not None and answer.id:
            return {"traces": {answer.id: trace_id}}
        return {}

    async def guard(state: AgentState) -> Command:
        check = await injection_detector.check(_latest_question(state["messages"]))
        if check.flagged:
            guardrail = {"type": "prompt_injection", "reason": check.reason}
            return Command(goto="blocked", update={"guardrail": guardrail})
        return Command(goto="supervisor")

    async def blocked(state: AgentState) -> dict:
        return {"messages": [AIMessage(content=BLOCKED_MESSAGE)]}

    async def supervisor(state: AgentState) -> Command:
        triage = await router.triage(state["messages"], state.get("route"))
        update: dict[str, Any] = {"route": triage.route, "triage": triage.model_dump()}
        if triage.escalate:
            return Command(goto="handoff", update={**update, "escalated": True})
        return Command(goto=f"{triage.route}_agent", update=update)

    async def handoff(state: AgentState) -> dict:
        return {"messages": [AIMessage(content=HANDOFF_MESSAGE)]}

    def make_agent(route: Route):
        model_with_tools = model.bind_tools(agent_tools[route])

        async def agent(state: AgentState) -> dict:
            prompt = agent_prompt(
                route, state.get("knowledge", "none"), state.get("memory", ""),
                state.get("unsupported"),
            )
            messages = [SystemMessage(prompt.template), *state["messages"]]
            # Links the generation to the Langfuse prompt version it used.
            config = {"metadata": {"langfuse_prompt": prompt.client}} if prompt.client else None
            response = await model_with_tools.ainvoke(messages, config)
            update: dict[str, Any] = {"messages": [response]}
            sources = state.get("sources") or []
            if sources and not response.tool_calls:
                response.id = response.id or str(uuid4())
                cited = cited_sources(str(response.text), sources)
                if cited:
                    update["citations"] = {response.id: cited}
            return update

        return agent

    def make_after_tools(route: Route):
        def after_tools(state: AgentState) -> str:
            return "grade" if _latest_search(state["messages"]) else f"{route}_agent"

        return after_tools

    async def grade(state: AgentState) -> Command:
        agent = f"{state['route']}_agent"
        tool_message, query = _latest_search(state["messages"])
        sources = tool_message.artifact or []
        attempts = state.get("search_attempts", 0) + 1
        relevant = await grader.grade(_latest_question(state["messages"]), query, sources)
        if relevant:
            return Command(
                goto=agent,
                update={"search_attempts": attempts, "knowledge": "found", "sources": sources},
            )
        if attempts <= MAX_QUERY_REWRITES:
            return Command(goto="rewrite", update={"search_attempts": attempts})
        return Command(
            goto=agent,
            update={"search_attempts": attempts, "knowledge": "not_found", "sources": []},
        )

    async def rewrite(state: AgentState) -> Command:
        messages = state["messages"]
        query = await rewriter.rewrite(_latest_question(messages), _search_queries(messages))
        call = {"name": SEARCH_TOOL_NAME, "args": {"query": query}, "id": f"rewrite-{uuid4().hex}"}
        return Command(
            goto=f"{state['route']}_tools",
            update={"messages": [AIMessage(content="", tool_calls=[call])]},
        )

    async def check(state: AgentState) -> Command:
        """Send the answer only if what the agent looked up supports it."""
        answer = state["messages"][-1]
        turn = _current_turn(state["messages"])
        contexts = [str(m.text) for m in turn if isinstance(m, ToolMessage)]
        # Nothing was looked up (a greeting, asking for an email), or the help center had
        # no answer and the agent said so: there is nothing to check against.
        if not contexts or state.get("knowledge") == "not_found":
            return Command(goto="remember")
        question = _latest_question(state["messages"])
        result = await groundedness_checker.check(
            question, str(answer.text), [*contexts, state.get("memory", "")]
        )
        if result.grounded:
            return Command(goto="remember", update={"unsupported": []})
        attempts = state.get("grounding_attempts", 0) + 1
        update: dict[str, Any] = {
            "messages": [RemoveMessage(id=answer.id)],
            "grounding_attempts": attempts,
            "unsupported": result.unsupported,
            "guardrail": {"type": "ungrounded", "unsupported": result.unsupported},
        }
        if attempts <= MAX_GROUNDING_RETRIES:
            return Command(goto=f"{state['route']}_agent", update=update)
        update["messages"].append(AIMessage(content=UNGROUNDED_MESSAGE))
        return Command(goto="remember", update=update)

    action_tool_node = ToolNode(agent_tools["action"])

    async def review(state: AgentState, config: RunnableConfig) -> Command:
        """Decide once which refund calls must wait for a person, and save them in state.

        `approval` re-runs from the top every time it is resumed, so it must not work
        this out again: after the first decision, that refund is no longer pending.
        """
        message = state["messages"][-1]
        thread_id = (config.get("configurable") or {}).get("thread_id")
        repo = await account_repository_provider()
        held: dict[str, dict[str, Any]] = {}
        for call in message.tool_calls:
            if call["name"] != "request_refund":
                continue
            args = call["args"]
            refund = await service.refund_needing_approval(
                repo, args.get("email", ""), args.get("order_id", ""),
                args.get("reason", ""), thread_id,
            )
            if refund is not None:
                held[call["id"]] = {
                    "type": "refund_approval",
                    "refund_id": refund.id,
                    "order_id": refund.order_id,
                    "amount_cents": refund.amount_cents,
                    "amount": money(refund.amount_cents),
                    "reason": refund.reason,
                }
        if not held:
            return Command(goto="action_tools")
        return Command(goto="approval", update={"held_refunds": held})

    async def approval(state: AgentState, config: RunnableConfig) -> Command:
        """Pause for each held refund, record the decisions, then run the other calls."""
        message = state["messages"][-1]
        held = state.get("held_refunds") or {}
        repo = await account_repository_provider()
        results: list[BaseMessage] = []
        for call_id, payload in held.items():
            # Pauses the graph until the approval API resumes it with a decision.
            decision = interrupt(payload)
            text = await service.apply_refund_decision(
                repo, payload["refund_id"], bool(decision.get("approved")),
                decision.get("reviewer") or "billing team", decision.get("note"),
            )
            results.append(ToolMessage(text, tool_call_id=call_id, name="request_refund"))

        others = [c for c in message.tool_calls if c["id"] not in held]
        if others:
            ran = await action_tool_node.ainvoke(
                {"messages": [AIMessage(content="", tool_calls=others)]}, config
            )
            results.extend(ran["messages"])
        searched = any(c["name"] == SEARCH_TOOL_NAME for c in others)
        return Command(
            goto="grade" if searched else "action_agent",
            update={"messages": results, "held_refunds": {}},
        )

    builder = StateGraph(AgentState)
    builder.add_node("start_turn", start_turn)
    builder.add_node("guard", guard, destinations=("supervisor", "blocked"))
    builder.add_node("blocked", blocked)
    builder.add_edge("blocked", "remember")
    builder.add_node("supervisor", supervisor, destinations=(*AGENT_NODES, "handoff"))
    builder.add_node("handoff", handoff)
    builder.add_edge("handoff", "remember")
    builder.add_node("remember", remember)
    builder.add_edge("remember", END)
    for route in ROUTES:
        builder.add_node(f"{route}_agent", make_agent(route))
        builder.add_node(
            f"{route}_tools", action_tool_node if route == "action" else ToolNode(agent_tools[route])
        )
        builder.add_conditional_edges(
            f"{route}_agent",
            tools_condition,
            {"tools": "review" if route == "action" else f"{route}_tools", END: "check"},
        )
        builder.add_conditional_edges(
            f"{route}_tools", make_after_tools(route), ["grade", f"{route}_agent"]
        )
    builder.add_node("check", check, destinations=(*AGENT_NODES, "remember"))
    builder.add_node("review", review, destinations=("action_tools", "approval"))
    builder.add_node("approval", approval, destinations=("action_agent", "grade"))
    builder.add_node("grade", grade, destinations=(*AGENT_NODES, "rewrite"))
    builder.add_node("rewrite", rewrite, destinations=tuple(f"{r}_tools" for r in ROUTES))

    builder.add_edge(START, "start_turn")
    builder.add_edge("start_turn", "guard")

    return builder.compile(checkpointer=checkpointer, store=store)

