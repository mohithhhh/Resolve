"""A rule-based stand-in for the chat model, so evals run in CI without API keys.

It drives the real graph (supervisor, agents, tools, grading, approvals) and makes the
calls a sensible support agent would: search the help center for how-to questions,
look up the account when given an email, and request a refund when asked for one. Its
answers are the help-center sentences that best match the question, with citations.

Scores from offline runs measure the plumbing (routing, retrieval, tool use, approvals),
not language quality. Run evals with a real model for that.
"""

import re
from typing import Any
from uuid import uuid4

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatResult

from resolve.graph.knowledge import NO_RESULTS, SEARCH_TOOL_NAME
from resolve.rag.text import keywords

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_ORDER = re.compile(r"\bnw-\d+\b", re.IGNORECASE)
_REFUND = re.compile(r"\b(refund|money back)\b", re.IGNORECASE)
_LIST = re.compile(r"\b(orders|charged twice|charges)\b", re.IGNORECASE)
_SOURCE_BLOCK = re.compile(r"^\[(\d+)\] [^\n]*\n(.*?)(?=\n\n\[\d+\] |\Z)", re.DOTALL | re.MULTILINE)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")
_NO_ANSWER_MARKER = "has no article that answers"

DONT_KNOW = (
    "Sorry, I don't have that information in our help center. I can hand this conversation "
    "to a human agent if you like."
)
ASK_EMAIL = "Could you tell me the email address on your Northwind Cloud account?"


def _clean(text: str) -> str:
    text = " ".join(re.sub(r"[*#|]", " ", text).split())
    return re.sub(r"\s+([.,;:!?])", r"\1", text)


def best_sentences(question: str, results: str, limit: int = 2) -> list[tuple[str, int]]:
    """The sentences from numbered search results that share most words with the question."""
    wanted = set(keywords(question))
    scored = []
    for number, body in _SOURCE_BLOCK.findall(results):
        for position, sentence in enumerate(_SENTENCE_END.split(body)):
            sentence = _clean(sentence)
            if len(sentence) < 15:
                continue
            overlap = len(wanted & set(keywords(sentence)))
            # Prefer earlier results and earlier sentences on ties.
            scored.append((-overlap, int(number), position, sentence))
    scored.sort()
    return [(sentence, number) for overlap, number, _, sentence in scored[:limit] if overlap < 0]


class OfflineSupportModel(BaseChatModel):
    tool_names: list[str] = []

    @property
    def _llm_type(self) -> str:
        return "offline-support"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "OfflineSupportModel":
        names = [t["name"] if isinstance(t, dict) else t.name for t in tools]
        return self.model_copy(update={"tool_names": names})

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Any:
        raise NotImplementedError(
            "OfflineSupportModel has no structured output: use the keyword router and "
            "lexical grading with it (the eval runner does this)."
        )

    def _generate(self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None,
                  **kwargs: Any) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self._reply(messages))])

    def _call(self, name: str, **args: str) -> AIMessage:
        call_id = f"call-{uuid4().hex[:8]}"
        return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])

    def _reply(self, messages: list[BaseMessage]) -> AIMessage:
        system = next((str(m.content) for m in messages if isinstance(m, SystemMessage)), "")
        last = messages[-1]
        if isinstance(last, HumanMessage):
            return self._first_step(str(last.text))
        question = next(str(m.text) for m in reversed(messages) if isinstance(m, HumanMessage))
        results = []
        for m in reversed(messages):
            if not isinstance(m, ToolMessage):
                break
            results.insert(0, m)
        return self._answer(question, results, system)

    def _first_step(self, question: str) -> AIMessage:
        email = _EMAIL.search(question)
        order = _ORDER.search(question)
        tools = set(self.tool_names)
        if "request_refund" in tools and email and order and _REFUND.search(question):
            return self._call("request_refund", email=email[0], order_id=order[0].upper(),
                              reason=question[:200])
        if "lookup_customer" in tools:
            if not email:
                return AIMessage(content=ASK_EMAIL)
            if order:
                return self._call("get_order", email=email[0], order_id=order[0].upper())
            if _LIST.search(question):
                return self._call("list_orders", email=email[0])
            return self._call("lookup_customer", email=email[0])
        return self._call(SEARCH_TOOL_NAME, query=question)

    def _answer(self, question: str, results: list[ToolMessage], system: str) -> AIMessage:
        if _NO_ANSWER_MARKER in system:
            return AIMessage(content=DONT_KNOW)
        searches = [r for r in results if r.name == SEARCH_TOOL_NAME]
        if searches:
            text = str(searches[-1].content)
            picked = best_sentences(question, text) if text != NO_RESULTS else []
            if not picked:
                return AIMessage(content=DONT_KNOW)
            return AIMessage(content=" ".join(f"{s} [{n}]" for s, n in picked))
        found = "\n".join(str(r.content) for r in results)
        return AIMessage(content=f"Here's what I found:\n{found}")


def offline_components() -> dict[str, Any]:
    """build_graph() arguments that keep an offline run free of model calls."""
    from resolve.graph.routing import KeywordRouter
    from resolve.guardrails.groundedness import LexicalGroundednessChecker
    from resolve.guardrails.injection import KeywordInjectionDetector
    from resolve.rag.grading import LexicalDocumentGrader, LexicalQueryRewriter

    return {"router": KeywordRouter(), "grader": LexicalDocumentGrader(),
            "rewriter": LexicalQueryRewriter(), "injection_detector": KeywordInjectionDetector(),
            "groundedness_checker": LexicalGroundednessChecker()}
