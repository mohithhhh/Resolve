"""Check that an answer is backed by what the agent looked up, before it is sent.

The facts customers act on, and models most often get wrong, are specific: prices, refund
windows, limits, dates, order numbers and email addresses. The lexical checker (no model
calls) finds those in the answer and makes sure each one appears in the tool results, the
question or what we remember about the customer. The LLM checker (GROUNDEDNESS_CHECK=llm,
the default) asks the chat model to list every claim the sources don't support, and falls
back to the lexical check if the call fails.
"""

import logging
import re
from typing import Protocol

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, Field

from resolve.config import get_settings

logger = logging.getLogger(__name__)


class Grounding(BaseModel):
    grounded: bool
    unsupported: list[str] = []


class GroundednessChecker(Protocol):
    async def check(self, question: str, answer: str, contexts: list[str]) -> Grounding: ...


_CITATION = re.compile(r"\[\d+\]")
_LIST_MARKER = re.compile(r"(?m)^\s*\d+[.)]\s")
_FACTS = re.compile(
    r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"  # email addresses
    r"|\b[A-Z]{1,4}-\d{3,}\b"  # order and refund ids
    r"|[$€£]\s?\d[\d,]*(?:\.\d+)?"  # money
    r"|\b\d[\d,]*(?:\.\d+)?\s?%"  # percentages
    r"|\b\d[\d,]*(?:\.\d+)?\b"  # any other number
)


def _normalize(fact: str) -> str:
    return re.sub(r"[\s,]", "", fact).rstrip(".").lower()


def facts(text: str) -> list[str]:
    """Specific facts stated in a text, without citation markers or list numbering."""
    text = _LIST_MARKER.sub(" ", _CITATION.sub(" ", text))
    seen: dict[str, str] = {}
    for match in _FACTS.finditer(text):
        seen.setdefault(_normalize(match.group(0)), match.group(0).strip())
    return list(seen.values())


def _supported(fact: str, sources: str) -> bool:
    wanted = _normalize(fact)
    if wanted.endswith(".00"):
        wanted = wanted[:-3]
    return wanted.lstrip("$€£") in sources


class LexicalGroundednessChecker:
    async def check(self, question: str, answer: str, contexts: list[str]) -> Grounding:
        sources = _normalize(" ".join([question, *contexts]))
        unsupported = [fact for fact in facts(answer) if not _supported(fact, sources)]
        return Grounding(grounded=not unsupported, unsupported=unsupported)


class _Verdict(BaseModel):
    unsupported_claims: list[str] = Field(
        description="Claims in the answer that the sources do not support; empty if none"
    )


CHECK_PROMPT = """You check a support assistant's answer before it is sent to a customer.

List each claim in the answer that the sources below do not support: facts, numbers, \
prices, dates, steps or policies that are missing from the sources or contradict them. \
Greetings, offers to help, questions to the customer and saying it doesn't know are not \
claims. Return an empty list if everything is supported.

Customer's question:
{question}

Sources:
{sources}

Answer:
{answer}"""


class LLMGroundednessChecker:
    def __init__(self, model: BaseChatModel) -> None:
        self.lexical = LexicalGroundednessChecker()
        self.checker = model.with_structured_output(_Verdict, method="json_schema")

    async def check(self, question: str, answer: str, contexts: list[str]) -> Grounding:
        prompt = CHECK_PROMPT.format(
            question=question, sources="\n\n".join(contexts) or "(none)", answer=answer
        )
        try:
            verdict = await self.checker.ainvoke(prompt)
        except Exception:  # never fail a turn because the checker did
            logger.exception("Groundedness check failed; using the lexical check")
            return await self.lexical.check(question, answer, contexts)
        claims = [c for c in verdict.unsupported_claims if c.strip()]
        return Grounding(grounded=not claims, unsupported=claims)


class NoGroundednessChecker:
    async def check(self, question: str, answer: str, contexts: list[str]) -> Grounding:
        return Grounding(grounded=True)


def default_groundedness_checker(model: BaseChatModel) -> GroundednessChecker:
    mode = get_settings().groundedness_check
    if mode == "lexical":
        return LexicalGroundednessChecker()
    if mode == "off":
        return NoGroundednessChecker()
    return LLMGroundednessChecker(model)
