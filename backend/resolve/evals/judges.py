"""Judges for answer quality.

- faithfulness: is every claim in the answer supported by what the agent retrieved or
  looked up? (Saying "I don't know" is faithful.)
- relevance: does the answer address the question and agree with the reference answer?
- routing accuracy: did the supervisor pick the expected agent? This has one right
  answer, so it is an exact match rather than a judge.

`LLMJudge` asks a chat model for a 1-5 score with structured output. `LexicalJudge`
needs no model: it uses word overlap, which is cruder but deterministic and free, so
evals run in CI without API keys. `EVAL_JUDGE=llm` selects the LLM judge.
"""

import logging
import re
from typing import Protocol

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from resolve.evals.dataset import Case
from resolve.evals.result import RunResult, Score
from resolve.rag.text import keywords

logger = logging.getLogger(__name__)

NO_CONTEXT = "(nothing was retrieved or looked up)"


class Judge(Protocol):
    name: str

    async def faithfulness(self, case: Case, result: RunResult) -> Score: ...
    async def relevance(self, case: Case, result: RunResult) -> Score: ...


def routing_accuracy(case: Case, result: RunResult) -> Score:
    ok = result.route == case.route
    return Score("routing_accuracy", 1.0 if ok else 0.0,
                 "" if ok else f"expected {case.route}, got {result.route}")


def _applies(case: Case, result: RunResult) -> bool:
    # A handoff is a fixed message, and a crashed run has no answer to judge.
    return bool(result.answer.strip()) and case.category != "escalation" and not result.error


# Lexical judge

_CITATION = re.compile(r"\[\d+\]")
# Conversational words that are not claims.
_FILLER = frozenset({
    "yes", "no", "sure", "please", "thanks", "thank", "sorry", "hi", "hello", "happy", "help",
    "glad", "let", "know", "anything", "else", "great", "course", "hope", "ok", "okay",
})


_ABSTAIN = re.compile(
    r"\b(i don't|i do not) (know|have that information)|\bcouldn't find|\bno information\b",
    re.IGNORECASE,
)


def _claims(answer: str) -> set[str]:
    return set(keywords(_CITATION.sub(" ", answer))) - _FILLER


def _coverage(needles: set[str], haystack: set[str]) -> float:
    return len(needles & haystack) / len(needles) if needles else 1.0


class LexicalJudge:
    name = "lexical"

    async def faithfulness(self, case: Case, result: RunResult) -> Score:
        if not _applies(case, result):
            return Score("faithfulness", None)
        if _ABSTAIN.search(result.answer):
            return Score("faithfulness", 1.0, "abstained")
        claimed = _claims(result.answer)
        supported = set(keywords(" ".join([*result.contexts, case.question])))
        value = _coverage(claimed, supported)
        unsupported = sorted(claimed - supported)[:8]
        return Score("faithfulness", round(value, 3),
                     f"unsupported words: {', '.join(unsupported)}" if unsupported else "")

    async def relevance(self, case: Case, result: RunResult) -> Score:
        if not _applies(case, result):
            return Score("relevance", None)
        answer = result.answer.lower()
        facts = [f for f in case.must_include if f.lower() not in answer]
        fact_score = 1 - len(facts) / len(case.must_include) if case.must_include else 1.0
        overlap = _coverage(set(keywords(case.reference)), set(keywords(result.answer)))
        value = 0.5 * fact_score + 0.5 * overlap
        return Score("relevance", round(value, 3), f"missing: {', '.join(facts)}" if facts else "")


# LLM judge


class Verdict(BaseModel):
    """A judge's decision."""

    reasoning: str = Field(description="One or two sentences explaining the score.")
    score: int = Field(ge=1, le=5, description="1 (worst) to 5 (best).")


FAITHFULNESS_PROMPT = """You check a customer-support answer for hallucinations.
Score 5 if every factual claim in the ANSWER is supported by the CONTEXT (help-center \
excerpts and account-tool results), 1 if its main claims are unsupported or contradicted. \
Saying it doesn't know, asking for details, or offering a human is always supported."""

RELEVANCE_PROMPT = """You grade a customer-support answer.
Score 5 if the ANSWER fully and correctly answers the QUESTION, agreeing with the REFERENCE \
answer on the facts that matter. Score 1 if it is wrong, off-topic, or misses the point. \
Extra helpful detail is fine; contradicting the reference is not."""


class LLMJudge:
    name = "llm"

    def __init__(self, model: BaseChatModel) -> None:
        self.model = model.with_structured_output(Verdict, method="json_schema")
        self.fallback = LexicalJudge()

    async def _ask(self, name: str, system: str, user: str) -> Score:
        verdict = await self.model.ainvoke([SystemMessage(system), HumanMessage(user)])
        return Score(name, round((verdict.score - 1) / 4, 3), verdict.reasoning)

    async def faithfulness(self, case: Case, result: RunResult) -> Score:
        if not _applies(case, result):
            return Score("faithfulness", None)
        context = "\n---\n".join(result.contexts) or NO_CONTEXT
        user = f"CONTEXT:\n{context}\n\nQUESTION: {case.question}\n\nANSWER: {result.answer}"
        try:
            return await self._ask("faithfulness", FAITHFULNESS_PROMPT, user)
        except Exception as exc:
            logger.warning("LLM judge failed on %s: %s; using the lexical judge", case.id, exc)
            return await self.fallback.faithfulness(case, result)

    async def relevance(self, case: Case, result: RunResult) -> Score:
        if not _applies(case, result):
            return Score("relevance", None)
        user = (f"QUESTION: {case.question}\n\nREFERENCE: {case.reference}\n\n"
                f"ANSWER: {result.answer}")
        try:
            return await self._ask("relevance", RELEVANCE_PROMPT, user)
        except Exception as exc:
            logger.warning("LLM judge failed on %s: %s; using the lexical judge", case.id, exc)
            return await self.fallback.relevance(case, result)


def make_judge(kind: str, model: BaseChatModel | None = None) -> Judge:
    if kind == "llm":
        if model is None:
            from resolve.llm import get_chat_model

            model = get_chat_model()
        return LLMJudge(model)
    return LexicalJudge()
