"""Corrective RAG helpers: grade retrieved documents and rewrite weak search queries.

The LLM versions are used in production (`RAG_GRADING=llm`, the default). The lexical
versions need no model and are used for tests and keyless local runs (`RAG_GRADING=lexical`).
"""

import logging
import re
from typing import Any, Protocol

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from resolve.config import get_settings
from resolve.rag.text import keywords, tokenize

logger = logging.getLogger(__name__)

Source = dict[str, Any]


class DocumentGrader(Protocol):
    async def grade(self, question: str, query: str, sources: list[Source]) -> bool: ...


class QueryRewriter(Protocol):
    async def rewrite(self, question: str, previous_queries: list[str]) -> str: ...


# --- Lexical -------------------------------------------------------------------------------

SYNONYMS = {
    "money back": "refund",
    "reimburse": "refund",
    "annual": "yearly",
    "annually": "yearly",
    "people": "users",
    "seats": "users",
    "declined": "failed payment",
    "bounced": "failed payment",
    "price": "pricing plans",
    "cost": "pricing plans",
    "log in": "sign in",
    "login": "sign in",
    "2fa": "two-factor authentication",
    "gantt": "timeline",
    "sso": "single sign-on saml",
    "leave": "cancel subscription",
}


class LexicalDocumentGrader:
    """Relevant when some excerpt covers at least `threshold` of the query's terms."""

    def __init__(self, threshold: float = 0.5) -> None:
        self.threshold = threshold

    async def grade(self, question: str, query: str, sources: list[Source]) -> bool:
        terms = set(tokenize(query))
        if not terms or not sources:
            return False
        for source in sources:
            text = f"{source['title']} {source['section']} {source['content']}"
            if len(terms & set(tokenize(text))) / len(terms) >= self.threshold:
                return True
        return False


class LexicalQueryRewriter:
    """Swaps everyday words for help-center vocabulary and drops filler words."""

    async def rewrite(self, question: str, previous_queries: list[str]) -> str:
        text = question.lower()
        for phrase, replacement in SYNONYMS.items():
            text = re.sub(rf"\b{re.escape(phrase)}\b", replacement, text)
        question_words = list(dict.fromkeys(keywords(question)))
        last = previous_queries[-1] if previous_queries else ""
        candidates = [
            " ".join(dict.fromkeys(keywords(text))),  # help-center vocabulary
            " ".join(question_words),
            " ".join(dict.fromkeys(keywords(f"{question} {last}"))),
            # Single words, longest (usually most specific) first.
            *sorted(question_words, key=len, reverse=True),
        ]
        tried = {q.strip().lower() for q in previous_queries}
        fresh = [c for c in candidates if c and c not in tried]
        return fresh[0] if fresh else (candidates[0] or question)


# --- LLM -----------------------------------------------------------------------------------

GRADER_PROMPT = """You check whether help-center excerpts can answer a customer's question.
Answer relevant=true only if at least one excerpt contains information that directly helps
answer the question. Topic overlap alone is not enough."""

REWRITER_PROMPT = """You turn a customer's question into a better search query for a
help center about a project-management SaaS product. Use the product's likely terms
(for example "refund policy", "yearly plan", "failed payment", "single sign-on").
The previous queries found nothing useful, so try different words.
Reply with the query only: a few words, no quotes, no explanation."""


class RelevanceGrade(BaseModel):
    """Whether the excerpts can answer the question."""

    relevant: bool = Field(description="True if an excerpt directly helps answer the question.")
    reason: str = Field(description="One short sentence explaining the decision.")


def _excerpts(sources: list[Source]) -> str:
    return "\n\n".join(f"[{s['number']}] {s['title']}: {s['content']}" for s in sources)


class LLMDocumentGrader:
    def __init__(self, model: BaseChatModel) -> None:
        # JSON-schema mode works on models that do not support forced tool calling.
        self.model = model.with_structured_output(RelevanceGrade, method="json_schema")
        self.fallback = LexicalDocumentGrader()

    async def grade(self, question: str, query: str, sources: list[Source]) -> bool:
        if not sources:
            return False
        try:
            result = await self.model.ainvoke([
                SystemMessage(GRADER_PROMPT),
                HumanMessage(f"Question: {question}\n\nExcerpts:\n{_excerpts(sources)}"),
            ])
            return bool(result.relevant)
        except Exception:
            logger.exception("LLM grading failed; using the lexical grader")
            return await self.fallback.grade(question, query, sources)


class LLMQueryRewriter:
    def __init__(self, model: BaseChatModel) -> None:
        self.model = model
        self.fallback = LexicalQueryRewriter()

    async def rewrite(self, question: str, previous_queries: list[str]) -> str:
        tried = "\n".join(f"- {q}" for q in previous_queries) or "- (none)"
        try:
            response = await self.model.ainvoke([
                SystemMessage(REWRITER_PROMPT),
                HumanMessage(f"Question: {question}\nPrevious queries:\n{tried}"),
            ])
            lines = str(response.text).strip().splitlines()
            query = lines[0].strip().strip("\"'").strip() if lines else ""
            if query:
                return query
        except Exception:
            logger.exception("LLM query rewrite failed; using the lexical rewriter")
        return await self.fallback.rewrite(question, previous_queries)


def default_grading(model: BaseChatModel) -> tuple[DocumentGrader, QueryRewriter]:
    if get_settings().rag_grading == "lexical":
        return LexicalDocumentGrader(), LexicalQueryRewriter()
    return LLMDocumentGrader(model), LLMQueryRewriter(model)
