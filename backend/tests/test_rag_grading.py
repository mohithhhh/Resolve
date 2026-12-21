import asyncio

import pytest
from langchain_core.messages import AIMessage

from fakes import scripted
from resolve.rag.grading import (
    LexicalDocumentGrader,
    LexicalQueryRewriter,
    LLMDocumentGrader,
    LLMQueryRewriter,
    RelevanceGrade,
)

REFUND = {"number": 1, "title": "Refund policy", "section": "Yearly plans",
          "source": "billing/refund-policy",
          "content": "Yearly plans can get a full refund within 14 days of purchase."}


def run(coro):
    return asyncio.run(coro)


def test_lexical_grader_accepts_excerpts_that_cover_the_query():
    assert run(LexicalDocumentGrader().grade("q", "refund yearly plan", [REFUND]))


def test_lexical_grader_rejects_unrelated_or_empty_results():
    grader = LexicalDocumentGrader()
    assert not run(grader.grade("q", "cook pasta recipe", [REFUND]))
    assert not run(grader.grade("q", "refund", []))


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Can I get my money back on an annual plan?", "get refund yearly plan"),
        ("my card was declined", "card failed payment"),
    ],
)
def test_lexical_rewriter_uses_help_center_vocabulary(question, expected):
    assert run(LexicalQueryRewriter().rewrite(question, ["money back"])) == expected


def test_lexical_rewriter_never_repeats_a_tried_query():
    rewriter = LexicalQueryRewriter()
    first = run(rewriter.rewrite("cook pasta", []))
    second = run(rewriter.rewrite("cook pasta", [first, "something else"]))
    assert first == "cook pasta"
    assert second != first


class StructuredScripted:
    """Stands in for `model.with_structured_output(...)`."""

    def __init__(self, result):
        self.result = result

    async def ainvoke(self, messages):
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def llm_grader(result) -> LLMDocumentGrader:
    grader = LLMDocumentGrader.__new__(LLMDocumentGrader)
    grader.model = StructuredScripted(result)
    grader.fallback = LexicalDocumentGrader()
    return grader


def test_llm_grader_uses_the_structured_verdict():
    verdict = RelevanceGrade(relevant=False, reason="About refunds, not SSO.")
    assert run(llm_grader(verdict).grade("How do I set up SSO?", "sso", [REFUND])) is False


def test_llm_grader_falls_back_when_the_model_fails():
    assert run(llm_grader(RuntimeError("down")).grade("q", "refund yearly plan", [REFUND]))


def test_llm_rewriter_takes_the_first_line_without_quotes():
    model = scripted(AIMessage(content='"refund policy yearly plan"\nbecause...'))
    assert run(LLMQueryRewriter(model).rewrite("money back?", [])) == "refund policy yearly plan"


def test_llm_rewriter_falls_back_when_the_model_fails():
    model = scripted()  # raises: no replies left
    assert run(LLMQueryRewriter(model).rewrite("money back annual", [])) == "refund yearly"
