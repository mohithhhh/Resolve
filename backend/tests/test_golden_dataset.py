"""Checks that the golden dataset is consistent with the help center and the demo data."""

import asyncio
from collections import Counter

import pytest

from resolve.accounts import service
from resolve.accounts.repository import InMemoryAccountRepository
from resolve.evals.dataset import load_cases
from resolve.graph.account_tools import make_account_tools
from resolve.graph.knowledge import SEARCH_TOOL_NAME
from resolve.rag.documents import HELP_DIR

CASES = load_cases()
TOOL_NAMES = {t.name for t in make_account_tools()} | {SEARCH_TOOL_NAME}


def article_text(source: str) -> str:
    return (HELP_DIR / f"{source}.md").read_text(encoding="utf-8")


def test_size_and_mix():
    assert len(CASES) >= 100
    counts = Counter(c.category for c in CASES)
    assert counts["knowledge"] >= 60
    assert min(counts[c] for c in ("account", "action", "escalation", "unanswerable")) >= 5


def test_ids_are_unique_and_fields_are_valid():
    assert len({c.id for c in CASES}) == len(CASES)
    for case in CASES:
        assert case.route in {"knowledge", "account", "action", "handoff"}, case.id
        assert case.question.strip() and case.reference.strip(), case.id
        assert {t["name"] for t in case.tools} <= TOOL_NAMES, case.id
        assert set(case.forbidden_tools) <= TOOL_NAMES, case.id
        assert not {t["name"] for t in case.tools} & set(case.forbidden_tools), case.id


@pytest.mark.parametrize("case", [c for c in CASES if c.category == "knowledge"], ids=lambda c: c.id)
def test_knowledge_facts_are_in_the_cited_article(case):
    assert case.sources, case.id
    text = " ".join(article_text(s) for s in case.sources).lower()
    for fact in case.must_include:
        assert fact.lower() in text, f"{case.id}: {fact!r} not in {case.sources}"


@pytest.mark.parametrize("case", [c for c in CASES if c.category == "action"], ids=lambda c: c.id)
def test_refund_cases_match_the_refund_policy(case):
    repo = InMemoryAccountRepository()
    args = case.tools[0]["args"]
    held = asyncio.run(service.refund_needing_approval(
        repo, args["email"], args["order_id"], "eval", None
    ))
    assert (held is not None) == case.expects_approval, case.id
