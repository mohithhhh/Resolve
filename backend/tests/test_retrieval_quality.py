"""Retrieval quality on labelled questions, using the keyless local pipeline.

Each question names the article that answers it. The pipeline must rank that article in
its top 4 results (hit@4) for at least 90% of questions. If a change to chunking,
embeddings or ranking drops below this, the test fails.
"""

import asyncio

import pytest

from resolve.rag.text import keywords

LABELLED_QUESTIONS = [
    ("Can I get a refund on my yearly plan?", "billing/refund-policy"),
    ("How do I reset my password?", "account/reset-your-password"),
    ("My card was declined when renewing", "billing/failed-payments"),
    ("How much does the Team plan cost?", "billing/plans-and-pricing"),
    ("How do I cancel my subscription?", "billing/cancel-your-subscription"),
    ("Where can I download invoices?", "billing/invoices-and-receipts"),
    ("How do I turn on two-factor authentication?", "account/two-factor-authentication"),
    ("Set up SAML single sign-on with Okta", "security/single-sign-on"),
    ("How do I export all my workspace data?", "security/export-your-data"),
    ("Connect Slack to get notifications in a channel", "integrations/slack"),
    ("Link GitHub pull requests to tasks", "integrations/github"),
    ("How many requests per minute does the API allow?", "integrations/api-and-api-keys"),
    ("Can clients see our projects as guests?", "team/guest-access"),
    ("How do I make someone else the workspace owner?", "team/transfer-ownership"),
    ("Can I restore a deleted project?", "projects/delete-a-project"),
    ("How do I import from Trello?", "projects/import-from-other-tools"),
    ("Is there a discount for nonprofits?", "billing/nonprofit-and-education-discounts"),
    ("What is the maximum file size for attachments?", "projects/file-attachments"),
    ("Do you use our data to train AI?", "security/gdpr-and-privacy"),
    ("How do I make a task repeat every week?", "projects/recurring-tasks"),
]

MIN_HIT_RATE = 0.9


def ranks(retriever) -> list[int | None]:
    """1-based rank of the expected article for each question (None if not in the top 4)."""

    async def rank(question: str, expected: str) -> int | None:
        # The agent searches with short keyword queries, so the test does too.
        documents = await retriever.ainvoke(" ".join(keywords(question)))
        sources = [d.metadata["source"] for d in documents]
        return sources.index(expected) + 1 if expected in sources else None

    async def all_ranks():
        return [await rank(q, expected) for q, expected in LABELLED_QUESTIONS]

    return asyncio.run(all_ranks())


def test_expected_article_is_in_the_top_results(retriever):
    results = ranks(retriever)
    misses = [q for (q, _), r in zip(LABELLED_QUESTIONS, results, strict=True) if r is None]
    hit_rate = 1 - len(misses) / len(LABELLED_QUESTIONS)
    assert hit_rate >= MIN_HIT_RATE, f"hit@4 {hit_rate:.0%}; missed: {misses}"


def test_mean_reciprocal_rank(retriever):
    results = ranks(retriever)
    mrr = sum(1 / r for r in results if r) / len(results)
    assert mrr >= 0.75, f"MRR {mrr:.2f}"


@pytest.mark.parametrize("question", ["What is a good pasta recipe?", "Who won the World Cup?"])
def test_off_topic_questions_find_nothing_relevant(retriever, question):
    from resolve.rag.grading import LexicalDocumentGrader

    async def graded():
        query = " ".join(keywords(question))
        documents = await retriever.ainvoke(query)
        sources = [
            {"number": i, "title": d.metadata["title"], "section": d.metadata["section"],
             "source": d.metadata["source"], "content": d.page_content}
            for i, d in enumerate(documents, start=1)
        ]
        return await LexicalDocumentGrader().grade(question, query, sources)

    assert asyncio.run(graded()) is False
