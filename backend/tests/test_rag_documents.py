from resolve.rag.documents import CHUNK_SIZE, load_articles, load_chunks
from resolve.rag.embeddings import HashingEmbeddings
from resolve.rag.text import tokenize


def test_all_help_articles_load_with_metadata():
    articles = load_articles()
    assert len(articles) == 50
    refund = next(a for a in articles if a.source == "billing/refund-policy")
    assert refund.title == "Refund policy"
    assert refund.category == "billing"
    assert not refund.body.startswith("---")


def test_chunks_keep_sections_and_fit_the_size_limit():
    chunks = load_chunks()
    assert len({c.id for c in chunks}) == len(chunks)
    assert all(len(c.content) <= 900 for c in chunks) and CHUNK_SIZE == 900
    sections = {c.section for c in chunks if c.source == "billing/refund-policy"}
    assert {"Yearly plans", "Monthly plans"} <= sections
    yearly = next(c for c in chunks if c.section == "Yearly plans")
    assert yearly.text_for_embedding.startswith("Refund policy > Yearly plans")
    assert "14 days" in yearly.content


def test_tokenize_drops_stopwords_and_stems():
    assert tokenize("Can I get refunds for my plans?") == ["get", "refund", "plan"]


def cosine(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def test_hashing_embeddings_are_normalised_and_deterministic():
    model = HashingEmbeddings()
    first, second = model.embed_query("reset password"), model.embed_query("reset password")
    assert first == second
    assert abs(cosine(first, first) - 1.0) < 1e-9


def test_hashing_embeddings_rank_related_text_higher():
    model = HashingEmbeddings()
    query = model.embed_query("how do I reset my password")
    related = model.embed_documents(["Reset your password with the forgot password link"])[0]
    unrelated = model.embed_documents(["Connect Slack to get project notifications"])[0]
    assert cosine(query, related) > cosine(query, unrelated)
