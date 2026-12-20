"""Small text helpers shared by the local embeddings and keyword search."""

import re

_WORD = re.compile(r"[a-z0-9]+")

STOPWORDS = frozenset(
    """a about after all also am an and any are as at be been before being but by can could
    did do does doing for from had has have how i if in into is it its just me more my no not
    of on once only or other our out over own so some such than that the their them then there
    these they this those through to too under until up very was we were what when where which
    while who whom why will with would you your""".split()
)


def stem(word: str) -> str:
    """A light suffix stripper, good enough to match 'refunds' with 'refund'."""
    for suffix in ("ing", "ies", "es", "ed", "s"):
        if len(word) > len(suffix) + 2 and word.endswith(suffix):
            return word[: -len(suffix)] + ("y" if suffix == "ies" else "")
    return word


def tokenize(text: str) -> list[str]:
    """Lowercase, split into words, drop stopwords and stem."""
    return [stem(w) for w in _WORD.findall(text.lower()) if w not in STOPWORDS]


def keywords(text: str) -> list[str]:
    """Lowercase words without stopwords and without stemming (Postgres stems on its own)."""
    return [w for w in _WORD.findall(text.lower()) if w not in STOPWORDS]
