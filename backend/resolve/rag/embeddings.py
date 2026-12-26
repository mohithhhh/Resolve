"""Embedding models.

Set `EMBEDDINGS_MODEL` (for example `openai:text-embedding-3-small`) to use a hosted model
through LangChain's `init_embeddings`. Without it, a local hashing model is used: it needs
no API key and captures word overlap, which keeps local development and tests self-contained.
"""

import hashlib
import math
from functools import lru_cache
from itertools import pairwise

from langchain_core.embeddings import Embeddings

from resolve.config import get_settings
from resolve.rag.text import tokenize


class HashingEmbeddings(Embeddings):
    """Feature-hashing embeddings over words and word pairs, L2-normalised."""

    def __init__(self, dimensions: int = 512) -> None:
        self.dimensions = dimensions

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        tokens = tokenize(text)
        features = tokens + [f"{a}_{b}" for a, b in pairwise(tokens)]
        for feature in features:
            digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimensions
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


@lru_cache
def get_embeddings() -> Embeddings:
    model = get_settings().embeddings_model
    if not model:
        return HashingEmbeddings()
    from langchain.embeddings import init_embeddings

    return init_embeddings(model)
