"""Context retriever: a document's requirements most similar to a piece of text.

Configurations B and C use it for their context requirements, and C's analyzer can call it
again with any text (a requirement, a pair, a phrase). The document may be a modified copy,
such as one with a bridge requirement deleted.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from conflict_detection.data import Document
from conflict_detection.embeddings import Embedder, SbertEmbedder


@dataclass(frozen=True)
class Hit:
    id: str
    text: str
    score: float  # cosine similarity to the query


class Retriever:
    def __init__(self, embedder: Embedder | None = None):
        self._embedder = embedder or SbertEmbedder()
        # Keyed on the requirements themselves, so a modified copy of a document gets its own entry.
        self._cache: dict[tuple[tuple[str, str], ...], np.ndarray] = {}

    def document_embeddings(self, document: Document) -> np.ndarray:
        key = tuple((r.id, r.text) for r in document.requirements)
        if key not in self._cache:
            self._cache[key] = self._embedder.encode([r.text for r in document.requirements])
        return self._cache[key]

    def retrieve(self, query: str, document: Document, k: int = 5, exclude_ids: Iterable[str] = ()) -> list[Hit]:
        """Return up to k requirements of `document` most similar to `query`, best first.

        Requirements in `exclude_ids` are never returned (pass the pair's own two IDs).
        Ties are broken by document order, so the result is deterministic.
        """
        excluded = set(exclude_ids)
        doc_vecs = self.document_embeddings(document)
        scores = doc_vecs @ self._embedder.encode([query])[0]
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
        hits = [
            Hit(id=r.id, text=r.text, score=float(scores[i]))
            for i in order
            if (r := document.requirements[i]).id not in excluded
        ]
        return hits[:k]


_default: Retriever | None = None


def retrieve(query: str, document: Document, k: int = 5, exclude_ids: Iterable[str] = ()) -> list[Hit]:
    """`Retriever.retrieve` on a shared retriever using the pinned embedding model."""
    global _default
    if _default is None:
        _default = Retriever()
    return _default.retrieve(query, document, k=k, exclude_ids=exclude_ids)
