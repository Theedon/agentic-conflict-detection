"""Sentence embeddings shared by the context retriever and the hard-negative selection.

One local model is used everywhere, pinned to a single revision and run on the CPU so that
the same texts always give the same vectors.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np

MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
MODEL_REVISION = "e8c3b32edf5434bc2275fc9bab85f82640a19130"


class Embedder(Protocol):
    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Return one L2-normalised row per text, so a dot product is the cosine similarity."""
        ...


class SbertEmbedder:
    """`all-mpnet-base-v2` through sentence-transformers. The model loads on first use."""

    def __init__(self, model_name: str = MODEL_NAME, revision: str = MODEL_REVISION, device: str = "cpu"):
        self.model_name = model_name
        self.revision = revision
        self.device = device
        self._model = None

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, revision=self.revision, device=self.device)
        return self._model.encode(list(texts), normalize_embeddings=True, convert_to_numpy=True)
