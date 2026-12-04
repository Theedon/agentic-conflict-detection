import zlib

import numpy as np
import pytest


class BagOfWordsEmbedder:
    """A fast, deterministic stand-in for the sentence model: hashed word counts, L2-normalised."""

    def __init__(self, dims: int = 256):
        self.dims = dims
        self.calls = 0

    def encode(self, texts):
        self.calls += 1
        out = np.zeros((len(texts), self.dims))
        for row, text in enumerate(texts):
            for word in text.lower().split():
                out[row, zlib.crc32(word.encode()) % self.dims] += 1
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


@pytest.fixture
def embedder():
    return BagOfWordsEmbedder()
