"""Deterministic bag-of-hashed-words embedder with a fake tokenizer, so the full
pipeline runs without sentence-transformers or any download."""
import zlib

import numpy as np


class FakeEmbedder:
    """Deterministic bag-of-hashed-words embedder with a fake tokenizer, so
    the full pipeline runs without sentence-transformers."""

    class _Tok:
        def encode(self, text, add_special_tokens=True, truncation=False):
            return list(range(len(text.split()) + (2 if add_special_tokens else 0)))

        def decode(self, ids):
            return " ".join("x" for _ in ids)

    class _Model:
        max_seq_length = 64

    def __init__(self, dim=64):
        self.dim = dim
        self._model = self._Model()
        self._model.tokenizer = self._Tok()

    def encode(self, texts, batch_size=32):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in t.lower().split():
                rng = np.random.RandomState(zlib.crc32(w.strip(".,").encode()))
                out[i] += rng.randn(self.dim)
        n = np.linalg.norm(out, axis=1, keepdims=True)
        n[n == 0] = 1
        return out / n
