"""Text embeddings.

* ``fastembed`` (default): BAAI/bge-small-en-v1.5 through ONNX, runs on a laptop CPU,
  downloads about 70 MB on first use.
* ``hashing``: a dependency-free bag-of-words hash. Lexical, not semantic; used by the
  tests and as an offline fallback.
"""
from __future__ import annotations

import hashlib
import os
import re
import warnings
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def _normalise(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    return matrix / np.where(norms == 0, 1, norms)


class FastEmbedEmbedder:
    def __init__(self, model: str = "BAAI/bge-small-en-v1.5"):
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name=model)
        self.name = f"fastembed:{model}"

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return _normalise(np.array(list(self._model.passage_embed(texts)), dtype=np.float32))

    def embed_query(self, text: str) -> np.ndarray:
        return _normalise(np.array(list(self._model.query_embed(text)), dtype=np.float32))[0]


class HashingEmbedder:
    def __init__(self, dims: int = 1024):
        self.dims = dims
        self.name = f"hashing:{dims}"

    def _vector(self, text: str) -> np.ndarray:
        words = re.findall(r"[a-z0-9]+", text.lower())
        features = words + [f"{a}_{b}" for a, b in zip(words, words[1:], strict=False)]
        vector = np.zeros(self.dims, dtype=np.float32)
        for feature in features:
            h = int.from_bytes(hashlib.blake2b(feature.encode(), digest_size=8).digest(), "little")
            vector[h % self.dims] += 1.0 if (h >> 63) & 1 else -1.0
        return np.sign(vector) * np.log1p(np.abs(vector))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dims), dtype=np.float32)
        return _normalise(np.stack([self._vector(t) for t in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return _normalise(self._vector(text)[None, :])[0]


def get_embedder(kind: str | None = None) -> Embedder:
    kind = (kind or os.environ.get("EMBEDDER") or "fastembed").lower()
    if kind == "hashing":
        return HashingEmbedder()
    try:
        return FastEmbedEmbedder(os.environ.get("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"))
    except Exception as exc:  # no network on first run, or fastembed missing
        warnings.warn(f"fastembed unavailable ({exc}); falling back to the hashing embedder.", stacklevel=2)
        return HashingEmbedder()
