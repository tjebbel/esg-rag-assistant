"""Text embeddings.

* ``fastembed`` (default): intfloat/multilingual-e5-small through ONNX (int8), runs on a laptop CPU,
  downloads about 120 MB on first use. Chosen in eval/embedding_models.md: the best of four models on
  English and Dutch questions together, and the smallest of the three multilingual ones.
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

DEFAULT_MODEL = "intfloat/multilingual-e5-small"


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def _normalise(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    return matrix / np.where(norms == 0, 1, norms)


# Models outside fastembed's own list: (Hugging Face repository, ONNX file, dimensions, download in GB).
# "@int8" and "@fp16" are smaller files of the same model.
_CUSTOM = {
    "intfloat/multilingual-e5-small": ("Xenova/multilingual-e5-small", "onnx/model.onnx", 384, 0.47),
    "intfloat/multilingual-e5-small@fp16": ("Xenova/multilingual-e5-small", "onnx/model_fp16.onnx", 384, 0.24),
    "intfloat/multilingual-e5-small@int8": ("Xenova/multilingual-e5-small", "onnx/model_quantized.onnx", 384, 0.12),
}


def prefixes(model: str) -> tuple[str, str]:
    """(query prefix, passage prefix). The E5 family is trained with them and loses accuracy without."""
    return ("query: ", "passage: ") if "e5" in model.lower().split("/")[-1].split("@")[0].split("-") else ("", "")


class FastEmbedEmbedder:
    def __init__(self, model: str = DEFAULT_MODEL):
        from fastembed import TextEmbedding

        if model in _CUSTOM and model not in {m["model"] for m in TextEmbedding.list_supported_models()}:
            from fastembed.common.model_description import ModelSource, PoolingType

            repository, file, dim, size = _CUSTOM[model]
            TextEmbedding.add_custom_model(
                model=model, pooling=PoolingType.MEAN, normalization=True, sources=ModelSource(hf=repository), dim=dim, model_file=file, size_in_gb=size
            )
        self._model = TextEmbedding(model_name=model)
        self._query, self._passage = prefixes(model)
        self.name = f"fastembed:{model}"

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return _normalise(np.array(list(self._model.passage_embed([self._passage + t for t in texts])), dtype=np.float32))

    def embed_query(self, text: str) -> np.ndarray:
        return _normalise(np.array(list(self._model.query_embed(self._query + text)), dtype=np.float32))[0]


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
        return FastEmbedEmbedder(os.environ.get("EMBEDDING_MODEL") or DEFAULT_MODEL)
    except Exception as exc:  # no network on first run, or fastembed missing
        warnings.warn(f"fastembed unavailable ({exc}); falling back to the hashing embedder.", stacklevel=2)
        return HashingEmbedder()
