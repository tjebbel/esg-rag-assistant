"""Hybrid search: dense vectors for meaning, BM25 for exact terms (B3, Scope 2, NACE), fused with RRF.

Both halves are small and transparent: vectors are a normalised numpy matrix (cosine =
dot product) and BM25 is implemented here in a few lines. For millions of chunks you
would swap the dense half for pgvector, Qdrant or LanceDB behind the same `search` call.
"""
from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .documents import Chunk
from .embeddings import Embedder

_STOPWORDS = set(
    "a an and are as at be by for from has have how i in is it its of on or that the this to was what when "
    "which who will with does do can should my our we you your their they there than then them about into "
    "de het een en van op voor met zijn dat die er te als aan ook bij om door naar uit wat welke hoe waar wie wanneer "
    "mijn ons onze je jij u uw wij moet moeten kan kunnen heeft hebben wordt worden niet".split()
)


def tokenize(text: str) -> list[str]:
    """Lower-case words, codes and numbers. Accents are dropped, so "coëfficiënt" stays one word and CO₂ becomes co2."""
    plain = "".join(ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch))
    tokens = re.findall(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*", plain.lower())
    return [t for t in tokens if t not in _STOPWORDS and (len(t) > 1 or t.isdigit())]


class BM25:
    def __init__(self, corpus: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.freqs = [Counter(doc) for doc in corpus]
        self.lengths = np.array([len(doc) for doc in corpus], dtype=float)
        self.avg_length = float(self.lengths.mean()) if len(corpus) else 0.0
        document_frequency = Counter(term for doc in corpus for term in set(doc))
        n = len(corpus)
        self.idf = {t: math.log(1 + (n - df + 0.5) / (df + 0.5)) for t, df in document_frequency.items()}

    def scores(self, query: list[str]) -> np.ndarray:
        scores = np.zeros(len(self.freqs))
        norm = self.k1 * (1 - self.b + self.b * self.lengths / (self.avg_length or 1))
        for term in set(query):
            idf = self.idf.get(term)
            if idf is None:
                continue
            tf = np.array([f.get(term, 0) for f in self.freqs], dtype=float)
            scores += idf * tf * (self.k1 + 1) / (tf + norm)
        return scores


@dataclass
class Hit:
    chunk: Chunk
    score: float
    rank: int


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> dict[str, float]:
    """Score = sum over rankings of 1 / (k + rank). Robust to scores on different scales."""
    fused: dict[str, float] = {}
    for ranking in rankings:
        for rank, key in enumerate(ranking, start=1):
            fused[key] = fused.get(key, 0.0) + 1.0 / (k + rank)
    return fused


class IndexMismatch(RuntimeError):
    pass


class HybridIndex:
    def __init__(
        self,
        chunks: list[Chunk],
        vectors: np.ndarray,
        embedder: Embedder,
        fingerprint: str = "",
        headers: bool = True,
        context: bool = True,
    ):
        self.chunks = chunks
        self.vectors = vectors
        self.embedder = embedder
        self.fingerprint = fingerprint
        self.headers, self.context = headers, context
        self.problems: list[str] = []  # files that could not be read, for the app to show
        self.bm25 = BM25([tokenize(c.index_text(headers, context)) for c in chunks])
        self._by_id = {c.id: c for c in chunks}

    @classmethod
    def build(
        cls, chunks: list[Chunk], embedder: Embedder, fingerprint: str = "", headers: bool = True, context: bool = True
    ) -> HybridIndex:
        texts = [c.index_text(headers, context) for c in chunks]
        vectors = embedder.embed_documents(texts) if chunks else np.zeros((0, 1))
        return cls(chunks, vectors, embedder, fingerprint, headers, context)

    # ------------------------------------------------------------------ persistence

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "vectors.npy", self.vectors)
        with open(folder / "chunks.jsonl", "w") as fh:
            for chunk in self.chunks:
                fh.write(json.dumps(asdict(chunk)) + "\n")
        meta = {"embedder": self.embedder.name, "fingerprint": self.fingerprint, "headers": self.headers, "context": self.context, "problems": self.problems}
        (folder / "meta.json").write_text(json.dumps(meta))

    @classmethod
    def load(cls, folder: Path, embedder: Embedder) -> HybridIndex:
        meta = json.loads((folder / "meta.json").read_text())
        if meta["embedder"] != embedder.name:
            raise IndexMismatch(f"Index was built with {meta['embedder']}, not {embedder.name}.")
        with open(folder / "chunks.jsonl") as fh:
            chunks = [Chunk(**json.loads(line)) for line in fh]
        index = cls(chunks, np.load(folder / "vectors.npy"), embedder, meta.get("fingerprint", ""), meta.get("headers", True), meta.get("context", True))
        index.problems = meta.get("problems", [])
        return index

    # ------------------------------------------------------------------ search

    def get(self, chunk_id: str) -> Chunk:
        return self._by_id[chunk_id]

    def dense_ranking(self, query: str, k: int) -> list[tuple[int, float]]:
        if not self.chunks:
            return []
        scores = self.vectors @ self.embedder.embed_query(query)
        order = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in order]

    def keyword_ranking(self, query: str, k: int) -> list[tuple[int, float]]:
        scores = self.bm25.scores(tokenize(query))
        order = [i for i in np.argsort(-scores)[:k] if scores[i] > 0]
        return [(int(i), float(scores[i])) for i in order]

    def search(self, query: str, k: int = 6, mode: str = "hybrid", depth: int = 30) -> list[Hit]:
        if mode == "dense":
            ranked = self.dense_ranking(query, k)
        elif mode == "keyword":
            ranked = self.keyword_ranking(query, k)
        elif mode == "hybrid":
            dense = [self.chunks[i].id for i, _ in self.dense_ranking(query, depth)]
            keyword = [self.chunks[i].id for i, _ in self.keyword_ranking(query, depth)]
            fused = reciprocal_rank_fusion([dense, keyword])
            best = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:k]
            return [Hit(self._by_id[cid], score, rank) for rank, (cid, score) in enumerate(best, 1)]
        else:
            raise ValueError(f"Unknown mode {mode!r}")
        return [Hit(self.chunks[i], score, rank) for rank, (i, score) in enumerate(ranked, 1)]
