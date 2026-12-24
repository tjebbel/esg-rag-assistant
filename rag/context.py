"""Context assembly: pool every hit from every tool call, merge duplicates, rank, number.

Each search is one ranking. Reciprocal rank fusion across all rankings rewards evidence
that several searches agree on. An optional cross-encoder then re-scores the best
candidates against the original question. The survivors become sources S1, S2, ...
within a character budget.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from .index import reciprocal_rank_fusion


@dataclass
class Candidate:
    key: str  # chunk id, URL, or catalog code
    title: str
    section: str
    text: str
    url: str
    origin: str  # "knowledge base" | "catalog" | "web"


@dataclass
class Source:
    label: str  # S1, S2, ...
    title: str
    section: str
    text: str
    url: str
    origin: str
    key: str

    @property
    def heading(self) -> str:
        return f"{self.title} > {self.section}" if self.section else self.title


class Reranker(Protocol):
    def rerank(self, query: str, texts: list[str]) -> list[float]: ...


class CrossEncoderReranker:
    """fastembed cross-encoder (about 80 MB, downloaded on first use)."""

    def __init__(self, model: str = "Xenova/ms-marco-MiniLM-L-6-v2"):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self._model = TextCrossEncoder(model_name=model)

    def rerank(self, query: str, texts: list[str]) -> list[float]:
        return list(self._model.rerank(query, texts))


class ContextBuilder:
    def __init__(self) -> None:
        self.candidates: dict[str, Candidate] = {}
        self.rankings: list[list[str]] = []

    def add_ranking(self, candidates: list[Candidate]) -> None:
        for candidate in candidates:
            self.candidates.setdefault(candidate.key, candidate)
        if candidates:
            self.rankings.append([c.key for c in candidates])

    def __len__(self) -> int:
        return len(self.candidates)

    def assemble(
        self,
        question: str,
        max_sources: int = 8,
        max_chars: int = 12_000,
        reranker: Reranker | None = None,
    ) -> list[Source]:
        fused = reciprocal_rank_fusion(self.rankings)
        ordered = sorted(fused, key=fused.get, reverse=True)
        if reranker and len(ordered) > 1:
            pool = ordered[: max_sources * 3]
            scores = reranker.rerank(question, [self.candidates[k].text for k in pool])
            ordered = [k for _, k in sorted(zip(scores, pool, strict=True), key=lambda pair: pair[0], reverse=True)]
        sources: list[Source] = []
        used = 0
        for key in ordered:
            c = self.candidates[key]
            if len(sources) >= max_sources or (sources and used + len(c.text) > max_chars):
                break
            used += len(c.text)
            sources.append(Source(f"S{len(sources) + 1}", c.title, c.section, c.text, c.url, c.origin, c.key))
        return sources


def format_sources(sources: list[Source]) -> str:
    blocks = []
    for s in sources:
        where = f" ({s.url})" if s.url.startswith("http") else ""
        blocks.append(f"[{s.label}] {s.heading}{where}\n{s.text}")
    return "\n\n".join(blocks)
