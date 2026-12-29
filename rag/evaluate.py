"""Evaluation in two layers, so a bad answer can be traced to retrieval or to generation.

Retrieval (no LLM needed): does the right passage come back in the top k? Each question in
eval/questions.jsonl lists acceptable (document, section) pairs; a hit is a returned chunk from
that document whose heading contains the section text. Reported per search mode, per language,
and as an ablation of what goes into the index (chunk text alone, plus "Title > Section" headers,
plus LLM-written chunk context), so each design choice has to earn its place.

Answers (needs an LLM): eval/answers.jsonl lists key facts each answer must contain, and questions
the sources cannot answer, where the right behaviour is to say so. See answer_eval.py.
"""
from __future__ import annotations

import json
import time
from collections.abc import Iterable
from pathlib import Path

from .documents import Chunk
from .embeddings import Embedder, HashingEmbedder
from .index import HybridIndex

QUESTIONS = Path(__file__).resolve().parents[1] / "eval" / "questions.jsonl"


def load_questions(path: Path = QUESTIONS) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _is_hit(chunk, expected: list[list[str]]) -> bool:
    return any(chunk.doc_id == doc and section.lower() in chunk.heading.lower() for doc, section in expected)


def semantic(embedder: Embedder) -> bool:
    """The hashing embedder is a lexical stand-in for offline tests: its 'dense' scores mean little."""
    return not isinstance(embedder, HashingEmbedder)


def evaluate(index: HybridIndex, questions: list[dict] | None = None, k: int = 5, modes: tuple[str, ...] | None = None) -> dict[str, dict[str, float]]:
    questions = questions or load_questions()
    modes = modes or (("keyword", "dense", "hybrid") if semantic(index.embedder) else ("keyword",))
    report = {}
    for mode in modes:
        hits = reciprocal = 0.0
        for item in questions:
            results = index.search(item["question"], k=k, mode=mode)
            rank = next((r.rank for r in results if _is_hit(r.chunk, item["expected"])), None)
            if rank:
                hits += 1
                reciprocal += 1 / rank
        report[mode] = {f"hit@{k}": hits / len(questions), "mrr": reciprocal / len(questions)}
    return report


VARIANTS = {
    "chunk text only": {"headers": False, "context": False},
    "+ Title > Section headers": {"headers": True, "context": False},
    "+ headers + LLM chunk context": {"headers": True, "context": True},
}


def ablation(chunks: list[Chunk], embedder: Embedder, questions: list[dict] | None = None, k: int = 5) -> list[dict]:
    """hit@k and MRR for every index variant x search mode x language."""
    questions = questions or load_questions()
    by_language: dict[str, list[dict]] = {}
    for item in questions:
        by_language.setdefault(item.get("lang", "en"), []).append(item)
    has_context = any(c.context for c in chunks)
    rows = []
    for variant, options in VARIANTS.items():
        if options["context"] and not has_context:
            continue
        index = HybridIndex.build(chunks, embedder, headers=options["headers"], context=options["context"])
        for language, items in sorted(by_language.items()):
            for mode, scores in evaluate(index, items, k).items():
                rows.append({"variant": variant, "language": language, "mode": mode, "questions": len(items), **scores})
    return rows


def format_report(report: dict[str, dict[str, float]], n: int) -> str:
    keys = list(next(iter(report.values())))
    lines = [f"{n} questions", f"{'mode':10s}" + "".join(f"{key:>10s}" for key in keys)]
    for mode, scores in report.items():
        lines.append(f"{mode:10s}" + "".join(f"{scores[key]:>10.2f}" for key in keys))
    return "\n".join(lines)


def compare_models(chunks: list[Chunk], embedders: Iterable[Embedder], questions: list[dict] | None = None, k: int = 5) -> list[dict]:
    """The same index and questions under different embedding models: which one, and dense or hybrid?"""
    questions = questions or load_questions()
    rows = []
    for embedder in embedders:
        started = time.perf_counter()
        index = HybridIndex.build(chunks, embedder)
        seconds = time.perf_counter() - started
        for language in sorted({q.get("lang", "en") for q in questions}):
            items = [q for q in questions if q.get("lang", "en") == language]
            for mode, scores in evaluate(index, items, k).items():
                rows.append({"model": embedder.name, "language": language, "mode": mode, "questions": len(items), "seconds": seconds, **scores})
    return rows


def comparison_markdown(rows: list[dict], k: int = 5) -> str:
    lines = [f"| Embedding model | Questions | Mode | hit@{k} | MRR | Indexing (s) |", "|---|---|---|---|---|---|"]
    seen = set()
    for row in rows:
        keyword = row["mode"] == "keyword"
        if keyword and ("keyword", row["language"]) in seen:
            continue  # keyword search does not use the model
        seen.add((row["mode"], row["language"]))
        model, seconds = ("none", "") if keyword else (row["model"].removeprefix("fastembed:"), f"{row['seconds']:.1f}")
        lines.append(f"| {model} | {row['questions']} {_language(row['language'])} | {row['mode']} | {row[f'hit@{k}']:.2f} | {row['mrr']:.2f} | {seconds} |")
    return "\n".join(lines)


def _language(code: str) -> str:
    return {"en": "English", "nl": "Dutch"}.get(code, code)


def ablation_markdown(rows: list[dict], embedder_name: str, k: int = 5) -> str:
    lines = [
        "| Index text | Questions | Mode | " + f"hit@{k} | MRR |",
        "|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(f"| {row['variant']} | {row['questions']} {_language(row['language'])} | {row['mode']} | {row[f'hit@{k}']:.2f} | {row['mrr']:.2f} |")
    lines.append("")
    lines.append(f"Embedder: `{embedder_name}`. Dense and hybrid rows appear only with a semantic embedding model.")
    return "\n".join(lines)
