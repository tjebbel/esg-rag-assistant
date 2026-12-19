"""Retrieval evaluation: does the right passage come back in the top k?

Each question in eval/questions.jsonl lists acceptable (document, section) pairs; a hit
is a returned chunk from that document whose heading contains the section text.
Reported per search mode, so the gain of hybrid search over either half is visible.
"""
from __future__ import annotations

import json
from pathlib import Path

from .index import HybridIndex

QUESTIONS = Path(__file__).resolve().parents[1] / "eval" / "questions.jsonl"


def load_questions(path: Path = QUESTIONS) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _is_hit(chunk, expected: list[list[str]]) -> bool:
    return any(chunk.doc_id == doc and section.lower() in chunk.heading.lower() for doc, section in expected)


def evaluate(index: HybridIndex, questions: list[dict] | None = None, k: int = 5) -> dict[str, dict[str, float]]:
    questions = questions or load_questions()
    report = {}
    for mode in ("keyword", "dense", "hybrid"):
        hits = reciprocal = 0.0
        for item in questions:
            results = index.search(item["question"], k=k, mode=mode)
            rank = next((r.rank for r in results if _is_hit(r.chunk, item["expected"])), None)
            if rank:
                hits += 1
                reciprocal += 1 / rank
        report[mode] = {f"hit@{k}": hits / len(questions), "mrr": reciprocal / len(questions)}
    return report


def format_report(report: dict[str, dict[str, float]], n: int) -> str:
    keys = list(next(iter(report.values())))
    lines = [f"{n} questions", f"{'mode':10s}" + "".join(f"{key:>10s}" for key in keys)]
    for mode, scores in report.items():
        lines.append(f"{mode:10s}" + "".join(f"{scores[key]:>10.2f}" for key in keys))
    return "\n".join(lines)
