"""Answer-level evaluation: right facts, supported citations, and honest refusals.

eval/answers.jsonl holds two kinds of questions:
  - answerable ones, with key facts the answer must state ("facts": a list of alternatives lists,
    e.g. [["1,000", "1000"], ["450"]] means: mention 1,000 (in either form) and 450);
  - questions the knowledge base cannot answer ("out_of_scope": true), where the assistant should
    say the sources do not cover it instead of producing a plausible answer.

Metrics: fact recall and the share of fully correct answers; the citation check's support rate
(share of factual sentences the cited sources support, as judged by the verifier); abstention on
out-of-scope questions and false refusals on answerable ones; latency, tokens and cost.

With grounding=True every fully correct answer gets a second question: the sources that contain the key
facts are taken away and the model answers again. If it still states all key facts, it knew them
without the sources, so its citations did not have to be where the answer came from.
"""
from __future__ import annotations

import json
import os
import re
import statistics
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

ANSWERS = Path(__file__).resolve().parents[1] / "eval" / "answers.jsonl"
HELD_OUT = ANSWERS.with_name("answers_held_out.jsonl")

REFUSAL = re.compile(
    r"(sources?( \w+)? (do|does)(n't| not)( \w+)? (cover|contain|say|mention|answer|name|give|include|state)|not (covered|mentioned|addressed) (in|by) the sources"
    r"|no (information|source)s? (on|about|for)|(cannot|can't|could not|couldn't) (find|answer)"
    r"|outside (the )?(scope|knowledge base)|bronnen (behandelen|bevatten|noemen|geven|vermelden|dekken|beantwoorden)\b[^.]{0,80}\b(niet|geen)\b"
    r"|staat niet in de bronnen|kan (dit|dat) niet (beantwoorden|vinden))",
    re.IGNORECASE,
)


def load(path: Path = ANSWERS) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _normal(text: str) -> str:
    text = text.lower().replace("\u00a0", " ")
    return re.sub(r"(?<=\d)[.,](?=\d{3}\b)", "", text)  # 1,000 / 1.000 -> 1000


def fact_present(answer: str, alternatives: list[str]) -> bool:
    body = _normal(answer)
    return any(_normal(alt) in body for alt in alternatives)


def refused(answer: str) -> bool:
    """True if the answer opens by saying the sources do not cover the question.

    Only the first paragraph counts: a full answer that ends with "the sources do not say whether ..."
    about one detail is an answer, and a refusal followed by related context is still a refusal."""
    opening = answer.strip().split("\n\n", 1)[0][:400]
    return bool(REFUSAL.search(opening))


@dataclass
class AnswerResult:
    question: str
    out_of_scope: bool
    answer: str
    facts_found: int
    facts_total: int
    refused: bool
    supported: int
    checked: int
    revised: bool
    input_tokens: int
    output_tokens: int
    seconds: float
    missing: list[str] = field(default_factory=list)
    error: str = ""
    grounded: bool | None = None  # None: not tested

    @property
    def correct(self) -> bool:
        if self.out_of_scope:
            return self.refused
        return not self.refused and self.facts_found == self.facts_total


def is_grounded(assistant, question: str, sources: list, facts: list[list[str]]) -> tuple[bool | None, int, int]:
    """Take away the sources that hold the key facts and ask again. False: the facts came back anyway.

    A fact that the question itself contains proves nothing, so it is not used."""
    telling = [alts for alts in facts if not fact_present(question, alts)]
    if not telling:
        return None, 0, 0
    kept = [s for s in sources if not any(fact_present(s.text, alts) for alts in telling)]
    if len(kept) == len(sources):
        return None, 0, 0  # the facts are in no source as written, so nothing can be taken away
    text, tokens_in, tokens_out = assistant.answer_from(question, kept)
    return not all(fact_present(text, alts) for alts in telling), tokens_in, tokens_out


def run(assistant_factory, items: list[dict] | None = None, limit: int | None = None, progress=lambda line: None,
        grounding: bool = False) -> list[AnswerResult]:
    items = items or load()
    items = items[:limit] if limit else items
    results = []
    for item in items:
        assistant = assistant_factory()  # fresh conversation per question
        started = time.perf_counter()
        try:
            answer = assistant.ask(item["question"])
        except Exception as exc:
            results.append(AnswerResult(item["question"], bool(item.get("out_of_scope")), "", 0, len(item.get("facts", [])),
                                        False, 0, 0, False, 0, 0, round(time.perf_counter() - started, 1), error=f"{type(exc).__name__}: {exc}"))
            continue
        facts = item.get("facts", [])
        missing = [alts[0] for alts in facts if not fact_present(answer.text, alts)]
        checked = answer.checked
        result = AnswerResult(
            question=item["question"],
            out_of_scope=bool(item.get("out_of_scope")),
            answer=answer.text,
            facts_found=len(facts) - len(missing),
            facts_total=len(facts),
            refused=refused(answer.text),
            supported=len(checked) - len(answer.unsupported),
            checked=len(checked),
            revised=answer.revised,
            input_tokens=answer.input_tokens,
            output_tokens=answer.output_tokens,
            seconds=round(time.perf_counter() - started, 1),
            missing=missing,
        )
        if grounding and result.correct and facts:
            try:
                result.grounded, extra_in, extra_out = is_grounded(assistant, item["question"], answer.sources, facts)
                result.input_tokens += extra_in
                result.output_tokens += extra_out
            except Exception as exc:
                result.error = f"grounding test: {type(exc).__name__}: {exc}"
        progress(f"{'PASS' if result.correct else 'FAIL'}  {item['question'][:70]}" + (f"  missing {missing}" if missing else ""))
        results.append(result)
    return results


def summarise(results: list[AnswerResult]) -> dict:
    answerable = [r for r in results if not r.out_of_scope]
    unanswerable = [r for r in results if r.out_of_scope]
    tokens_in, tokens_out = sum(r.input_tokens for r in results), sum(r.output_tokens for r in results)
    price_in, price_out = os.environ.get("LLM_PRICE_INPUT_EUR_PER_MTOK"), os.environ.get("LLM_PRICE_OUTPUT_EUR_PER_MTOK")
    cost = (tokens_in * float(price_in) + tokens_out * float(price_out)) / 1e6 / len(results) if price_in and price_out else None
    checked = sum(r.checked for r in answerable)
    tested = [r for r in results if r.grounded is not None]
    return {
        "questions": len(results),
        "answer_accuracy": sum(r.correct for r in answerable) / max(1, len(answerable)),
        "fact_recall": sum(r.facts_found for r in answerable) / max(1, sum(r.facts_total for r in answerable)),
        "citation_support": sum(r.supported for r in answerable) / checked if checked else None,
        "grounded": sum(r.grounded for r in tested) / len(tested) if tested else None,
        "grounding_tested": len(tested),
        "abstention": sum(r.refused for r in unanswerable) / max(1, len(unanswerable)),
        "false_refusals": sum(r.refused for r in answerable) / max(1, len(answerable)),
        "revised": sum(r.revised for r in results) / len(results),
        "median_seconds": statistics.median(r.seconds for r in results),
        "tokens_per_question": round((tokens_in + tokens_out) / len(results)),
        "cost_eur_per_question": cost,
    }


def to_markdown(results: list[AnswerResult], model: str) -> str:
    s = summarise(results)
    pct = lambda v: "n/a" if v is None else f"{v:.0%}"  # noqa: E731
    answerable = sum(not r.out_of_scope for r in results)
    cost = "n/a" if s["cost_eur_per_question"] is None else f"€{s['cost_eur_per_question']:.4f}"
    lines = [
        f"# Answer evaluation: {model}",
        "",
        f"{answerable} answerable and {len(results) - answerable} unanswerable questions, run {time.strftime('%Y-%m-%d')}.",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Fully correct answers (all key facts, no refusal) | {pct(s['answer_accuracy'])} |",
        f"| Key-fact recall | {pct(s['fact_recall'])} |",
        f"| Sentences supported by their citations | {pct(s['citation_support'])} |",
        *([f"| Key facts disappear when their source is taken away ({s['grounding_tested']} tested) | {pct(s['grounded'])} |"] if s["grounding_tested"] else []),
        f"| Says 'not in the sources' when it is not | {pct(s['abstention'])} |",
        f"| Refuses answerable questions | {pct(s['false_refusals'])} |",
        f"| Answers revised after the citation check | {pct(s['revised'])} |",
        f"| Median seconds per question | {s['median_seconds']:g} |",
        f"| Tokens per question | {s['tokens_per_question']:,} |",
        f"| Cost per question | {cost} |",
    ]
    failures = [r for r in results if not r.correct]
    if failures:
        lines += ["", "## Misses", ""]
        for r in failures:
            why = "answered instead of saying the sources do not cover it" if r.out_of_scope else (
                "refused" if r.refused else f"missing {', '.join(r.missing)}")
            lines.append(f"- {r.question} — {why}" + (f" ({r.error})" if r.error else ""))
    return "\n".join(lines) + "\n"


def write(results: list[AnswerResult], model: str, out: Path, name: str = "answer_results") -> str:
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps([asdict(r) for r in results], indent=2, ensure_ascii=False))
    report = to_markdown(results, model)
    (out / f"{name}.md").write_text(report)
    return report
