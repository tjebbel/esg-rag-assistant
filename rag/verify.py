"""Citation check: is every factual sentence backed by the sources it cites?

With an LLM the check is a second, strict reading ("LLM as judge") of each sentence
against only its cited sources. Without one, a lexical check is used: most content
words, and every number, of the sentence must appear in the cited sources.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from .context import Source
from .index import tokenize
from .llm import LLM, Message

CITATION = re.compile(r"\[(S\d+)\]")
_NO_CLAIM = re.compile(
    r"\b(do(es)? not (cover|say|mention|state|specify|give|name|contain|include|list|provide|answer)|"
    r"don't (cover|say|mention|state|give|name)|doesn't (cover|say|mention|state|give|name)|"
    r"(sources?|notes?|passages?) (give|name|contain|mention)s? no|not covered|no information|could not find|"
    r"cannot find|isn't covered|aren't covered|not in the sources|"
    r"bronnen (noemen|geven|bevatten|vermelden)\b[^.]*\b(geen|niet)|niet in de bronnen)\b",
    re.IGNORECASE,
)


def _is_lead_in(text: str) -> bool:
    """A line that only announces what follows ("The datapoints are:"). With a number in it, it states a fact."""
    return text.rstrip("* ").endswith(":") and not re.search(r"\d{2,}", text)
_NUMBER = re.compile(r"(?<![A-Za-z\d])\d+(?:[.,]\d+)*")  # not the digit in a code: B3, S1, CO2


def _numbers(text: str) -> set[float | str]:
    """The numbers in a text as values, so 250 equals 250.0 and is not found inside 1250. Commas group thousands."""
    found: set[float | str] = set()
    for raw in _NUMBER.findall(text):
        plain = raw.replace(",", "").rstrip(".")
        try:
            found.add(float(plain))
        except ValueError:  # 1.2.3 is a section or version number
            found.add(plain)
    return found

JUDGE_PROMPT = """You check whether each sentence of an answer is supported by the sources it cites.

For every numbered sentence, set "supported" to true only if its cited sources state it; paraphrase is fine, numbers must match. A sentence without citations that states a fact is not supported. A sentence that only says the sources do not cover something counts as supported.

Reply with JSON only, a list like [{{"n": 1, "supported": true, "note": ""}}], with a short note for every unsupported sentence.

Sources:
{sources}

Sentences:
{sentences}"""


@dataclass
class Claim:
    n: int
    text: str
    citations: list[str]
    supported: bool | None = None  # None: states nothing that needs a source
    note: str = ""


def _sentences(line: str) -> list[str]:
    pieces: list[str] = []
    for piece in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"'*])", line):
        lead = re.match(r"^((?:\[S\d+\]\s*)+)(.*)$", piece)
        if lead and pieces:  # "fact. [S1] Next" -> the citation belongs to "fact."
            pieces[-1] = f"{pieces[-1]} {lead.group(1).strip()}"
            piece = lead.group(2)
        if piece.strip():
            pieces.append(piece.strip())
    return pieces


def split_claims(answer: str) -> list[Claim]:
    claims = []
    for line in answer.splitlines():
        line = re.sub(r"^\s*([-*•]|\d+[.)])\s+", "", line).strip()
        if not line or line.startswith("#"):
            continue
        for sentence in _sentences(line):
            if len(re.sub(r"\[S\d+\]|\W", "", sentence)) < 3:
                continue
            claims.append(Claim(len(claims) + 1, sentence, CITATION.findall(sentence)))
    return claims


def _lexical(claim: Claim, cited: list[Source]) -> tuple[bool, str]:
    text = " ".join(s.text + " " + s.heading for s in cited)
    in_sources = _numbers(text)
    stated = [n.rstrip(".") for n in _NUMBER.findall(CITATION.sub("", claim.text))]
    missing_numbers = [n for n in stated if not _numbers(n) <= in_sources]
    if missing_numbers:
        return False, f"numbers not in the cited sources: {', '.join(missing_numbers)}"
    words = set(tokenize(CITATION.sub("", claim.text)))
    if not words:
        return True, ""
    coverage = len(words & set(tokenize(text))) / len(words)
    return coverage >= 0.6, "" if coverage >= 0.6 else f"only {coverage:.0%} of its words are in the cited sources"


def verify(answer: str, sources: list[Source], llm: LLM | None = None) -> tuple[list[Claim], int]:
    """Return the claims with their verdicts, and the tokens the judge used."""
    claims = split_claims(answer)
    by_label = {s.label: s for s in sources}
    to_check: list[Claim] = []
    for claim in claims:
        unknown = [c for c in claim.citations if c not in by_label]
        if unknown:
            claim.supported, claim.note = False, f"cites {', '.join(unknown)}, which does not exist"
        elif not claim.citations and (_NO_CLAIM.search(claim.text) or _is_lead_in(claim.text)):
            claim.supported = None
        elif not claim.citations:
            claim.supported, claim.note = False, "no citation"
        else:
            to_check.append(claim)

    tokens = 0
    verdicts: dict[int, tuple[bool, str]] = {}
    if llm and to_check:
        cited_labels = sorted({c for claim in to_check for c in claim.citations}, key=lambda s: int(s[1:]))
        prompt = JUDGE_PROMPT.format(
            sources="\n\n".join(f"[{label}] {by_label[label].text}" for label in cited_labels),
            sentences="\n".join(f"{c.n}. {c.text}" for c in to_check),
        )
        try:
            response = llm.chat("You are a strict fact checker. Reply with JSON only.", [Message("user", prompt)], max_tokens=1500)
            tokens = response.input_tokens + response.output_tokens
            verdicts = _parse_verdicts(response.text)
        except Exception:
            verdicts = {}

    for claim in to_check:
        if claim.n in verdicts:
            claim.supported, claim.note = verdicts[claim.n]
        else:
            claim.supported, claim.note = _lexical(claim, [by_label[c] for c in claim.citations])
    return claims, tokens


def _parse_verdicts(text: str) -> dict[int, tuple[bool, str]]:
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end == -1:
        return {}
    try:
        items = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return {}
    return {
        int(item["n"]): (bool(item.get("supported")), str(item.get("note") or ""))
        for item in items
        if isinstance(item, dict) and "n" in item
    }
