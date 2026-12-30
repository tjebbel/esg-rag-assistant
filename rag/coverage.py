"""Do the sources answer the question at all? Asked before the answer is written, and checked in code.

A small model that has passages about the topic in front of it tends to answer, also when they only touch on the
question. So it first has to copy the passage that holds the answer. Code looks that passage up in the sources: a
passage that is not there does not count, whatever the model says about it.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from difflib import SequenceMatcher

from .context import Source, format_sources
from .llm import LLM, Message

PROMPT = """Below are numbered sources and a question. Do not answer the question. Decide whether the sources state the answer to it.

- If they do, copy the sentence or table row that states it, word for word, in the language of the source.
- If they only discuss the same topic, or name where the answer could be found, they do not state it.
- For a yes/no question or a question with several parts, one sentence that settles the main point is enough.

Reply with JSON only: {{"stated": true, "source": "S2", "quote": "..."}} or {{"stated": false}}.

Sources:
{sources}"""

HINT = """

A check found no passage in the sources that states the answer to this question. If you agree, your first sentence says that the sources do not cover it, and you do not fill the gap from general knowledge or work out a figure of your own. You may then add in one or two sentences what the sources do say about the topic. If a source does state the answer after all, give it with its citation."""

MIN_WORDS = 3
MIN_OVERLAP = 0.8


@dataclass(frozen=True)
class Coverage:
    stated: bool
    source: str = ""
    quote: str = ""
    tokens: int = 0


def _words(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", text.lower())


def find_quote(quote: str, sources: list[Source]) -> str:
    """The label of the source that holds the quote, or "". Punctuation and a few changed words are forgiven."""
    wanted = _words(quote)
    if len(wanted) < MIN_WORDS:
        return ""
    best = ("", 0.0)
    for source in sources:
        words = _words(f"{source.heading} {source.text}")
        blocks = SequenceMatcher(None, wanted, words, autojunk=False).get_matching_blocks()
        found = sum(b.size for b in blocks if b.size >= min(3, len(wanted)))  # loose words that occur anywhere do not count
        if (share := found / len(wanted)) > best[1]:
            best = (source.label, share)
    return best[0] if best[1] >= MIN_OVERLAP else ""


def check(question: str, sources: list[Source], llm: LLM, history: list[Message] = ()) -> Coverage | None:
    """None when there is nothing to say: a calculation made for this question, or no usable reply."""
    if any(s.origin == "calculator" for s in sources):
        return None
    try:
        response = llm.chat(PROMPT.format(sources=format_sources(sources)), [*history, Message("user", question)], None, max_tokens=300)
    except Exception:
        return None  # an extra check never stands in the way of an answer
    tokens = response.input_tokens + response.output_tokens
    match = re.search(r"\{.*\}", response.text, re.DOTALL)
    try:
        reply = json.loads(match.group(0)) if match else None
    except ValueError:
        reply = None
    if not isinstance(reply, dict) or not isinstance(reply.get("stated"), bool):
        return None
    quote = str(reply.get("quote") or "")
    label = find_quote(quote, sources) if reply["stated"] else ""
    return Coverage(bool(label), label, quote if label else "", tokens)
