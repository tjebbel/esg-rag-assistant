"""Contextual retrieval: let an LLM write one sentence that situates each chunk in its document.

A chunk such as "Companies with fewer than 150 employees may leave this out" loses its meaning once
it is cut from the B10 section of the Voluntary Standard. Anthropic's contextual retrieval prepends a
short, LLM-written context to every chunk before embedding and keyword indexing; in their tests it
cut failed retrievals by 35% (49% together with contextual BM25). Independent tests report smaller
gains, so this project measures it on its own question set instead of assuming it helps
(`rag eval --ablation`). The deterministic part, "Title > Section" headers, is on by default.

Contexts are cached in .index/contexts.json by chunk text, so they are written once per chunk.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path

from .documents import Chunk, Document
from .llm import LLM, Message

PROMPT = """<document>
{document}
</document>
Here is a chunk from that document:
<chunk>
{chunk}
</chunk>
Write one or two short sentences that situate this chunk within the whole document, to improve search
retrieval of the chunk: name the document, the section and what the chunk is about. Answer with the
sentences only."""


def _key(chunk: Chunk) -> str:
    return hashlib.sha256(f"{chunk.doc_id}\n{chunk.text}".encode()).hexdigest()[:16]


def contextualize(
    chunks: list[Chunk],
    documents: Iterable[Document],
    llm: LLM,
    cache_file: Path | None = None,
    max_document_chars: int = 40_000,
) -> int:
    """Fill chunk.context for every chunk, using the cache where possible. Returns the number of LLM calls."""
    cache: dict[str, str] = json.loads(cache_file.read_text()) if cache_file and cache_file.exists() else {}
    texts = {doc.id: doc.text[:max_document_chars] for doc in documents}
    calls = 0
    for chunk in chunks:
        key = _key(chunk)
        if key not in cache:
            prompt = PROMPT.format(document=texts.get(chunk.doc_id, chunk.text), chunk=chunk.text)
            response = llm.chat("You write retrieval context for document chunks.", [Message("user", prompt)], max_tokens=150)
            cache[key] = " ".join(response.text.split())
            calls += 1
        chunk.context = cache[key]
    if cache_file:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(cache, indent=1, ensure_ascii=False))
    return calls


def apply_cached(chunks: list[Chunk], cache_file: Path) -> int:
    """Fill chunk.context from the cache only (no LLM calls). Returns how many chunks got a context."""
    if not cache_file.exists():
        return 0
    cache = json.loads(cache_file.read_text())
    found = 0
    for chunk in chunks:
        if (context := cache.get(_key(chunk))) is not None:
            chunk.context = context
            found += 1
    return found
