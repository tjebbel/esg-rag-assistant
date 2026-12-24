"""The knowledge base on disk: which folders are indexed, and when to rebuild."""
from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

from .contextualize import apply_cached
from .documents import chunk_document, fingerprint, load_folder
from .embeddings import Embedder, get_embedder
from .index import HybridIndex, IndexMismatch

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data" / "corpus"  # study notes, in the repo
OFFICIAL = ROOT / "data" / "official"  # official texts, downloaded by scripts/download_official.py
UPLOADS = ROOT / "data" / "uploads"  # files added in the app
FOLDERS = (CORPUS, OFFICIAL, UPLOADS)
INDEX_DIR = ROOT / ".index"
CONTEXTS = ROOT / "data" / "contexts.json"  # written by `rag contextualize`; small, safe to commit


def load_or_build(embedder: Embedder | None = None, force: bool = False, index_dir: Path | None = None) -> HybridIndex:
    """Load the saved index, or rebuild it when documents or the embedder changed."""
    embedder = embedder or get_embedder()
    index_dir = index_dir or INDEX_DIR
    current = fingerprint(*FOLDERS) + (f":{hashlib.sha256(CONTEXTS.read_bytes()).hexdigest()[:12]}" if CONTEXTS.exists() else "")
    if not force and (index_dir / "meta.json").exists():
        try:
            index = HybridIndex.load(index_dir, embedder)
            if index.fingerprint == current:
                return index
        except (IndexMismatch, OSError, ValueError, KeyError):
            pass
    documents = load_folder(*FOLDERS)
    chunks = [chunk for doc in documents for chunk in chunk_document(doc)]
    apply_cached(chunks, CONTEXTS)  # LLM-written chunk contexts, if `rag contextualize` has run
    index = HybridIndex.build(chunks, embedder, current)
    if index_dir.exists():
        shutil.rmtree(index_dir)
    index.save(index_dir)
    return index


def documents_overview(index: HybridIndex) -> list[tuple[str, str, int]]:
    """(doc id, title, number of chunks) per document in the index."""
    counts: dict[str, tuple[str, int]] = {}
    for chunk in index.chunks:
        title, n = counts.get(chunk.doc_id, (chunk.title, 0))
        counts[chunk.doc_id] = (title, n + 1)
    return [(doc_id, title, n) for doc_id, (title, n) in counts.items()]
