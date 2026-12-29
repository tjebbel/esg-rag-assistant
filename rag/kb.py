"""The knowledge base on disk: which folders are indexed, and when to rebuild."""
from __future__ import annotations

import hashlib
import re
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
INDEX_VERSION = 2  # raise when chunking or the stored fields change, so saved indexes are rebuilt
CONTEXTS = ROOT / "data" / "contexts.json"  # written by `rag contextualize`; small, safe to commit


def load_or_build(embedder: Embedder | None = None, force: bool = False, index_dir: Path | None = None) -> HybridIndex:
    """Load the saved index, or rebuild it when documents or the embedder changed."""
    embedder = embedder or get_embedder()
    index_dir = index_dir or INDEX_DIR
    current = f"v{INDEX_VERSION}:" + fingerprint(*FOLDERS) + (f":{hashlib.sha256(CONTEXTS.read_bytes()).hexdigest()[:12]}" if CONTEXTS.exists() else "")
    if not force and (index_dir / "meta.json").exists():
        try:
            index = HybridIndex.load(index_dir, embedder)
            if index.fingerprint == current:
                return index
        except (IndexMismatch, OSError, ValueError, KeyError, TypeError):
            pass
    problems: list[str] = []
    documents = load_folder(*FOLDERS, problems=problems)
    chunks = [chunk for doc in documents for chunk in chunk_document(doc)]
    apply_cached(chunks, CONTEXTS)  # LLM-written chunk contexts, if `rag contextualize` has run
    index = HybridIndex.build(chunks, embedder, current)
    index.problems = problems
    if index_dir.exists():
        shutil.rmtree(index_dir)
    index.save(index_dir)
    return index


def save_upload(name: str, data: bytes) -> Path:
    """Store an uploaded file under its own name, never outside the uploads folder and never over another file."""
    clean = re.sub(r"[^\w.\- ()]+", "_", Path(name.replace("\\", "/")).name).strip(". ") or "upload.txt"
    UPLOADS.mkdir(parents=True, exist_ok=True)
    path, number = UPLOADS / clean, 2
    while path.exists() and path.read_bytes() != data:
        path, number = UPLOADS / f"{Path(clean).stem} ({number}){Path(clean).suffix}", number + 1
    path.write_bytes(data)
    return path


def documents_overview(index: HybridIndex) -> list[tuple[str, str, int]]:
    """(doc id, title, number of chunks) per document in the index."""
    counts: dict[str, tuple[str, int]] = {}
    for chunk in index.chunks:
        title, n = counts.get(chunk.doc_id, (chunk.title, 0))
        counts[chunk.doc_id] = (title, n + 1)
    return [(doc_id, title, n) for doc_id, (title, n) in counts.items()]
