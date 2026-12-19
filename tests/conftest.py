import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rag.embeddings import HashingEmbedder  # noqa: E402
from rag.kb import load_or_build  # noqa: E402


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    """Tests never download models and never touch the real index folder."""
    monkeypatch.setenv("EMBEDDER", "hashing")
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.delenv("RERANK", raising=False)
    monkeypatch.setattr("rag.kb.INDEX_DIR", tmp_path / "index")


@pytest.fixture()
def index(tmp_path):
    return load_or_build(HashingEmbedder(), index_dir=tmp_path / "kb-index")
