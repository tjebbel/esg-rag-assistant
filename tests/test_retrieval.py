import json

import numpy as np
import pytest

from rag.documents import Document, chunk_document, load_document, parse_front_matter
from rag.embeddings import HashingEmbedder
from rag.evaluate import evaluate, load_questions
from rag.index import BM25, HybridIndex, IndexMismatch, reciprocal_rank_fusion, tokenize
from rag.kb import CORPUS


def test_front_matter_and_heading_paths():
    meta, body = parse_front_matter("---\ntitle: T\nsources: https://x.eu\n---\n# T\n## Part\nText.")
    assert meta == {"title": "T", "sources": "https://x.eu"} and body.startswith("# T")
    doc = Document("d", "T", body, meta["sources"], "d.md")
    chunks = chunk_document(doc)
    assert [c.section for c in chunks] == ["Part"] and chunks[0].heading == "T > Part"


def test_long_sections_are_windowed_with_overlap():
    text = "# Doc\n## Long\n" + " ".join(f"Sentence number {i} about energy data." for i in range(80))
    chunks = chunk_document(Document("d", "Doc", text, "", ""), size=400, overlap=80)
    assert len(chunks) > 3 and all(len(c.text) <= 480 for c in chunks)
    assert chunks[1].text.split()[0] in chunks[0].text  # overlap carries context over


def test_html_loader(tmp_path):
    page = tmp_path / "law.html"
    page.write_text("<html><head><title>Regulation</title><script>x()</script></head><body><p>Article 1</p><p>Scope text.</p></body></html>")
    doc = load_document(page)
    assert doc.title == "Regulation" and "Scope text." in doc.text and "x()" not in doc.text


def test_corpus_notes_all_have_titles_and_sources():
    for path in CORPUS.glob("*.md"):
        meta, _ = parse_front_matter(path.read_text())
        assert meta.get("title") and meta.get("sources", "").startswith("http"), path.name


def test_bm25_prefers_rare_matching_terms():
    bm25 = BM25([tokenize("scope 2 location based"), tokenize("scope 1 direct emissions"), tokenize("water withdrawal")])
    scores = bm25.scores(tokenize("location-based scope 2"))
    assert int(np.argmax(scores)) == 0 and scores[2] == 0


def test_reciprocal_rank_fusion_rewards_agreement():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]])
    assert set(sorted(fused, key=fused.get, reverse=True)[:2]) == {"a", "b"} and fused["c"] < fused["a"]


def test_hybrid_search_finds_the_disclosure(index):
    hits = index.search("What does B3 require for energy and emissions?", k=3)
    assert any(h.chunk.doc_id == "vs-basic-module" and "B3" in h.chunk.section for h in hits)


def test_notes_follow_the_adopted_standard_not_the_recommendation(index):
    """The adopted text moved the turnover rate to C5 and dropped GHG intensity and training hours by gender."""
    from rag.structured import Catalog

    basic = {c.section[:3].strip(): c.text for c in index.chunks if c.doc_id == "vs-basic-module"}
    assert "does not ask for GHG intensity" in basic["B3"] and "moved to C5" in basic["B8"]
    catalog = {d["code"]: d for d in Catalog().items}
    assert not any("intensity" in p.lower() for p in catalog["B3"]["datapoints"])
    assert "employee turnover rate" in catalog["C5"]["datapoints"] and "employee turnover rate" not in catalog["B8"]["datapoints"]
    assert not any("gender" in p and "training" in p for p in catalog["B10"]["datapoints"])


def test_index_round_trip_and_embedder_check(index, tmp_path):
    index.save(tmp_path / "saved")
    loaded = HybridIndex.load(tmp_path / "saved", HashingEmbedder())
    assert len(loaded.chunks) == len(index.chunks)
    with pytest.raises(IndexMismatch):
        HybridIndex.load(tmp_path / "saved", HashingEmbedder(dims=64))


def test_eval_questions_point_at_real_sections(index):
    headings = {(c.doc_id, c.heading.lower()) for c in index.chunks}
    for item in load_questions():
        assert any(doc == d and section.lower() in h for doc, section in item["expected"] for d, h in headings), item
    report = evaluate(index, k=5, modes=("keyword", "dense", "hybrid"))
    assert set(report) == {"keyword", "dense", "hybrid"}
    english = [q for q in load_questions() if q.get("lang", "en") == "en"]
    assert evaluate(index, english, k=5)["keyword"]["hit@5"] >= 0.9  # a floor that catches broken chunking or scoring
    json.dumps(report)
