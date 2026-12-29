"""Loading and cutting documents people upload: clashing names, damaged files, long lines, PDF pages."""
import pytest

import rag.kb
from rag.documents import _windows, chunk_document, load_folder
from rag.embeddings import HashingEmbedder, prefixes
from rag.evaluate import compare_models, comparison_markdown, load_questions
from rag.index import HybridIndex, tokenize
from rag.kb import CORPUS, load_or_build, save_upload
from rag.structured import calculate


def make_pdf(pages: list[str]) -> bytes:
    """A minimal PDF with one line of text per page, so the test needs no PDF library."""
    objects = ["<< /Type /Catalog /Pages 2 0 R >>",
               f"<< /Type /Pages /Kids [{' '.join(f'{4 + 2 * i} 0 R' for i in range(len(pages)))}] /Count {len(pages)} >>",
               "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    for i, text in enumerate(pages):
        stream = f"BT /F1 12 Tf 40 700 Td ({text}) Tj ET"
        objects.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 800] /Resources << /Font << /F1 3 0 R >> >> /Contents {5 + 2 * i} 0 R >>")
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
    out, offsets = "%PDF-1.4\n", []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n{body}\nendobj\n"
    table = "".join(f"{offset:010d} 00000 n \n" for offset in offsets)
    return (out + f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n{table}trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{len(out)}\n%%EOF").encode()


def test_files_with_the_same_name_keep_their_own_chunks(tmp_path):
    (tmp_path / "2025").mkdir()
    (tmp_path / "report.md").write_text("# Water\n\nWater use was 1,350 m3.")
    (tmp_path / "report.txt").write_text("Gas use was 18,420 m3.")
    (tmp_path / "2025" / "report.md").write_text("# Waste\n\nWaste was 31 tonnes.")
    documents = load_folder(tmp_path)
    assert len({d.id for d in documents}) == 3
    index = HybridIndex.build([c for d in documents for c in chunk_document(d)], HashingEmbedder())
    for hit in index.search("gas use", mode="keyword", k=3):
        assert index.get(hit.chunk.id) is hit.chunk
    assert "18,420" in index.search("gas", mode="keyword", k=1)[0].chunk.text


def test_a_damaged_file_does_not_take_the_rest_down(tmp_path):
    (tmp_path / "good.md").write_text("# Good\n\nText.")
    (tmp_path / "broken.pdf").write_bytes(b"%PDF-1.4 not really a pdf")
    (tmp_path / "empty.txt").write_text("  \n")
    problems: list[str] = []
    assert [d.id for d in load_folder(tmp_path, problems=problems)] == ["good"]
    assert any("broken.pdf" in p for p in problems) and any("empty.txt: no text" in p for p in problems)


def test_problems_are_kept_with_the_index(tmp_path, monkeypatch):
    (tmp_path / "scan.pdf").write_bytes(make_pdf(["", ""]))
    (tmp_path / "note.md").write_text("# Note\n\nText.")
    monkeypatch.setattr(rag.kb, "FOLDERS", (tmp_path,))
    first = load_or_build(HashingEmbedder(), index_dir=tmp_path / ".idx")
    again = load_or_build(HashingEmbedder(), index_dir=tmp_path / ".idx")
    assert first.problems == again.problems == ["scan.pdf: no text found (a scan needs OCR first)"]


def test_text_without_full_stops_is_still_cut():
    pieces = _windows("word " * 3000, 900, 150)
    assert len(pieces) > 10 and max(map(len, pieces)) <= 900 + 150
    assert max(map(len, _windows("x" * 5000, 900, 0))) <= 900


def test_pdf_chunks_know_their_page(tmp_path):
    (tmp_path / "law.pdf").write_bytes(make_pdf(["Water withdrawal is reported per site.", "Energy is reported in MWh.", "Waste is reported in tonnes."]))
    (document,) = load_folder(tmp_path)
    chunks = chunk_document(document, size=45, overlap=0)
    pages = {word: next(c.page for c in chunks if word in c.text) for word in ("Water", "Energy", "Waste")}
    assert pages == {"Water": 1, "Energy": 2, "Waste": 3}
    assert next(c for c in chunks if "Energy" in c.text).place.endswith("p. 2")


@pytest.mark.parametrize("name", ["../../evil.md", "..\\..\\evil.md", "/etc/evil.md"])
def test_uploads_stay_in_their_folder(tmp_path, monkeypatch, name):
    monkeypatch.setattr(rag.kb, "UPLOADS", tmp_path / "uploads")
    assert save_upload(name, b"text").parent == tmp_path / "uploads"


def test_uploads_do_not_overwrite_each_other(tmp_path, monkeypatch):
    monkeypatch.setattr(rag.kb, "UPLOADS", tmp_path)
    first, same, other = save_upload("a.md", b"one"), save_upload("a.md", b"one"), save_upload("a.md", b"two")
    assert first == same and other.name == "a (2).md" and first.read_bytes() == b"one"


def test_accents_do_not_split_words():
    assert "een" not in tokenize("één getal")  # a stop word, with or without accents
    assert tokenize("coëfficiënt CO₂") == ["coefficient", "co2"]


def test_powers_are_bounded():
    assert calculate("2 ** 10") == 1024
    for expression in ("((9**99)**99)**99", "2 ** 1000", "1+" * 400 + "1"):
        with pytest.raises(ValueError):
            calculate(expression)


def test_dutch_questions_mirror_the_english_ones():
    questions = load_questions()
    dutch = [q for q in questions if q.get("lang") == "nl"]
    english = [q for q in questions if q.get("lang", "en") == "en"]
    assert (len(english), len(dutch)) == (33, 34)
    assert len({q["question"] for q in questions}) == len(questions)


def test_model_comparison_table():
    chunks = [c for d in load_folder(CORPUS) for c in chunk_document(d)]

    class Semantic:  # counts as a real embedding model, so dense and hybrid rows appear
        name = "fastembed:test/model"
        _inner = HashingEmbedder()
        embed_documents = _inner.embed_documents
        embed_query = _inner.embed_query

    table = comparison_markdown(compare_models(chunks, [Semantic(), Semantic()]))
    assert table.count("| none |") == 2 and "test/model | 34 Dutch | hybrid" in table
    assert prefixes("intfloat/multilingual-e5-small") == ("query: ", "passage: ") and prefixes("BAAI/bge-small-en-v1.5") == ("", "")
