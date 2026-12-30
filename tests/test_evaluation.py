"""Index-text ablation, LLM chunk contexts, and the answer-level evaluation (no network, no key)."""

import json
from dataclasses import dataclass, field

from rag import answer_eval
from rag.cli import main
from rag.contextualize import apply_cached, contextualize
from rag.documents import chunk_document, load_folder
from rag.embeddings import HashingEmbedder
from rag.evaluate import ablation, evaluate, load_questions
from rag.index import HybridIndex
from rag.kb import CORPUS
from rag.llm import LLMResponse


def corpus_chunks():
    documents = load_folder(CORPUS)
    return documents, [chunk for doc in documents for chunk in chunk_document(doc)]


def test_index_text_variants():
    _, chunks = corpus_chunks()
    chunk = next(c for c in chunks if c.section.startswith("B10"))
    assert chunk.index_text(headers=False, context=False) == chunk.text
    assert chunk.index_text().startswith("Voluntary Standard - Basic Module (B1 to B11) > B10")
    chunk.context = "From the B10 section of the Basic Module, on pay."
    assert chunk.index_text().startswith("From the B10 section")
    assert chunk.index_text(context=False).startswith("Voluntary Standard")


def test_headers_earn_their_place_in_keyword_search():
    """Regression guard for a design choice: 'Title > Section' headers must not hurt retrieval."""
    _, chunks = corpus_chunks()
    rows = {(r["variant"], r["language"]): r for r in ablation(chunks, HashingEmbedder(), k=5)}
    plain, headers = rows[("chunk text only", "en")], rows[("+ Title > Section headers", "en")]
    assert headers["hit@5"] >= plain["hit@5"] and headers["mrr"] > plain["mrr"]
    assert {r["mode"] for r in rows.values()} == {"keyword"}  # no dense rows for the hashing stand-in
    assert ("chunk text only", "nl") in rows  # Dutch questions are scored separately


def test_every_question_has_a_reachable_expected_section():
    _, chunks = corpus_chunks()
    headings = {(c.doc_id, c.heading.lower()) for c in chunks}
    for item in load_questions():
        assert any(doc == d and section.lower() in h for doc, section in item["expected"] for d, h in headings), item["question"]


class ContextLLM:
    model = "context-writer"

    def __init__(self):
        self.calls = 0

    def chat(self, system, messages, tools=None, max_tokens=4096):
        self.calls += 1
        chunk = messages[-1].content.split("<chunk>")[1].split("</chunk>")[0].strip()
        return LLMResponse(f"Context for: {chunk[:30]}", [], 50, 10)


def test_contexts_are_written_once_and_cached(tmp_path):
    documents, chunks = corpus_chunks()
    llm, cache = ContextLLM(), tmp_path / "contexts.json"
    assert contextualize(chunks, documents, llm, cache) == len(chunks)
    assert all(c.context.startswith("Context for:") for c in chunks)
    _, fresh = corpus_chunks()
    assert contextualize(fresh, documents, llm, cache) == 0 and llm.calls == len(chunks)
    _, again = corpus_chunks()
    assert apply_cached(again, cache) == len(again)
    index = HybridIndex.build(again, HashingEmbedder())
    assert index.context and "Context for:" in again[0].index_text()
    assert len(json.loads(cache.read_text())) == len(chunks)


def test_fact_matching_and_refusal_detection():
    assert answer_eval.fact_present("More than 1.000 employees and EUR 450 million.", ["1,000", "1000"])
    assert answer_eval.fact_present("Published on 21 September 2026 [S1].", ["21 september 2026"])
    assert not answer_eval.fact_present("Published in 2026.", ["21 september 2026"])
    assert answer_eval.refused("The sources do not cover corporate income tax rates.")
    assert answer_eval.refused("Dat staat niet in de bronnen.")
    assert answer_eval.refused("De bronnen bevatten geen informatie over de boete.") and answer_eval.refused("The sources provided don't state a price.")
    assert not answer_eval.refused("B3 asks for total energy use in MWh [S1].")
    full = "GHG intensity is gross emissions divided by turnover [S2].\n\n- Scope 1 plus Scope 2 [S3].\n\nThe sources do not say whether turnover needs adjusting."
    assert not answer_eval.refused(full)
    assert answer_eval.refused("The provided sources do not name any bank or give any rates.\n\nThey do cover what banks ask [S1].")


@dataclass
class FakeAnswer:
    text: str
    claims: list = field(default_factory=list)
    revised: bool = False
    input_tokens: int = 100
    output_tokens: int = 50

    @property
    def checked(self):
        return [c for c in self.claims if c.supported is not None]

    @property
    def unsupported(self):
        return [c for c in self.claims if c.supported is False]


@dataclass
class Claim:
    supported: bool | None


class FakeAssistant:
    replies = {
        "Which companies still have to report under CSRD after the Omnibus?": FakeAnswer(
            "Companies with more than 1,000 employees and a turnover above EUR 450 million [S1].", [Claim(True)]),
        "How do I convert 245,000 kWh to MWh?": FakeAnswer("Divide by 1,000: 245 MWh [S2].", [Claim(True), Claim(False)]),
        "What is the corporate income tax rate in the Netherlands?": FakeAnswer("The sources do not cover tax rates."),
        "Which bank offers the lowest interest rate on green loans for SMEs?": FakeAnswer("ING offers 2.1% [S1].", [Claim(False)]),
    }

    def ask(self, question):
        return self.replies[question]


def test_answer_evaluation_metrics(monkeypatch):
    items = [item for item in answer_eval.load() if item["question"] in FakeAssistant.replies]
    assert len(items) == 4
    results = answer_eval.run(FakeAssistant, items)
    summary = answer_eval.summarise(results)
    assert summary["answer_accuracy"] == 1.0 and summary["fact_recall"] == 1.0
    assert summary["citation_support"] == 2 / 3  # one of three checked sentences unsupported
    assert summary["abstention"] == 0.5  # answered the green-loan question instead of refusing
    report = answer_eval.to_markdown(results, "fake")
    assert "| Says 'not in the sources' when it is not | 50% |" in report
    assert "green loans" in report.split("## Misses")[1]


def test_cli_ablation_runs_offline(capsys):
    assert main(["eval", "--ablation"]) == 0
    out = capsys.readouterr().out
    assert "+ Title > Section headers" in out and "Dutch" in out


def test_default_retrieval_report_only_shows_meaningful_modes(index):
    report = evaluate(index, load_questions()[:5])
    assert list(report) == ["keyword"]


def test_grounding_takes_away_the_sources_with_the_facts():
    from rag.context import Source

    sources = [Source("S1", "Note", "", "Published on 21 September 2026.", "", "kb", "a"), Source("S2", "Note", "", "About banks.", "", "kb", "b")]
    seen = []

    class Assistant:
        def __init__(self, reply):
            self.reply = reply

        def answer_from(self, question, kept):
            seen.append([s.label for s in kept])
            return self.reply, 10, 5

    facts = [["21 september 2026"]]
    assert answer_eval.is_grounded(Assistant("The sources do not say."), "When?", sources, facts)[0] is True
    assert answer_eval.is_grounded(Assistant("On 21 September 2026."), "When?", sources, facts)[0] is False
    assert seen == [["S2"], ["S2"]]
    assert answer_eval.is_grounded(Assistant("x"), "Was it 21 September 2026?", sources, facts)[0] is None


def test_every_key_fact_can_be_found_or_computed_from_the_corpus():
    text = answer_eval._normal(" ".join(p.read_text() for p in CORPUS.glob("*.md")))
    computed = {"15.25", "250", "245 mwh", "78,5"}  # results of arithmetic, not quoted in the notes as such
    dutch = {"not have to", "vrijwillig", "niet verplicht", "option a", "divided", "may not", "per werknemer"}
    for item in answer_eval.load() + answer_eval.load(answer_eval.HELD_OUT):
        for alternatives in item.get("facts", []):
            known = any(answer_eval._normal(a) in text for a in alternatives)
            assert known or {a.lower() for a in alternatives} & (computed | dutch), (item["question"], alternatives)


def test_revision_can_be_switched_off(index):
    from fakes import ScriptedLLM, answer

    from rag.agent import KnowledgeAssistant

    llm = ScriptedLLM([answer("DONE"), answer("Everyone reports it [S1]."), answer('[{"n": 1, "supported": false, "note": "no"}]')])
    result = KnowledgeAssistant(llm, index, revise=False).ask("Who reports?")
    assert not result.revised and len(result.unsupported) == 1
