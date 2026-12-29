import pytest

from rag.context import Candidate, ContextBuilder, Source
from rag.llm import ToolCall
from rag.structured import Catalog, calculate
from rag.tools import ResearchSession
from rag.verify import _parse_verdicts, split_claims, verify


def test_calculator_handles_report_maths_and_refuses_code():
    assert calculate("(25 + 36) / 4") == 15.25
    assert calculate("245,000 / 1000") == 245
    assert calculate("3 x 4") == 12 and calculate("max(1, 2)") == 2
    for bad in ["__import__('os').system('ls')", "open('x')", "a + 1", "2 ** 1000"]:
        with pytest.raises(ValueError):
            calculate(bad)


def test_catalog_lookup_by_code_and_topic():
    catalog = Catalog()
    assert [i["code"] for i in catalog.lookup("what does b3 require")] == ["B3"]
    assert catalog.lookup("gender pay gap")[0]["code"] == "B10"
    assert len(catalog.items) == 20


def test_session_pools_evidence_across_tools(index):
    session = ResearchSession(index, Catalog())
    out = session.execute(ToolCall("1", "search_documents", {"query": "location-based Scope 2"}))
    session.execute(ToolCall("2", "lookup_disclosure", {"query": "B3"}))
    failed = session.execute(ToolCall("3", "calculate", {"expression": "import os"}))
    assert out.startswith("[") and failed.startswith("Error")
    assert [s.tool for s in session.steps] == ["search_documents", "lookup_disclosure", "calculate"]
    sources = session.context.assemble("scope 2")
    assert sources[0].label == "S1" and any(s.origin == "catalog" for s in sources)


def test_context_budget_and_fusion():
    builder = ContextBuilder()
    a, b, c = (Candidate(k, k.upper(), "", "x" * 500, "", "knowledge base") for k in "abc")
    builder.add_ranking([a, b, c])
    builder.add_ranking([b, a])
    sources = builder.assemble("q", max_chars=1000)
    assert [s.key for s in sources] == ["a", "b"]  # c dropped by the budget; a and b both agreed on


SOURCES = [
    Source("S1", "Basic Module", "B3", "Total energy consumption in MWh and Scope 1 and Scope 2 emissions in tCO2e.", "", "knowledge base", "k1"),
    Source("S2", "GHG basics", "Intensity", "GHG intensity is gross emissions divided by turnover.", "", "knowledge base", "k2"),
]


def test_claims_keep_citations_after_the_full_stop():
    claims = split_claims("B3 asks for energy in MWh. [S1] Intensity is emissions over turnover [S2].\n- The sources do not cover water.")
    assert [c.citations for c in claims] == [["S1"], ["S2"], []]


def test_lexical_check_without_a_judge():
    answer = "B3 asks for total energy consumption in MWh [S1]. GHG intensity is emissions divided by employees [S2]. It also needs 42 sites [S1]. Water is required [S9]. Biodiversity is mandatory. The sources do not cover water."
    claims, tokens = verify(answer, SOURCES, llm=None)
    verdicts = [(c.supported, c.note.split()[0] if c.note else "") for c in claims]
    assert verdicts[0] == (True, "")
    assert verdicts[2][0] is False and "42" in claims[2].note
    assert verdicts[3] == (False, "cites") and verdicts[4] == (False, "no")
    assert claims[5].supported is None and tokens == 0


def test_judge_reply_parsing_is_tolerant():
    assert _parse_verdicts('Sure: [{"n": 1, "supported": true}, {"n": 2, "supported": false, "note": "wrong"}]') == {1: (True, ""), 2: (False, "wrong")}
    assert _parse_verdicts("not json") == {}


def test_lead_ins_and_refusals_are_not_counted_as_unsupported_facts():
    answer = (
        "The sources do not give Heineken's emissions.\n\nThe datapoints are:\n- Energy in MWh [S1].\n\n"
        "Companies with 1,000 employees report:\n\nBiodiversity is mandatory."
    )
    claims, _ = verify(answer, SOURCES, llm=None)
    assert [c.supported for c in claims] == [None, None, True, False, False]  # a lead-in with a figure is still a claim


def test_a_calculation_becomes_a_source_that_can_be_cited(index):
    session = ResearchSession(index, Catalog())
    session.execute(ToolCall("1", "calculate", {"expression": "245000 / 1000"}))
    source = session.context.assemble("kWh to MWh")[0]
    assert source.origin == "calculator" and source.text == "245000 / 1000 = 245"
    claims, _ = verify(f"That is 245 MWh, because 245000 / 1000 = 245 [{source.label}].", [source], llm=None)
    assert claims[0].supported


def test_lexical_check_compares_numbers_as_values():
    source = Source("S1", "Scope", "Thresholds", "Undertakings with fewer than 250 employees; the report covers 61,041 MWh under B3.", "", "knowledge base", "k")
    supported = lambda answer: verify(answer, [source], llm=None)[0][0].supported  # noqa: E731
    assert supported("It applies to undertakings with fewer than 250 employees [S1].")
    assert not supported("It applies to undertakings with fewer than 25 employees [S1].")  # 25 is inside 250, not in the source
    assert not supported("It applies to undertakings with fewer than 50 employees [S1].")
    assert supported("The report covers 61041.0 MWh under B3 [S1].")  # the same value, written differently
    assert not supported("The report covers 3 MWh under B3 [S1].")  # the 3 of B3 is a code, not an amount
