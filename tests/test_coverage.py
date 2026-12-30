"""The check that the sources state the answer, before one is written."""
from fakes import ScriptedLLM, answer, call

from rag import answer_eval
from rag.agent import KnowledgeAssistant
from rag.context import Source
from rag.coverage import check, find_quote

SOURCES = [
    Source("S1", "Notes", "B9", "An accident is recordable if it leads to death or to more than three days of absence.", "", "knowledge base", "a"),
    Source("S2", "Notes", "B3", "| Energy | MWh |\n| Scope 2 | location-based method |", "", "knowledge base", "b"),
]


def test_a_quote_has_to_be_in_the_sources():
    assert find_quote("An accident is recordable if it leads to death, or to more than three days of absence", SOURCES) == "S1"
    assert find_quote("Scope 2 location-based method", SOURCES) == "S2"  # table marks do not matter
    assert find_quote("An accident costs a company on average 4,000 euro in lost days", SOURCES) == ""
    assert find_quote("three days", SOURCES) == ""  # too short to prove anything


def test_code_overrules_a_made_up_quote_and_ignores_a_broken_reply():
    invented = ScriptedLLM([answer('{"stated": true, "source": "S1", "quote": "The fine for a small company is 10,000 euro per year"}')])
    assert check("What is the fine?", SOURCES, invented).stated is False
    real = ScriptedLLM([answer('Here: {"stated": true, "source": "S2", "quote": "leads to death or to more than three days of absence"}')])
    assert check("When is an accident recordable?", SOURCES, real).source == "S1"  # where it is, not where the model says
    for reply in ("I think so.", '{"stated": "maybe"}', "{broken}"):
        assert check("?", SOURCES, ScriptedLLM([answer(reply)])) is None
    assert check("?", SOURCES, ScriptedLLM([])) is None  # a failing model does not stop the answer


def test_a_calculation_needs_no_passage():
    calculated = [*SOURCES, Source("S3", "Calculation", "", "245000 / 1000 = 245", "", "calculator", "c")]
    assert check("How many MWh?", calculated, ScriptedLLM([])) is None


def test_the_answer_prompt_gets_a_warning_only_when_nothing_was_found(index):
    def run(reply):
        llm = ScriptedLLM([call("search_documents", query="diesel"), answer("DONE"), answer(reply), answer("The sources do not cover this.")])
        result = KnowledgeAssistant(llm, index, check_coverage=True, verify_answers=False).ask("Which emission factor for diesel?")
        return result, llm.calls[-1][0]

    result, system = run('{"stated": false}')
    assert result.coverage.stated is False and "found no passage" in system and answer_eval.refused(result.text)
    result, system = run("no idea")
    assert result.coverage is None and "found no passage" not in system


def test_the_held_out_questions_are_new():
    known = {item["question"] for item in answer_eval.load()}
    held_out = answer_eval.load(answer_eval.HELD_OUT)
    assert len(held_out) == 20 and sum(bool(item.get("out_of_scope")) for item in held_out) == 10
    assert not known & {item["question"] for item in held_out}
