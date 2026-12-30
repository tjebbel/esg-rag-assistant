from fakes import ScriptedLLM, answer, call

from rag.agent import KnowledgeAssistant

JUDGE_OK = answer('[{"n": 1, "supported": true}, {"n": 2, "supported": true}]')


def test_research_answer_and_verified_citations(index):
    llm = ScriptedLLM(
        [
            call("search_documents", query="B3 energy and greenhouse gas emissions"),
            call("lookup_disclosure", query="B3"),
            answer("DONE: found B3 datapoints."),
            answer("B3 asks for energy use in MWh and Scope 1 and 2 emissions [S1]. Intensity divides emissions by turnover [S2]."),
            JUDGE_OK,
        ]
    )
    events = []
    result = KnowledgeAssistant(llm, index).ask("What does B3 require?", lambda kind, payload: events.append(kind))

    assert [s.tool for s in result.steps] == ["search_documents", "lookup_disclosure"]
    assert len(result.sources) >= 2 and {s.label for s in result.cited_sources} == {"S1", "S2"}
    assert len(result.checked) == 2 and not result.unsupported and not result.revised
    answer_system = llm.calls[3][0]
    assert "[S1]" in answer_system and "only the numbered sources" in answer_system
    assert events[:2] == ["tool", "tool"] and "verifying" in events


def test_unsupported_sentence_triggers_one_revision(index):
    llm = ScriptedLLM(
        [
            call("search_documents", query="gender pay gap"),
            answer("DONE"),
            answer("Every company must report the gender pay gap [S1]. It is a percentage [S1]."),
            answer('[{"n": 1, "supported": false, "note": "the source names a threshold"}, {"n": 2, "supported": true}]'),
            answer("Smaller companies may leave the gender pay gap out [S1]. It is reported in percent [S1]."),
            JUDGE_OK,
        ]
    )
    result = KnowledgeAssistant(llm, index).ask("Do we report the gender pay gap?")
    assert result.revised and result.first_draft.startswith("Every company")
    assert "threshold" in llm.calls[4][1][-1].content  # the revision request quotes the judge
    assert not result.unsupported


def test_assistant_searches_even_if_the_model_does_not(index):
    llm = ScriptedLLM([answer("DONE: nothing needed."), answer("Scope 1 covers direct emissions [S1]."), answer('[{"n": 1, "supported": true}]')])
    result = KnowledgeAssistant(llm, index).ask("What is Scope 1?")
    assert result.sources and result.steps[0].tool == "search_documents"


def test_follow_up_history_drops_old_citation_labels(index):
    assistant = KnowledgeAssistant(ScriptedLLM([answer("DONE"), answer("Scope 1 is direct [S1]."), answer('[{"n": 1, "supported": true}]')]), index)
    assistant.ask("What is Scope 1?")
    assistant.llm = ScriptedLLM([answer("DONE"), answer("Scope 2 is purchased energy [S1]."), answer('[{"n": 1, "supported": true}]')])
    assistant.ask("And Scope 2?")
    research_messages = assistant.llm.calls[0][1]
    assert [m.content for m in research_messages] == ["What is Scope 1?", "Scope 1 is direct.", "And Scope 2?"]


def test_an_empty_rewrite_does_not_replace_the_answer(index):
    judged = answer('[{"n": 1, "supported": false, "note": "the source names a threshold"}]')
    llm = ScriptedLLM([answer("DONE"), answer("Every company must report the gender pay gap [S1]."), judged, answer("  ")])
    result = KnowledgeAssistant(llm, index).ask("Do we report the gender pay gap?")
    assert result.text.startswith("Every company") and not result.revised
    assert len(result.unsupported) == 1  # the reader still sees which sentence is not supported


def test_no_answer_is_said_out_loud_and_not_remembered(index):
    assistant = KnowledgeAssistant(ScriptedLLM([answer("DONE"), answer("")]), index)
    result = assistant.ask("What is Scope 1?")
    assert "no answer" in result.text and result.sources and not result.claims
    assert assistant.history == []
