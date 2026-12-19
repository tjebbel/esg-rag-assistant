"""Smoke test of the Streamlit app with a scripted LLM (no API key, no model download)."""
from pathlib import Path

import pytest
from fakes import ScriptedLLM, answer, call

import rag.cli

APP = str(Path(__file__).resolve().parents[1] / "app.py")
AppTest = pytest.importorskip("streamlit.testing.v1").AppTest


def test_chat_turn_shows_answer_check_and_sources(monkeypatch):
    script = ScriptedLLM(
        [
            call("search_documents", query="value-chain cap"),
            answer("DONE"),
            answer("Protected undertakings have up to 1,000 employees [S1]."),
            answer('[{"n": 1, "supported": true}]'),
        ]
    )
    monkeypatch.setattr(rag.cli, "get_llm", lambda *a, **k: script)
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.chat_input[0].set_value("What is the value-chain cap?").run()
    assert not at.exception
    assert any("Protected undertakings" in m.value for m in at.markdown)
    assert any("all 1 factual sentences" in s.value for s in at.success)
