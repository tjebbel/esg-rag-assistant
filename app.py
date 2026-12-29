"""Streamlit chat UI for the ESG RAG assistant.

    streamlit run app.py
"""
from __future__ import annotations

import os

import streamlit as st
from dotenv import load_dotenv

from rag.agent import Answer, KnowledgeAssistant
from rag.cli import build_assistant
from rag.kb import documents_overview, load_or_build, save_upload
from rag.llm import LLMConfigError

load_dotenv()
st.set_page_config(page_title="ESG Knowledge Assistant", page_icon="🌿", layout="wide")

EXAMPLES = [
    "What does disclosure B3 ask for, and how do I calculate GHG intensity?",
    "My company has 40 employees. Do I have to report the gender pay gap?",
    "What is the value-chain cap and why does it matter for an SME?",
    "Does electricity from our own solar panels count as renewable consumption?",
]


@st.cache_resource(show_spinner="Building the search index...")
def shared_index():
    return load_or_build()


def start_session() -> None:
    st.session_state.turns = []
    st.session_state.error = None
    try:
        st.session_state.assistant = build_assistant(shared_index())
    except LLMConfigError as exc:
        st.session_state.assistant = None
        st.session_state.error = str(exc)


if "turns" not in st.session_state:
    start_session()
assistant: KnowledgeAssistant | None = st.session_state.assistant
index = shared_index()

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Knowledge base")
    overview = documents_overview(index)
    st.caption(f"{len(overview)} documents · {len(index.chunks)} passages · {index.embedder.name}")
    for _, title, n in overview:
        st.markdown(f"- {title} ({n})")

    for problem in index.problems:
        st.warning(problem)

    uploads = st.file_uploader("Add documents", type=["pdf", "md", "txt", "html"], accept_multiple_files=True)
    if uploads and st.button("Add to knowledge base"):
        for upload in uploads:
            save_upload(upload.name, upload.getvalue())
        shared_index.clear()
        start_session()
        st.rerun()

    st.header("Settings")
    if assistant:
        assistant.verify_answers = st.toggle("Check citations", value=True, help="A second LLM call checks every sentence against its sources.")
        if os.environ.get("TAVILY_API_KEY"):
            st.caption("Web search: on (Tavily)")
        else:
            st.caption("Web search: off (add TAVILY_API_KEY to .env)")
        st.caption(f"Model: `{assistant.llm.model}`")
    if st.button("New conversation"):
        start_session()
        st.rerun()

# ---------------------------------------------------------------- chat
st.title("🌿 ESG Knowledge Assistant")
st.caption(
    "Questions about the EU Voluntary Standard (VSME), CSRD and greenhouse gas reporting. "
    "It searches the documents, answers only from them, cites every sentence and checks its citations."
)
if st.session_state.error:
    st.error(f"{st.session_state.error} Copy .env.example to .env, add your key and restart.")


def render(answer: Answer) -> None:
    st.markdown(answer.text)
    checked, unsupported = answer.checked, answer.unsupported
    if checked and not unsupported:
        st.success(f"Citation check: all {len(checked)} factual sentences are supported by their sources.", icon="✅")
    elif unsupported:
        lines = "\n".join(f"- {c.text} *({c.note})*" for c in unsupported)
        st.warning(f"Citation check: {len(unsupported)} of {len(checked)} sentences not supported:\n{lines}")
    if answer.revised:
        st.caption("Revised once after the citation check found unsupported sentences.")
    with st.expander(f"Sources · {len(answer.cited_sources)} cited"):
        for source in answer.cited_sources:
            link = f" · [link]({source.url})" if source.url.startswith("http") else ""
            st.markdown(f"**[{source.label}] {source.heading}** · {source.origin}{link}")
            st.caption(source.text[:700])
    with st.expander(f"Research steps · {len(answer.steps)}"):
        for step in answer.steps:
            found = f" · {len(step.hits)} results" if step.hits else ""
            st.markdown(f"- `{step.tool}` {step.query}{found}" + ("" if step.ok else " · failed"))


for turn in st.session_state.turns:
    with st.chat_message("user"):
        st.markdown(turn.question)
    with st.chat_message("assistant"):
        render(turn)

question = st.chat_input("Ask about VSME, CSRD or GHG reporting", disabled=assistant is None)
if not st.session_state.turns and assistant is not None:
    st.markdown("**Try one of these:**")
    columns = st.columns(2)
    for i, example in enumerate(EXAMPLES):
        if columns[i % 2].button(example, key=f"example-{i}"):
            question = example

if question and assistant is not None:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.status("Researching...", expanded=True) as status:

            def on_event(kind: str, payload) -> None:
                if kind == "tool":
                    st.write(f"**{payload.name}** · {next(iter(payload.arguments.values()), '')}")
                elif kind == "sources":
                    st.write(f"Assembled {len(payload)} sources")
                elif kind == "verifying":
                    st.write("Checking citations")
                elif kind == "revising":
                    st.write(f"Revising {len(payload)} unsupported sentence(s)")

            try:
                answer = assistant.ask(question, on_event)
            except Exception as exc:
                status.update(label="Failed", state="error")
                st.error(str(exc))
                st.stop()
            status.update(label=f"Done · {len(answer.steps)} research steps", state="complete", expanded=False)
        render(answer)
    st.session_state.turns.append(answer)
