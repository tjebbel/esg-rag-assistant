"""The orchestrator: research with tools, assemble context, answer with citations, verify.

    question -> research loop (LLM picks search_documents / lookup_disclosure / calculate /
                web_search, reads results, re-queries with other words when evidence is thin)
             -> context assembly (merge + rank all hits -> sources S1..Sn)
             -> grounded answer (only from the sources, a citation after every fact)
             -> citation check (unsupported sentences? one revision round)
"""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from . import coverage
from .context import ContextBuilder, Reranker, Source, format_sources
from .index import HybridIndex
from .llm import LLM, Message
from .structured import Catalog, TavilySearch
from .tools import ResearchSession, Step
from .verify import CITATION, Claim, verify

RESEARCH_PROMPT = """You are a research assistant for EU sustainability reporting: the Voluntary Standard (VS, formerly VSME), CSRD and greenhouse gas accounting for companies.

Gather evidence for the user's question with your tools. Someone else writes the answer from what you find.
- search_documents: the knowledge base. Search each part of the question separately, using the words a standard would use. If the passages do not answer it, search again with different words.
- lookup_disclosure: structured data on disclosures B1-B11 and C1-C9. Use it when the question is about what a disclosure requires.
- calculate: arithmetic such as GHG intensity or unit conversions.{web}
Stop when the evidence covers every part of the question, or when two more searches find nothing new. Then reply with one line that starts with DONE: and says what you found and what is missing."""

WEB_LINE = "\n- web_search: recent or external information; prefer official sources such as eur-lex.europa.eu and efrag.org."

ANSWER_PROMPT = """Answer the question using only the numbered sources below.
- Lead with the direct answer, then the details someone needs to act on it.
- After every sentence that states a fact, cite the source or sources that support it, like [S2] or [S1][S3].
- If the sources do not cover part of the question, say so plainly instead of guessing.
- Be concise; use a short list when the answer is a list. Answer in the language of the question.

Sources:
{sources}"""

REPAIR_PROMPT = """A citation check found sentences in your answer that the sources they cite do not support:
{items}
Rewrite the whole answer. Correct those sentences using the sources, or remove them. Keep a citation after every factual sentence."""

NO_ANSWER = "The model returned no answer. Please ask again."

Event = Callable[[str, Any], None]


@dataclass
class Answer:
    question: str
    text: str
    sources: list[Source]
    claims: list[Claim]
    steps: list[Step]
    revised: bool = False
    first_draft: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    coverage: coverage.Coverage | None = None

    @property
    def cited_sources(self) -> list[Source]:
        labels = set(CITATION.findall(self.text))
        return [s for s in self.sources if s.label in labels]

    @property
    def unsupported(self) -> list[Claim]:
        return [c for c in self.claims if c.supported is False]

    @property
    def checked(self) -> list[Claim]:
        return [c for c in self.claims if c.supported is not None]


@dataclass
class KnowledgeAssistant:
    llm: LLM
    index: HybridIndex
    catalog: Catalog = field(default_factory=Catalog)
    web: TavilySearch | None = None
    reranker: Reranker | None = None
    max_research_steps: int = 6
    verify_answers: bool = True
    revise: bool = True  # False: check the citations but keep the first answer (to measure what revising adds)
    use_judge: bool = True
    check_coverage: bool = False  # ask first whether the sources state the answer (coverage.py)
    history: list[Message] = field(default_factory=list)
    history_turns: int = 3

    def ask(self, question: str, on_event: Event | None = None) -> Answer:
        emit = on_event or (lambda kind, payload: None)
        session = ResearchSession(self.index, self.catalog, self.web)
        history = self.history[-2 * self.history_turns :]
        tokens = [0, 0]

        def chat(system: str, messages: list[Message], tools=None, max_tokens: int = 1500) -> str:
            response = self.llm.chat(system, messages, tools, max_tokens=max_tokens)
            tokens[0] += response.input_tokens
            tokens[1] += response.output_tokens
            if tools is not None:
                return response
            return response.text.strip()

        # 1. research loop
        research_system = RESEARCH_PROMPT.format(web=WEB_LINE if self.web else "")
        messages = [*history, Message("user", question)]
        for _ in range(self.max_research_steps):
            response = chat(research_system, messages, session.tools(), max_tokens=1024)
            if not response.tool_calls:
                break
            messages.append(Message("assistant", response.text, response.tool_calls))
            for call in response.tool_calls:
                emit("tool", call)
                output = session.execute(call)
                messages.append(Message("tool", output, tool_call_id=call.id, name=call.name))
        if len(session.context) == 0:  # the model did not search: never answer without evidence
            session.search(question)

        # 2. context assembly
        sources = session.context.assemble(question, reranker=self.reranker)
        emit("sources", sources)

        # 3. grounded answer
        answer_system = ANSWER_PROMPT.format(sources=format_sources(sources))
        covered = coverage.check(question, sources, self.llm, history) if self.check_coverage else None
        if covered:
            tokens[0] += covered.tokens
            emit("coverage", covered)
            if not covered.stated:
                answer_system += coverage.HINT
        answer_messages = [*history, Message("user", question)]
        text = chat(answer_system, answer_messages)
        if not text:  # say so, and keep it out of the next question
            answer = Answer(question, NO_ANSWER, sources, [], session.steps, input_tokens=tokens[0], output_tokens=tokens[1], coverage=covered)
            emit("done", answer)
            return answer
        first_draft, revised = text, False

        # 4. citation check, with one revision round
        claims: list[Claim] = []
        if self.verify_answers:
            emit("verifying", None)
            claims, used = verify(text, sources, self.llm if self.use_judge else None)
            tokens[0] += used
            unsupported = [c for c in claims if c.supported is False]
            if unsupported and self.revise:
                emit("revising", unsupported)
                items = "\n".join(f"- {c.text} ({c.note})" for c in unsupported)
                rewritten = chat(answer_system, [*answer_messages, Message("assistant", text), Message("user", REPAIR_PROMPT.format(items=items))])
                if rewritten:  # an empty rewrite would pass the check; the first answer with its warnings says more
                    text, revised = rewritten, True
                    claims, used = verify(text, sources, self.llm if self.use_judge else None)
                    tokens[0] += used

        self.history += [Message("user", question), Message("assistant", _strip_citations(text))]
        answer = Answer(question, text, sources, claims, session.steps, revised, first_draft if revised else "", tokens[0], tokens[1], covered)
        emit("done", answer)
        return answer

    def answer_from(self, question: str, sources: list[Source]) -> tuple[str, int, int]:
        """Answer from given sources only: no research, no check. Returns the text and the tokens used."""
        system = ANSWER_PROMPT.format(sources=format_sources(sources) or "(none)")
        response = self.llm.chat(system, [Message("user", question)], None, max_tokens=1500)
        return response.text.strip(), response.input_tokens, response.output_tokens

    def reset(self) -> None:
        self.history.clear()


def _strip_citations(text: str) -> str:
    """Old [S1] labels would point at the wrong sources in the next turn."""
    return re.sub(r"\s*\[S\d+\]", "", text)


__all__ = ["Answer", "ContextBuilder", "KnowledgeAssistant"]
