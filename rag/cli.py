"""Command line interface.

    rag index            build (or rebuild) the search index
    rag ask "What does B3 require?"
    rag eval             retrieval quality per search mode
"""
from __future__ import annotations

import argparse
import os
import sys

from dotenv import load_dotenv

from .agent import KnowledgeAssistant
from .context import CrossEncoderReranker
from .evaluate import evaluate, format_report, load_questions
from .kb import documents_overview, load_or_build
from .llm import LLMConfigError, get_llm
from .structured import TavilySearch


def build_assistant(index=None) -> KnowledgeAssistant:
    index = index or load_or_build()
    web = TavilySearch(os.environ["TAVILY_API_KEY"]) if os.environ.get("TAVILY_API_KEY") else None
    reranker = CrossEncoderReranker() if os.environ.get("RERANK", "").lower() in ("1", "true", "yes") else None
    return KnowledgeAssistant(get_llm(), index, web=web, reranker=reranker)


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(prog="rag", description="Agentic RAG assistant for EU sustainability reporting")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("index", help="Rebuild the search index")
    ask = commands.add_parser("ask", help="Ask a question")
    ask.add_argument("question")
    evaluation = commands.add_parser("eval", help="Retrieval hit rate per search mode")
    evaluation.add_argument("-k", type=int, default=5)
    args = parser.parse_args(argv)

    if args.command == "index":
        index = load_or_build(force=True)
        for doc_id, title, n in documents_overview(index):
            print(f"{n:4d} chunks  {title}  ({doc_id})")
        print(f"{len(index.chunks)} chunks, embedder {index.embedder.name}")
        return 0
    if args.command == "eval":
        questions = load_questions()
        print(format_report(evaluate(load_or_build(), questions, k=args.k), len(questions)))
        return 0

    try:
        assistant = build_assistant()
    except LLMConfigError as exc:
        print(exc, file=sys.stderr)
        return 2

    def on_event(kind: str, payload) -> None:
        if kind == "tool":
            print(f"-> {payload.name}: {next(iter(payload.arguments.values()), '')}", file=sys.stderr)
        elif kind == "revising":
            print(f"   revising {len(payload)} unsupported sentence(s)", file=sys.stderr)

    answer = assistant.ask(args.question, on_event)
    print()
    print(answer.text)
    print("\nSources:")
    for source in answer.cited_sources:
        print(f"  [{source.label}] {source.heading}  {source.url}")
    checked = answer.checked
    print(f"\nCitation check: {len(checked) - len(answer.unsupported)}/{len(checked)} sentences supported"
          + (" (after one revision)" if answer.revised else ""), file=sys.stderr)
    for claim in answer.unsupported:
        print(f"  not supported: {claim.text} ({claim.note})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
