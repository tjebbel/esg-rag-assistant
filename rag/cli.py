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

from . import answer_eval
from .agent import KnowledgeAssistant
from .context import CrossEncoderReranker
from .contextualize import contextualize
from .documents import chunk_document, load_folder
from .embeddings import FastEmbedEmbedder
from .evaluate import ablation, ablation_markdown, compare_models, comparison_markdown, evaluate, format_report, load_questions
from .kb import CONTEXTS, CORPUS, FOLDERS, ROOT, documents_overview, load_or_build
from .llm import LLMConfigError, get_llm
from .structured import TavilySearch

EVAL_DIR = ROOT / "eval"


def build_assistant(index=None) -> KnowledgeAssistant:
    index = index or load_or_build()
    web = TavilySearch(os.environ["TAVILY_API_KEY"]) if os.environ.get("TAVILY_API_KEY") else None
    reranker = CrossEncoderReranker() if os.environ.get("RERANK", "").lower() in ("1", "true", "yes") else None
    check = os.environ.get("CHECK_COVERAGE", "").lower() in ("1", "true", "yes")
    return KnowledgeAssistant(get_llm(), index, web=web, reranker=reranker, check_coverage=check)


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(prog="rag", description="Agentic RAG assistant for EU sustainability reporting")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("index", help="Rebuild the search index")
    ask = commands.add_parser("ask", help="Ask a question")
    ask.add_argument("question")
    evaluation = commands.add_parser("eval", help="Retrieval hit rate per search mode (no LLM needed)")
    evaluation.add_argument("-k", type=int, default=5)
    evaluation.add_argument("--ablation", action="store_true", help="Compare index text variants per language")
    evaluation.add_argument("--models", help="Compare embedding models, comma separated (downloads each one)")
    evaluation.add_argument("--answers", action="store_true", help="Answer-level evaluation (needs an LLM)")
    evaluation.add_argument("--no-revision", action="store_true", help="With --answers: check citations but keep the first answer")
    evaluation.add_argument("--coverage", action="store_true", help="With --answers: first ask whether the sources state the answer")
    evaluation.add_argument("--set", choices=["main", "held-out"], default="main", help="With --answers: which questions (held-out: written before the coverage check was measured)")
    evaluation.add_argument("--grounding", action="store_true", help="With --answers: ask again without the sources that hold the key facts")
    evaluation.add_argument("--limit", type=int, help="Only the first N answer questions")
    evaluation.add_argument("--write", action="store_true", help="Save the results in eval/")
    commands.add_parser("contextualize", help="Write an LLM context sentence for every chunk (contextual retrieval)")
    args = parser.parse_args(argv)

    if args.command == "index":
        index = load_or_build(force=True)
        for doc_id, title, n in documents_overview(index):
            print(f"{n:4d} chunks  {title}  ({doc_id})")
        print(f"{len(index.chunks)} chunks, embedder {index.embedder.name}")
        return 0
    if args.command == "eval" and not args.answers:
        questions = load_questions()
        if args.models:
            chunks = [chunk for doc in load_folder(CORPUS) for chunk in chunk_document(doc)]
            embedders = (FastEmbedEmbedder(name.strip()) for name in args.models.split(","))
            report = comparison_markdown(compare_models(chunks, embedders, questions, args.k), args.k)
            if args.write:
                (EVAL_DIR / "embedding_models.md").write_text(f"# Embedding models compared\n\n{report}\n")
            print(report)
            return 0
        index = load_or_build()
        if args.ablation:
            report = ablation_markdown(ablation(index.chunks, index.embedder, questions, args.k), index.embedder.name, args.k)
            if args.write:
                (EVAL_DIR / "retrieval_results.md").write_text(f"# Retrieval evaluation\n\n{report}\n")
        else:
            report = format_report(evaluate(index, questions, k=args.k), len(questions))
        print(report)
        return 0
    if args.command == "contextualize":
        try:
            llm = get_llm()
        except LLMConfigError as exc:
            print(exc, file=sys.stderr)
            return 2
        documents = load_folder(*FOLDERS)
        chunks = [chunk for doc in documents for chunk in chunk_document(doc)]
        calls = contextualize(chunks, documents, llm, CONTEXTS)
        print(f"{calls} new contexts written for {len(chunks)} chunks to {CONTEXTS}; the index rebuilds on next use.")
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

    if args.command == "eval":  # --answers
        index = assistant.index

        def fresh() -> KnowledgeAssistant:
            made = build_assistant(index)
            made.revise = not args.no_revision
            made.check_coverage = made.check_coverage or args.coverage
            return made

        items = answer_eval.load(answer_eval.HELD_OUT) if args.set == "held-out" else None
        results = answer_eval.run(fresh, items, limit=args.limit, progress=lambda line: print(line, file=sys.stderr), grounding=args.grounding)
        name = "answer_results" + ("_no_revision" if args.no_revision else "") + ("_coverage" if args.coverage else "") + ("_held_out" if items else "")
        model = f"{type(assistant.llm).__name__} · {assistant.llm.model}"
        print(answer_eval.write(results, model, EVAL_DIR, name) if args.write else answer_eval.to_markdown(results, model))
        return 0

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
