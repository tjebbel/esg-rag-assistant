"""The research tools and the state of one research run."""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from .context import Candidate, ContextBuilder
from .index import HybridIndex
from .llm import Tool, ToolCall
from .structured import Catalog, TavilySearch, calculate

SNIPPET_CHARS = 600


@dataclass
class Step:
    tool: str
    query: str
    output: str
    ok: bool = True
    hits: list[str] = field(default_factory=list)


SEARCH = Tool(
    name="search_documents",
    description=(
        "Hybrid semantic + keyword search over the knowledge base (notes on the EU Voluntary Standard / VSME, "
        "CSRD after Omnibus I, GHG accounting and energy data, plus any official texts or uploads). "
        "Returns the best passages with their ids."
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "What to look for, in the words a standard would use and in the language of the documents (the built-in notes are in English)."},
            "k": {"type": "integer", "description": "How many passages (default 6, max 10)."},
        },
        "required": ["query"],
    },
)
LOOKUP = Tool(
    name="lookup_disclosure",
    description="Look up disclosures of the Voluntary Standard (B1-B11, C1-C9) as structured data, by code (B3) or topic (water, gender pay gap).",
    parameters={"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
)
CALCULATE = Tool(
    name="calculate",
    description="Evaluate an arithmetic expression, e.g. (25 + 36) / 4 for GHG intensity or 245000 / 1000 for kWh to MWh.",
    parameters={"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]},
)
WEB = Tool(
    name="web_search",
    description="Search the live web for recent or external information. Prefer official sources (eur-lex.europa.eu, efrag.org, ec.europa.eu).",
    parameters={"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
)


class ResearchSession:
    def __init__(self, index: HybridIndex, catalog: Catalog, web: TavilySearch | None = None):
        self.index = index
        self.catalog = catalog
        self.web = web
        self.context = ContextBuilder()
        self.steps: list[Step] = []

    def tools(self) -> list[Tool]:
        return [SEARCH, LOOKUP, CALCULATE] + ([WEB] if self.web else [])

    def execute(self, call: ToolCall) -> str:
        args = call.arguments
        try:
            if call.name == "search_documents":
                return self.search(args["query"], int(args.get("k") or 6))
            if call.name == "lookup_disclosure":
                return self.lookup(args["query"])
            if call.name == "calculate":
                value = calculate(args["expression"])
                line = f"{args['expression']} = {value:.10g}"
                # The result becomes a source, so the answer can cite the arithmetic it uses.
                self.context.add_ranking([Candidate(f"calc:{args['expression']}", "Calculation", "", line, "", "calculator")])
                return self._log("calculate", args["expression"], line)
            if call.name == "web_search" and self.web:
                return self.web_search(args["query"])
            return self._log(call.name, json.dumps(args), f"Error: unknown tool {call.name}.", ok=False)
        except Exception as exc:
            return self._log(call.name, json.dumps(args), f"Error: {exc}", ok=False)

    # ------------------------------------------------------------------ tools

    def search(self, query: str, k: int = 6) -> str:
        hits = self.index.search(query, k=max(1, min(k, 10)))
        self.context.add_ranking(
            [Candidate(h.chunk.id, h.chunk.title, h.chunk.place, h.chunk.text, h.chunk.source, "knowledge base") for h in hits]
        )
        if not hits:
            return self._log("search_documents", query, "No passages found. Try other words.")
        lines = [f"[{h.chunk.id}] {h.chunk.heading}\n{h.chunk.text[:SNIPPET_CHARS]}" for h in hits]
        return self._log("search_documents", query, "\n\n".join(lines), hits=[h.chunk.id for h in hits])

    def lookup(self, query: str) -> str:
        items = self.catalog.lookup(query)
        self.context.add_ranking(
            [
                Candidate(f"catalog:{i['code']}", "Disclosure catalog", f"{i['code']} {i['title']}", Catalog.describe(i), "data/vs_disclosures.json", "catalog")
                for i in items
            ]
        )
        if not items:
            return self._log("lookup_disclosure", query, "No matching disclosure. Codes are B1-B11 and C1-C9.")
        return self._log("lookup_disclosure", query, "\n".join(Catalog.describe(i) for i in items), hits=[f"catalog:{i['code']}" for i in items])

    def web_search(self, query: str) -> str:
        results = self.web.search(query)
        self.context.add_ranking([Candidate(r.url, r.title, "", r.content, r.url, "web") for r in results])
        lines = [f"[{r.url}] {r.title}\n{r.content[:SNIPPET_CHARS]}" for r in results]
        return self._log("web_search", query, "\n\n".join(lines) or "No results.", hits=[r.url for r in results])

    def _log(self, tool: str, query: str, output: str, ok: bool = True, hits: list[str] | None = None) -> str:
        self.steps.append(Step(tool, query, output, ok, hits or []))
        return output
