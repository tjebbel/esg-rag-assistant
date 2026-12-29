"""Structured tools: the disclosure catalog, a safe calculator and (optional) live web search."""
from __future__ import annotations

import ast
import json
import operator
import re
from dataclasses import dataclass
from pathlib import Path

import httpx

CATALOG_PATH = Path(__file__).resolve().parents[1] / "data" / "vs_disclosures.json"


class Catalog:
    """Disclosures B1-B11 and C1-C9 of the Voluntary Standard as structured data."""

    def __init__(self, path: Path = CATALOG_PATH):
        data = json.loads(path.read_text())
        self.standard = data["standard"]
        self.items = data["disclosures"]
        self._by_code = {item["code"]: item for item in self.items}

    def lookup(self, query: str, limit: int = 3) -> list[dict]:
        codes = [c.upper() for c in re.findall(r"\b[BbCc]\d{1,2}\b", query)]
        exact = [self._by_code[c] for c in codes if c in self._by_code]
        if exact:
            return exact[:limit]
        words = set(re.findall(r"[a-z0-9]+", query.lower())) - {"the", "and", "of", "for", "what", "which", "does", "a"}
        scored = []
        for item in self.items:
            haystack = " ".join([item["title"], item["area"], item["applies"], *item["datapoints"]]).lower()
            score = sum(1 for w in words if w in haystack) + 2 * sum(1 for w in words if w in item["title"].lower())
            if score:
                scored.append((score, item))
        return [item for _, item in sorted(scored, key=lambda pair: -pair[0])[:limit]]

    @staticmethod
    def describe(item: dict) -> str:
        points = "; ".join(item["datapoints"])
        return f"{item['code']} ({item['module']} Module, {item['area']}): {item['title']}. Asks for: {points}. Applies: {item['applies']}"


_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}
_FUNCTIONS = {"round": round, "abs": abs, "min": min, "max": max}


def calculate(expression: str) -> float:
    """Evaluate arithmetic safely: numbers, + - * / // % **, parentheses, round/abs/min/max."""

    def walk(node):
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
            left, right = walk(node.left), walk(node.right)
            if isinstance(node.op, ast.Pow) and (abs(right) > 100 or abs(left) > 1e6):
                raise ValueError("That power is too large.")  # ((9**99)**99)**99 would keep the machine busy for hours
            return _OPERATORS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPERATORS:
            return _OPERATORS[type(node.op)](walk(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCTIONS:
            return _FUNCTIONS[node.func.id](*[walk(a) for a in node.args])
        raise ValueError(f"Not allowed in a calculation: {ast.dump(node)[:60]}")

    if len(expression) > 300:
        raise ValueError("The expression is too long.")
    cleaned = re.sub(r"(?<=\d),(?=\d{3}\b)", "", expression)  # 61,041 -> 61041
    cleaned = re.sub(r"(?<=[\d)])\s*[x×]\s*(?=[\d(])", "*", cleaned)  # 3 x 4 -> 3*4
    return walk(ast.parse(cleaned, mode="eval"))


@dataclass
class WebResult:
    title: str
    url: str
    content: str


class TavilySearch:
    """Live web search through the Tavily API (free tier available at tavily.com)."""

    def __init__(self, api_key: str):
        self.api_key = api_key

    def search(self, query: str, max_results: int = 5) -> list[WebResult]:
        response = httpx.post(
            "https://api.tavily.com/search",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={"query": query, "max_results": max_results, "search_depth": "basic"},
            timeout=30,
        )
        response.raise_for_status()
        return [
            WebResult(r.get("title", ""), r.get("url", ""), r.get("content", ""))
            for r in response.json().get("results", [])
        ]
