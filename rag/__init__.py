"""Agentic RAG assistant for EU sustainability reporting: search, verify, cite."""

from .agent import Answer, KnowledgeAssistant
from .kb import load_or_build

__all__ = ["Answer", "KnowledgeAssistant", "load_or_build"]
__version__ = "0.1.0"
