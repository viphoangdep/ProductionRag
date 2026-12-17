"""Registry tools của LangGraph agent."""
from app.core.langgraph.tools.search_documents import search_documents

tools = [search_documents]

__all__ = [
    "tools",
    "search_documents",
]
