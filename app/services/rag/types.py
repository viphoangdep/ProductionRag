"""Data contracts and runtime context for RAG pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from langchain_core.documents.compressor import BaseDocumentCompressor
from langchain_core.retrievers import BaseRetriever
from langchain_core.stores import BaseStore

from app.core.interfaces.asset_store import BaseAssetStore


@dataclass
class SearchFilter:
    """Provider-agnostic filter specification for document retrieval."""

    node_id: str | None = None
    section: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RAGRuntimeContext:
    """Strongly-typed runtime context for the RAG search tool and pipeline."""

    retriever: BaseRetriever | Any
    reranker: BaseDocumentCompressor | Any
    assets: BaseAssetStore | Any
    sections: BaseStore | Any = None
    weak_model: Any = None
    strong_model: Any = None
    weak_name: str = ""
    strong_name: str = ""
    cfg: dict[str, Any] = field(default_factory=dict)
    search_cache: dict[tuple, Any] = field(default_factory=dict)
    paraphrase: Callable[[str], list[str]] | None = None
    tool_budget: Any = None
    role: str | None = None
    session_id: str = ""
    standalone_query: str | None = None
