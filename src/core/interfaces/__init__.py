"""Core custom domain interfaces for enterprise RAG architecture.

Standard retrieval, reranking, and session/key-value stores leverage LangChain Base classes directly:
- BaseRetriever: langchain_core.retrievers.BaseRetriever
- BaseDocumentCompressor: langchain_core.documents.compressor.BaseDocumentCompressor
- BaseChatMessageHistory: langchain_core.chat_history.BaseChatMessageHistory
- BaseStore: langchain_core.stores.BaseStore
"""
from __future__ import annotations

from core.interfaces.asset_store import BaseAssetStore
from core.interfaces.expander import BaseQueryExpander
from core.interfaces.router import BaseQueryRouter, QueryIntent, RouteDecision
from core.interfaces.verifier import BaseGroundingVerifier

__all__ = [
    "BaseAssetStore",
    "BaseQueryExpander",
    "BaseGroundingVerifier",
    "BaseQueryRouter",
    "QueryIntent",
    "RouteDecision",
]
