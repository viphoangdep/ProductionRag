"""Unified model factory for LLMs, embeddings, and rerankers.

Provides single-point initialization for:
- Chat models (OpenAI, Ollama, Anthropic, etc. via init_chat_model)
- Embedding models (via init_embeddings)
- CrossEncoder rerankers (via sentence_transformers)
"""
from __future__ import annotations

import logging
from typing import Any

from langchain.chat_models import init_chat_model
from langchain.embeddings import init_embeddings

log = logging.getLogger("ai-service")


def timeout_kwarg(spec: str, timeout: int) -> dict[str, Any]:
    """Provider-specific timeout handling (e.g. Ollama uses client_kwargs)."""
    if spec.startswith("ollama:"):
        return {"client_kwargs": {"timeout": timeout}}
    return {"timeout": timeout}


def create_chat_model(spec: str, api_key: str = "", timeout: int | None = None):
    """Initialize a LangChain BaseChatModel based on spec 'provider:model'."""
    kw: dict[str, Any] = {"temperature": 0}
    if api_key:
        kw["api_key"] = api_key
    if timeout:
        kw.update(timeout_kwarg(spec, timeout))
    return init_chat_model(spec, **kw)


def create_embeddings(spec: str, api_key: str = "", timeout: int | None = None):
    """Initialize a LangChain Embeddings model based on spec."""
    kw: dict[str, Any] = {}
    if timeout:
        kw.update(timeout_kwarg(spec, timeout))
    try:
        if api_key:
            return init_embeddings(spec, api_key=api_key, **kw)
        return init_embeddings(spec, **kw)
    except (TypeError, ValueError):
        # Local providers (e.g. OllamaEmbeddings) don't accept api_key -> retry without it
        return init_embeddings(spec, **kw)


def create_reranker_model(spec: str):
    """Initialize a SentenceTransformer CrossEncoder reranker model."""
    from sentence_transformers import CrossEncoder  # lazy load

    return CrossEncoder(spec)

