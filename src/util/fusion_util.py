"""Pure algorithmic operations and helper formulas for RAG fusion.

Canonical implementation lives in `core.rag.fusion`.
This module re-exports all symbols for backwards compatibility.
"""
from __future__ import annotations

from core.rag.fusion import (
    aggregate_parents,
    group_key,
    group_title,
    is_evidence_sufficient,
    rrf_fuse,
    top_parents_expand,
)

__all__ = [
    "rrf_fuse",
    "group_key",
    "group_title",
    "aggregate_parents",
    "top_parents_expand",
    "is_evidence_sufficient",
]
