"""Unit test kiểm tra cấu hình và prompts cho CRAG StateGraph (Task 1)."""
from __future__ import annotations

import pytest

from app.core.prompts import (
    CRAG_REWRITE_PROMPT,
    DOC_GRADER_PROMPT,
    SELF_REFINE_PROMPT,
)
from app.core.config import settings


def test_crag_settings_defaults():
    """Kiểm tra các giá trị cấu hình mặc định cho CRAG StateGraph."""
    assert hasattr(settings, "agent_engine")
    assert settings.agent_engine in ("react", "stategraph")
    assert hasattr(settings, "crag_max_retrieval_retries")
    assert settings.crag_max_retrieval_retries >= 1
    assert hasattr(settings, "crag_max_generation_retries")
    assert settings.crag_max_generation_retries >= 1
    assert hasattr(settings, "crag_doc_relevance_threshold")
    assert 0.0 <= settings.crag_doc_relevance_threshold <= 1.0


def test_crag_prompts_placeholders():
    """Kiểm tra các placeholder cần thiết trong các prompt của CRAG."""
    # DOC_GRADER_PROMPT
    assert "{query}" in DOC_GRADER_PROMPT
    assert "{document}" in DOC_GRADER_PROMPT

    # CRAG_REWRITE_PROMPT
    assert "{query}" in CRAG_REWRITE_PROMPT

    # SELF_REFINE_PROMPT
    assert "{context}" in SELF_REFINE_PROMPT
    assert "{query}" in SELF_REFINE_PROMPT
    assert "{answer}" in SELF_REFINE_PROMPT
    assert "{unsupported_claims}" in SELF_REFINE_PROMPT

