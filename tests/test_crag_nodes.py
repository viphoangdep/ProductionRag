"""Unit test cho các nodes trong CRAG StateGraph (Task 2 & 3)."""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from app.core.langgraph.nodes import (
    generate_node,
    grade_documents_node,
    grade_generation_node,
    refine_generation_node,
    retrieve_node,
    rewrite_query_node,
)
from app.schemas.graph import CRAGState


class FakeModel:
    def __init__(self, responses: list[str] | None = None):
        self.responses = responses or ["Rewritten query about Nikon battery"]
        self.call_count = 0

    def invoke(self, prompt: str):
        resp = self.responses[min(self.call_count, len(self.responses) - 1)]
        self.call_count += 1
        mock = MagicMock()
        mock.content = resp
        return mock


def test_crag_state_initialization():
    """Kiểm tra state schema."""
    state: CRAGState = {
        "query": "What battery does Nikon Z use?",
        "search_query": "What battery does Nikon Z use?",
        "retry_retrieval_count": 0,
        "retry_generation_count": 0,
    }
    assert state["query"] == "What battery does Nikon Z use?"
    assert state["retry_retrieval_count"] == 0


def test_retrieve_node():
    """Kiểm tra retrieve_node gọi pipeline và cập nhật context, citations."""
    mock_pipeline = MagicMock()
    mock_pipeline.execute.return_value = (
        "Context text from manual",
        {
            "citations": [{"chunk_id": "chunk_1", "text": "battery spec"}],
            "stage1_top1": 0.85,
        },
    )

    state: CRAGState = {
        "query": "battery spec",
        "search_query": "battery spec",
        "retry_retrieval_count": 0,
    }
    context = {"pipeline": mock_pipeline}

    new_state = retrieve_node(state, context=context)

    assert new_state["context_text"] == "Context text from manual"
    assert len(new_state["citations"]) == 1
    assert new_state["citations"][0]["chunk_id"] == "chunk_1"
    assert new_state["retrieved_chunk_ids"] == ["chunk_1"]


def test_grade_documents_node_relevant():
    """Kiểm tra grade_documents_node đánh giá tài liệu hợp lệ qua fast path hoặc LLM."""
    state: CRAGState = {
        "query": "battery spec",
        "context_text": "Battery model is EN-EL15b.",
        "citations": [{"chunk_id": "chunk_1", "rerank_score": 0.85}],
        "artifact": {"stage1_top1": 0.85},
    }
    new_state = grade_documents_node(state, context={})
    assert new_state["documents_graded_relevant"] is True


def test_grade_documents_node_irrelevant():
    """Kiểm tra grade_documents_node đánh giá tài liệu rỗng hoặc điểm quá thấp."""
    state: CRAGState = {
        "query": "Boeing 747 airplane range",
        "context_text": "",
        "citations": [],
        "artifact": {"stage1_top1": 0.05},
    }
    new_state = grade_documents_node(state, context={})
    assert new_state["documents_graded_relevant"] is False


def test_rewrite_query_node():
    """Kiểm tra rewrite_query_node cập nhật search_query và tăng retry count."""
    fake_model = FakeModel(["nikon z battery en-el15 specifications"])
    state: CRAGState = {
        "query": "What battery does it use?",
        "search_query": "What battery does it use?",
        "retry_retrieval_count": 0,
    }
    context = {"weak_model": fake_model}

    new_state = rewrite_query_node(state, context=context)

    assert new_state["retry_retrieval_count"] == 1
    assert "nikon z battery" in new_state["search_query"].lower()


def test_generate_node_with_context():
    """Kiểm tra generate_node gọi model với context tài liệu."""
    fake_model = FakeModel(["The battery model is EN-EL15b [chunk_1]."])
    state: CRAGState = {
        "query": "What battery does Nikon Z use?",
        "context_text": "[chunk_1] Nikon Z uses EN-EL15b battery.",
        "documents_graded_relevant": True,
        "citations": [{"chunk_id": "chunk_1"}],
    }
    context = {"strong_model": fake_model}

    new_state = generate_node(state, context=context)

    assert "EN-EL15b" in new_state["raw_answer"]
    assert len(new_state["messages"]) >= 1


def test_grade_generation_node():
    """Kiểm tra grade_generation_node gọi GroundingVerifier."""
    mock_verifier = MagicMock()
    mock_verifier.verify.return_value = {
        "is_grounded": True,
        "grounding_score": 1.0,
        "unsupported_claims": [],
        "cited_chunk_ids": ["chunk_1"],
    }
    state: CRAGState = {
        "query": "What battery does Nikon Z use?",
        "context_text": "[chunk_1] Nikon Z uses EN-EL15b battery.",
        "raw_answer": "It uses EN-EL15b [chunk_1].",
        "citations": [{"chunk_id": "chunk_1"}],
    }
    context = {"grounding_verifier": mock_verifier}

    new_state = grade_generation_node(state, context=context)

    assert new_state["is_grounded"] is True
    assert new_state["grounding_score"] == 1.0
    assert new_state["cited_chunk_ids"] == ["chunk_1"]


def test_refine_generation_node():
    """Kiểm tra refine_generation_node viết lại câu trả lời và tăng retry counter."""
    fake_model = FakeModel(["Refined answer: It uses EN-EL15b [chunk_1]."])
    state: CRAGState = {
        "query": "What battery does Nikon Z use?",
        "context_text": "[chunk_1] Nikon Z uses EN-EL15b battery.",
        "raw_answer": "It uses EN-EL15b and also supports solar charging.",
        "unsupported_claims": ["supports solar charging"],
        "retry_generation_count": 0,
    }
    context = {"weak_model": fake_model}

    new_state = refine_generation_node(state, context=context)

    assert new_state["retry_generation_count"] == 1
    assert "Refined answer" in new_state["raw_answer"]

