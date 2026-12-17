"""Integration test cho LangGraph CRAG StateGraph (Task 4)."""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from app.core.langgraph.graph import create_crag_graph


class FakeLLM:
    def __init__(self, responses: list[str]):
        self.responses = responses
        self.call_count = 0

    def invoke(self, prompt_or_messages):
        idx = min(self.call_count, len(self.responses) - 1)
        resp = self.responses[idx]
        self.call_count += 1
        mock = MagicMock()
        mock.content = resp
        return mock


def test_crag_graph_happy_path():
    """Kiểm tra luồng chuẩn: Tìm đúng tài liệu -> Sinh câu trả lời trung thực -> Hoàn thành."""
    mock_pipeline = MagicMock()
    mock_pipeline.execute.return_value = (
        "Nikon Z camera uses EN-EL15b rechargeable Li-ion battery [chunk_001].",
        {
            "citations": [{"chunk_id": "chunk_001", "rerank_score": 0.88}],
            "stage1_top1": 0.88,
        },
    )

    fake_model = FakeLLM([
        "Nikon Z uses EN-EL15b battery [chunk_001].",
    ])

    mock_verifier = MagicMock()
    mock_verifier.verify.return_value = {
        "is_grounded": True,
        "grounding_score": 1.0,
        "unsupported_claims": [],
        "cited_chunk_ids": ["chunk_001"],
    }

    context = {
        "pipeline": mock_pipeline,
        "weak_model": fake_model,
        "strong_model": fake_model,
        "grounding_verifier": mock_verifier,
    }

    app = create_crag_graph(context=context)

    initial_state = {
        "query": "What battery does Nikon Z use?",
        "search_query": "What battery does Nikon Z use?",
        "retry_retrieval_count": 0,
        "retry_generation_count": 0,
    }

    result = app.invoke(initial_state)

    assert "EN-EL15b" in result["raw_answer"]
    assert result["is_grounded"] is True
    assert result["retry_retrieval_count"] == 0
    assert result["retry_generation_count"] == 0


def test_crag_graph_rewrite_loop():
    """Kiểm tra luồng viết lại query: Lần 1 không tìm thấy tài liệu -> Rewrite -> Tìm lại -> Trả lời."""
    mock_pipeline = MagicMock()
    # Lần 1: Rỗng, Lần 2: Có tài liệu
    mock_pipeline.execute.side_effect = [
        ("", {"citations": [], "stage1_top1": 0.05}),
        (
            "Attwater prairie chicken was photographed using flash on black background [chunk_060].",
            {"citations": [{"chunk_id": "chunk_060", "rerank_score": 0.82}], "stage1_top1": 0.82},
        ),
    ]

    fake_model = FakeLLM([
        "attwater prairie chicken flash black background",  # Rewrite query
        "The chicken was photographed with electronic flash [chunk_060].",  # Answer
    ])

    mock_verifier = MagicMock()
    mock_verifier.verify.return_value = {
        "is_grounded": True,
        "grounding_score": 1.0,
        "unsupported_claims": [],
        "cited_chunk_ids": ["chunk_060"],
    }

    context = {
        "pipeline": mock_pipeline,
        "weak_model": fake_model,
        "strong_model": fake_model,
        "grounding_verifier": mock_verifier,
    }

    app = create_crag_graph(context=context)

    initial_state = {
        "query": "Tell me about prairie chicken photo",
        "search_query": "Tell me about prairie chicken photo",
        "retry_retrieval_count": 0,
        "retry_generation_count": 0,
    }

    result = app.invoke(initial_state)

    assert result["retry_retrieval_count"] == 1
    assert "electronic flash" in result["raw_answer"]
    assert result["is_grounded"] is True


def test_crag_graph_hallucination_refine_loop():
    """Kiểm tra luồng tự sửa sai (Self-Refine): Câu trả lời đầu bị ảo giác -> Refine -> Thành công."""
    mock_pipeline = MagicMock()
    mock_pipeline.execute.return_value = (
        "Nikon Z supports XQD cards [chunk_0610].",
        {"citations": [{"chunk_id": "chunk_0610", "rerank_score": 0.9}], "stage1_top1": 0.9},
    )

    fake_model = FakeLLM([
        "Nikon Z supports XQD and microSD with 5G connection.",  # Initial hallucinated answer
        "Nikon Z supports XQD cards [chunk_0610].",  # Refined answer
    ])

    mock_verifier = MagicMock()
    # Lần 1: Bị ảo giác, Lần 2: Grounded
    mock_verifier.verify.side_effect = [
        {
            "is_grounded": False,
            "grounding_score": 0.3,
            "unsupported_claims": ["microSD with 5G connection"],
            "cited_chunk_ids": [],
        },
        {
            "is_grounded": True,
            "grounding_score": 1.0,
            "unsupported_claims": [],
            "cited_chunk_ids": ["chunk_0610"],
        },
    ]

    context = {
        "pipeline": mock_pipeline,
        "weak_model": fake_model,
        "strong_model": fake_model,
        "grounding_verifier": mock_verifier,
    }

    app = create_crag_graph(context=context)

    initial_state = {
        "query": "What card does Nikon Z use?",
        "search_query": "What card does Nikon Z use?",
        "retry_retrieval_count": 0,
        "retry_generation_count": 0,
    }

    result = app.invoke(initial_state)

    assert result["retry_generation_count"] == 1
    assert result["is_grounded"] is True
    assert "XQD cards" in result["raw_answer"]


def test_crag_graph_max_retries_budget_cap():
    """Kiểm tra giới hạn số lần retry: Nếu tài liệu luôn rác và câu trả lời luôn ungrounded, graph vẫn kết thúc an toàn."""
    mock_pipeline = MagicMock()
    mock_pipeline.execute.return_value = ("", {"citations": [], "stage1_top1": 0.0})

    fake_model = FakeLLM([
        "rewritten query attempt",
        "The manual does not contain information about this matter.",
        "Refined answer attempt",
    ])

    mock_verifier = MagicMock()
    # Luôn báo ungrounded
    mock_verifier.verify.return_value = {
        "is_grounded": False,
        "grounding_score": 0.0,
        "unsupported_claims": ["claim 1"],
        "cited_chunk_ids": [],
    }

    context = {
        "pipeline": mock_pipeline,
        "weak_model": fake_model,
        "strong_model": fake_model,
        "grounding_verifier": mock_verifier,
    }

    app = create_crag_graph(context=context)

    initial_state = {
        "query": "Completely unknown concept",
        "search_query": "Completely unknown concept",
        "retry_retrieval_count": 0,
        "retry_generation_count": 0,
    }

    # Phải kết thúc mà không bị RecursionError
    result = app.invoke(initial_state)

    assert result["retry_retrieval_count"] <= 1
    assert result["retry_generation_count"] <= 1
    assert "raw_answer" in result


def test_chat_service_with_crag_agent_engine():
    """Kiểm tra ChatService tích hợp trực tiếp với CRAGAgentEngine."""
    from app.core.langgraph.agent_engine import CRAGAgentEngine
    from app.schemas.chat import ChatQueryRequest
    from app.services.chat import ChatService

    mock_pipeline = MagicMock()
    mock_pipeline.execute.return_value = (
        "Nikon Z camera uses EN-EL15b rechargeable Li-ion battery [chunk_001].",
        {
            "citations": [{"chunk_id": "chunk_001", "rerank_score": 0.88}],
            "stage1_top1": 0.88,
        },
    )

    fake_model = FakeLLM([
        "Nikon Z uses EN-EL15b battery [chunk_001].",
    ])

    mock_verifier = MagicMock()
    mock_verifier.verify.return_value = {
        "is_grounded": True,
        "grounding_score": 1.0,
        "unsupported_claims": [],
        "cited_chunk_ids": ["chunk_001"],
        "citations": [{"chunk_id": "chunk_001", "rerank_score": 0.88, "is_cited": True}],
    }

    context = {
        "pipeline": mock_pipeline,
        "weak_model": fake_model,
        "strong_model": fake_model,
        "grounding_verifier": mock_verifier,
    }

    graph = create_crag_graph(context=context)
    crag_agent = CRAGAgentEngine(graph=graph, context=context)

    service = ChatService(
        agent=crag_agent,
        agent_context=context,
        weak_model=fake_model,
        grounding_verifier=mock_verifier,
    )

    req = ChatQueryRequest(query="What battery does Nikon Z use?")
    resp = service.query(req)

    assert "EN-EL15b" in resp.answer
    assert resp.is_grounded is True
    assert resp.grounding_score == 1.0
    assert len(resp.citations) >= 1


