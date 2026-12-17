"""State schema cho LangGraph CRAG (Corrective RAG + Self-RAG)."""
from __future__ import annotations

from typing import Annotated, Any, Sequence, TypedDict
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class CRAGState(TypedDict, total=False):
    """Trạng thái chia sẻ giữa các nodes trong CRAG StateGraph."""

    # Chuẩn LangChain messages (để tương thích LangGraph chat/stream)
    messages: Annotated[Sequence[BaseMessage], add_messages]

    # Vòng đời truy vấn
    query: str
    standalone_query: str | None
    search_query: str

    # Vòng đời truy xuất tài liệu (Retrieval & CRAG)
    context_text: str
    citations: list[dict[str, Any]]
    artifact: dict[str, Any]
    retrieved_chunk_ids: list[str]
    documents_graded_relevant: bool
    relevance_scores: list[float]

    # Vòng đời sinh câu trả lời & Tự sửa sai (Self-RAG)
    raw_answer: str
    is_grounded: bool
    grounding_score: float
    unsupported_claims: list[str]
    cited_chunk_ids: list[str]

    # Kiểm soát số lần thử lại (Budget Control)
    retry_retrieval_count: int
    retry_generation_count: int
    error: str | None

