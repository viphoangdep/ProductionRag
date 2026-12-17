"""Xây dựng và biên dịch LangGraph StateGraph cho Corrective RAG + Self-RAG."""
from __future__ import annotations

import functools
import logging
from typing import Any

from langgraph.graph import END, START, StateGraph

from app.core.config import settings
from app.core.langgraph.nodes import (
    generate_node,
    grade_documents_node,
    grade_generation_node,
    refine_generation_node,
    retrieve_node,
    rewrite_query_node,
)
from app.schemas.graph import CRAGState

log = logging.getLogger("crag-graph")


def decide_to_generate(state: CRAGState) -> str:
    """Routing sau khi grade documents:
    - Nếu tài liệu relevant -> sang 'generate'
    - Nếu không relevant nhưng đã chạm max retrieval retries -> vẫn sang 'generate' (để sinh câu từ chối an toàn)
    - Nếu không relevant và còn budget -> sang 'rewrite_query'
    """
    is_relevant = state.get("documents_graded_relevant", False)
    retries = state.get("retry_retrieval_count", 0)
    max_retries = getattr(settings, "crag_max_retrieval_retries", 1)

    if is_relevant:
        log.info("CRAG routing: docs are relevant -> generate")
        return "generate"

    if retries >= max_retries:
        log.warning("CRAG routing: docs irrelevant but reached max retries (%d) -> generate (safe refusal)", retries)
        return "generate"

    log.info("CRAG routing: docs irrelevant (retries=%d < max=%d) -> rewrite_query", retries, max_retries)
    return "rewrite_query"


def decide_generation_outcome(state: CRAGState) -> str:
    """Routing sau khi grade generation:
    - Nếu is_grounded == True -> END
    - Nếu chưa grounded nhưng đã chạm max generation retries -> END (tránh loop)
    - Nếu chưa grounded và còn budget -> refine_generation
    """
    is_grounded = state.get("is_grounded", True)
    retries = state.get("retry_generation_count", 0)
    max_retries = getattr(settings, "crag_max_generation_retries", 1)

    if is_grounded:
        log.info("CRAG routing: generation is grounded -> end")
        return "end"

    if retries >= max_retries:
        log.warning("CRAG routing: ungrounded but reached max refine retries (%d) -> end", retries)
        return "end"

    log.info("CRAG routing: ungrounded (retries=%d < max=%d) -> refine_generation", retries, max_retries)
    return "refine_generation"


def create_crag_graph(context: dict[str, Any] | None = None, checkpointer: Any = None):
    """Xây dựng và compile StateGraph cho Corrective RAG + Self-RAG."""
    ctx = context or {}

    workflow = StateGraph(CRAGState)

    # Bind context vào từng node
    workflow.add_node("retrieve", functools.partial(retrieve_node, context=ctx))
    workflow.add_node("grade_documents", functools.partial(grade_documents_node, context=ctx))
    workflow.add_node("rewrite_query", functools.partial(rewrite_query_node, context=ctx))
    workflow.add_node("generate", functools.partial(generate_node, context=ctx))
    workflow.add_node("grade_generation", functools.partial(grade_generation_node, context=ctx))
    workflow.add_node("refine_generation", functools.partial(refine_generation_node, context=ctx))

    # Cạnh bắt đầu
    workflow.add_edge(START, "retrieve")
    workflow.add_edge("retrieve", "grade_documents")

    # Rẽ nhánh sau khi kiểm tra tài liệu
    workflow.add_conditional_edges(
        "grade_documents",
        decide_to_generate,
        {
            "generate": "generate",
            "rewrite_query": "rewrite_query",
        },
    )

    # Sau khi viết lại query -> quay lại retrieve
    workflow.add_edge("rewrite_query", "retrieve")

    # Sau khi generate -> chuyển sang grade generation
    workflow.add_edge("generate", "grade_generation")

    # Rẽ nhánh sau khi kiểm tra ảo giác
    workflow.add_conditional_edges(
        "grade_generation",
        decide_generation_outcome,
        {
            "refine_generation": "refine_generation",
            "end": END,
        },
    )

    # Sau khi refine -> kiểm tra lại
    workflow.add_edge("refine_generation", "grade_generation")

    return workflow.compile(checkpointer=checkpointer)

