"""Factory agent (langgraph) + runtime context cho tool."""
from __future__ import annotations

from typing import Any

from langchain.agents import create_agent as _create

from app.core.prompts import SYSTEM_PROMPT
from app.core.config import settings
from app.core.langgraph.agent_engine import CRAGAgentEngine
from app.core.langgraph.graph import create_crag_graph
from app.core.router import dynamic_router
from app.core.langgraph.tools.errors import handle_tool_errors
from app.core.langgraph.tools.search_documents import search_documents


def create_agent(weak_model: Any, checkpointer: Any = None):
    """Agent dùng model tier 1 + tool search; router middleware chọn model theo câu hỏi (ReAct)."""
    return _create(
        model=weak_model,
        tools=[search_documents],
        middleware=[dynamic_router, handle_tool_errors],
        system_prompt=SYSTEM_PROMPT,
        checkpointer=checkpointer,
    )


def create_crag_agent(context: dict[str, Any] | None = None, checkpointer: Any = None):
    """Agent dùng kiến trúc LangGraph StateGraph (Self-Correction CRAG)."""
    graph = create_crag_graph(context=context, checkpointer=checkpointer)
    return CRAGAgentEngine(graph=graph, context=context)


def create_agent_engine(
    weak_model=None,
    checkpointer=None,
    context=None,
    engine: str | None = None,
):
    """Factory thống nhất chọn engine: 'react' hoặc 'stategraph'."""
    selected_engine = (engine or getattr(settings, "agent_engine", "react")).lower()
    if selected_engine == "stategraph":
        return create_crag_agent(context=context, checkpointer=checkpointer)
    return create_agent(weak_model=weak_model, checkpointer=checkpointer)


def create_agent_context(
    *,
    retriever,
    reranker,
    assets,
    sections,
    weak_model,
    strong_model,
    router=None,
    **kwargs,
):
    """Context runtime cho tool: adapter + model + tham số pipeline."""
    return {
        "retriever": retriever,
        "reranker": reranker,
        "assets": assets,
        "sections": sections,
        "weak_model": weak_model,
        "strong_model": strong_model,
        "router": router,
        "weak_name": settings.llm_lv1,
        "strong_name": settings.llm_lv2,
        "cfg": {
            "hyde_k": settings.hyde_k,
            "direct_k": settings.direct_k,
            "evidence_top1_thr": settings.evidence_top1_thr,
            "evidence_mean_thr": settings.evidence_mean_thr,
            "fused_k": settings.fused_k,
            "rrf_k": settings.rrf_k,
            "top_parents": settings.top_parents,
            "max_child": settings.max_child_per_parent,
            "top_n": settings.top_n,
            "max_table_rows": settings.max_table_rows,
        },
    }
