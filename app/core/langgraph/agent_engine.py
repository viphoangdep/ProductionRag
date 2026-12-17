"""Agent Engine wrapper for LangGraph CRAG StateGraph, providing drop-in compatibility with ChatService."""
from __future__ import annotations

import logging
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.core.langgraph.graph import create_crag_graph

log = logging.getLogger("crag-agent")


class CRAGAgentEngine:
    """Wrapper biến CRAG StateGraph thành một agent có interface tương thích ChatService."""

    def __init__(self, graph: Any, context: dict[str, Any] | None = None):
        self.graph = graph
        self.context = context or {}

    def invoke(
        self,
        payload: dict[str, Any],
        context: dict[str, Any] | None = None,
        config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Thực thi StateGraph và trả về cấu trúc tương thích với ChatService."""
        ctx = {**self.context, **(context or {})}

        # 1. Trích xuất câu hỏi từ payload messages
        messages = payload.get("messages", [])
        if messages:
            last_msg = messages[-1]
            if isinstance(last_msg, dict):
                query = last_msg.get("content", "")
            else:
                query = getattr(last_msg, "content", str(last_msg))
        else:
            query = payload.get("query", "")

        standalone_query = ctx.get("standalone_query")
        search_query = standalone_query or query

        initial_state = {
            "query": query,
            "standalone_query": standalone_query,
            "search_query": search_query,
            "retry_retrieval_count": 0,
            "retry_generation_count": 0,
            "messages": [HumanMessage(content=query)],
        }

        # 2. Truyền runtime_context vào config để các node truy xuất
        cfg = dict(config or {})
        configurable = dict(cfg.get("configurable", {}))
        configurable["runtime_context"] = ctx
        cfg["configurable"] = configurable

        # 3. Thực thi đồ thị trạng thái
        final_state = self.graph.invoke(initial_state, config=cfg)

        raw_answer = final_state.get("raw_answer", "")
        artifact = final_state.get("artifact", {})
        context_text = final_state.get("context_text", "")

        # 4. Tạo chuỗi messages tương thích cho ChatService
        # Cung cấp ToolMessage với name="search_documents" để _extract_tool_artifact và _extract_tool_context hoạt động chuẩn xác
        tool_msg = ToolMessage(
            content=context_text,
            name="search_documents",
            artifact=artifact,
            tool_call_id="call_crag_retrieval",
        )
        ai_msg = AIMessage(content=raw_answer)

        out_messages = [HumanMessage(content=query), tool_msg, ai_msg]

        return {
            "messages": out_messages,
            "raw_answer": raw_answer,
            "artifact": artifact,
            "context_text": context_text,
            "citations": final_state.get("citations", []),
            "retrieved_chunk_ids": final_state.get("retrieved_chunk_ids", []),
            "is_grounded": final_state.get("is_grounded", True),
            "grounding_score": final_state.get("grounding_score", 1.0),
            "unsupported_claims": final_state.get("unsupported_claims", []),
            "cited_chunk_ids": final_state.get("cited_chunk_ids", []),
        }

