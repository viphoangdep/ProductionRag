"""Các nodes thực thi trong CRAG StateGraph."""
from __future__ import annotations

import json
import logging
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from app.core.prompts import (
    CRAG_REWRITE_PROMPT,
    DOC_GRADER_PROMPT,
    SELF_REFINE_PROMPT,
    SYSTEM_PROMPT,
)
from app.core.config import settings
from app.schemas.graph import CRAGState
from app.services.rag.pipeline import RAGPipeline
from app.utils.string_util import normalize_ws

log = logging.getLogger("crag-nodes")


def _get_cid(c: Any) -> str | None:
    if hasattr(c, "chunk_id"):
        return c.chunk_id
    if isinstance(c, dict):
        return c.get("chunk_id")
    return None


def _resolve_ctx(config: Any, context: dict[str, Any] | None) -> dict[str, Any]:
    """Trích xuất runtime context từ LangGraph RunnableConfig hoặc fallback sang context."""
    if isinstance(config, dict):
        cfg_ctx = config.get("configurable", {}).get("runtime_context")
        if isinstance(cfg_ctx, dict):
            return cfg_ctx
    return context or {}


def retrieve_node(state: CRAGState, config: RunnableConfig = None, context: dict[str, Any] | None = None) -> dict[str, Any]:
    """Node 1: Thực thi tìm kiếm tài liệu qua RAGPipeline."""
    ctx = _resolve_ctx(config, context)
    pipeline = ctx.get("pipeline", RAGPipeline)
    rag_ctx = ctx.get("rag_context", ctx)

    search_query = state.get("search_query") or state.get("query") or ""
    log.info("CRAG [retrieve_node] executing search for: '%.60s'", search_query)

    try:
        context_text, artifact = pipeline.execute(
            query=search_query,
            section=None,
            metadata=None,
            ctx=rag_ctx,
        )
    except Exception as e:
        log.exception("CRAG [retrieve_node] failed: %s", e)
        context_text, artifact = "", {"citations": [], "stage1_top1": 0.0}

    citations = artifact.get("citations", [])
    retrieved_chunk_ids = [_get_cid(c) for c in citations if _get_cid(c)]

    return {
        "context_text": context_text,
        "artifact": artifact,
        "citations": citations,
        "retrieved_chunk_ids": retrieved_chunk_ids,
    }


def grade_documents_node(state: CRAGState, config: RunnableConfig = None, context: dict[str, Any] | None = None) -> dict[str, Any]:
    """Node 2: Đánh giá độ phù hợp của tài liệu (CRAG Document Grading)."""
    ctx = _resolve_ctx(config, context)
    context_text = state.get("context_text", "").strip()
    citations = state.get("citations", [])
    artifact = state.get("artifact", {})
    query = state.get("search_query") or state.get("query") or ""

    # Trường hợp 1: Không tìm thấy tài liệu nào
    if not context_text or not citations:
        log.info("CRAG [grade_documents] No documents found -> irrelevant")
        return {"documents_graded_relevant": False}

    # Trường hợp 2: Fast-gating dựa trên điểm Reranker
    top_score = float(artifact.get("stage1_top1", 0.0))
    threshold = getattr(settings, "crag_doc_relevance_threshold", 0.4)

    if top_score >= threshold:
        log.info("CRAG [grade_documents] Fast-path score=%.3f >= thr=%.2f -> relevant", top_score, threshold)
        return {"documents_graded_relevant": True}

    # Trường hợp 3: Điểm thấp hoặc biên nghi ngờ -> dùng weak_model judge nếu có
    weak_model = ctx.get("weak_model")
    if weak_model is not None and top_score > 0.1:
        try:
            doc_sample = context_text[:1500]
            prompt = DOC_GRADER_PROMPT.format(query=query, document=doc_sample)
            res = weak_model.invoke(prompt)
            content = getattr(res, "content", str(res))
            # Parse JSON
            data = json.loads(content)
            is_rel = bool(data.get("is_relevant", False))
            log.info("CRAG [grade_documents] LLM judge: is_relevant=%s", is_rel)
            return {"documents_graded_relevant": is_rel}
        except Exception as e:
            log.warning("CRAG [grade_documents] LLM judge error: %s, fallback to score check", e)

    is_relevant = top_score >= threshold
    log.info("CRAG [grade_documents] final score=%.3f -> %s", top_score, is_relevant)
    return {"documents_graded_relevant": is_relevant}


def rewrite_query_node(state: CRAGState, config: RunnableConfig = None, context: dict[str, Any] | None = None) -> dict[str, Any]:
    """Node 3: Viết lại query để tìm kiếm lại khi tài liệu trước đó không phù hợp."""
    ctx = _resolve_ctx(config, context)
    weak_model = ctx.get("weak_model")
    current_query = state.get("search_query") or state.get("query") or ""
    current_retry = state.get("retry_retrieval_count", 0)

    log.info("CRAG [rewrite_query] rewrite turn=%d for: '%.60s'", current_retry + 1, current_query)

    rewritten_query = current_query
    if weak_model is not None:
        try:
            prompt = CRAG_REWRITE_PROMPT.format(query=current_query)
            res = weak_model.invoke(prompt)
            raw = getattr(res, "content", str(res)).strip()
            if raw:
                rewritten_query = normalize_ws(raw.splitlines()[0])
        except Exception as e:
            log.warning("CRAG [rewrite_query] model invoke failed: %s", e)

    return {
        "search_query": rewritten_query,
        "retry_retrieval_count": current_retry + 1,
    }


def generate_node(state: CRAGState, config: RunnableConfig = None, context: dict[str, Any] | None = None) -> dict[str, Any]:
    """Node 4: Sinh câu trả lời dựa trên context đã được kiểm định."""
    ctx = _resolve_ctx(config, context)
    model = ctx.get("strong_model") or ctx.get("weak_model")
    query = state.get("query") or ""
    context_text = state.get("context_text", "").strip()
    is_relevant = state.get("documents_graded_relevant", True)

    log.info("CRAG [generate_node] generating answer for: '%.60s' (has_ctx=%s, relevant=%s)",
             query, bool(context_text), is_relevant)

    # Prompt format
    user_prompt = (
        f"Reference Context:\n{context_text}\n\n"
        f"Question: {query}\n\n"
        "Answer strictly according to the grounding rules."
    )

    raw_answer = ""
    if model is not None:
        try:
            res = model.invoke([
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=user_prompt),
            ])
            raw_answer = getattr(res, "content", str(res)).strip()
        except Exception as e:
            log.exception("CRAG [generate_node] model invoke failed: %s", e)
            raw_answer = "The system encountered an error while generating the response."
    else:
        raw_answer = "No language model available to generate an answer."

    return {
        "raw_answer": raw_answer,
        "messages": [AIMessage(content=raw_answer)],
    }


def grade_generation_node(state: CRAGState, config: RunnableConfig = None, context: dict[str, Any] | None = None) -> dict[str, Any]:
    """Node 5: Thẩm định câu trả lời chống ảo giác (Self-RAG Hallucination Grading)."""
    ctx = _resolve_ctx(config, context)
    verifier = ctx.get("grounding_verifier")
    raw_answer = state.get("raw_answer", "")
    context_text = state.get("context_text", "")
    citations = state.get("citations", [])

    if verifier is not None:
        try:
            res = verifier.verify(
                answer=raw_answer,
                context_text=context_text,
                citations=citations,
                is_simple_query=False,
            )
            log.info("CRAG [grade_generation] is_grounded=%s score=%.2f unsupported=%s",
                     res.get("is_grounded"), res.get("grounding_score"), res.get("unsupported_claims"))
            return {
                "is_grounded": bool(res.get("is_grounded", True)),
                "grounding_score": float(res.get("grounding_score", 1.0)),
                "unsupported_claims": res.get("unsupported_claims", []),
                "cited_chunk_ids": res.get("cited_chunk_ids", []),
                "citations": res.get("citations", citations),
            }
        except Exception as e:
            log.warning("CRAG [grade_generation] verifier failed: %s", e)

    # Fallback default
    return {
        "is_grounded": True,
        "grounding_score": 1.0,
        "unsupported_claims": [],
        "cited_chunk_ids": [],
    }


def refine_generation_node(state: CRAGState, config: RunnableConfig = None, context: dict[str, Any] | None = None) -> dict[str, Any]:
    """Node 6: Tự sửa câu trả lời khi phát hiện ảo giác (Self-RAG Refinement)."""
    ctx = _resolve_ctx(config, context)
    model = ctx.get("weak_model") or ctx.get("strong_model")
    query = state.get("query", "")
    context_text = state.get("context_text", "")
    raw_answer = state.get("raw_answer", "")
    unsupported_claims = state.get("unsupported_claims", [])
    current_retry = state.get("retry_generation_count", 0)

    log.info("CRAG [refine_generation] turn=%d unsupported=%s", current_retry + 1, unsupported_claims)

    refined_answer = raw_answer
    if model is not None:
        try:
            prompt = SELF_REFINE_PROMPT.format(
                context=context_text[:3500],
                query=query,
                answer=raw_answer,
                unsupported_claims="\n- ".join(unsupported_claims) if unsupported_claims else "None",
            )
            res = model.invoke(prompt)
            refined_answer = getattr(res, "content", str(res)).strip()
        except Exception as e:
            log.warning("CRAG [refine_generation] model refine invoke failed: %s", e)

    return {
        "raw_answer": refined_answer,
        "messages": [AIMessage(content=refined_answer)],
        "retry_generation_count": current_retry + 1,
    }

