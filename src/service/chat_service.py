"""ChatService: Enterprise orchestrator for RAG conversations with LangChain & LangGraph.

Standardized into clean, cohesive phases:
1. Safety & Guardrails (Prompt injection check)
2. History Contextualization (Standalone query rewriting via ConversationAnalyzer)
3. Agent / Graph Runtime Execution (LangGraph CRAG or ReAct Agent)
4. Grounding & Hallucination Verification (GroundingVerifier)
5. Session Persistence & Response Packaging (ChatQueryResponse)
"""
from __future__ import annotations

import logging
import time
import uuid
from typing import Any

from langgraph.errors import GraphRecursionError
from langsmith import traceable

from config.prompts import HYDE_PROMPT
from config.settings import settings
from core.exception.errors import AppError, ErrorCode
from core.grounding.verifier import GroundingVerifier
from core.router import is_simple
from core.security import ToolBudget, check_prompt_injection
from core.session.analyzer import ConversationAnalyzer
from core.session.session_manager import SessionManager
from langchain_core.chat_history import BaseChatMessageHistory
from model.req.chat_req import ChatQueryRequest
from model.res.chat_res import ChatQueryResponse
from util.string_util import dedupe_paraphrases, normalize_ws

log = logging.getLogger("ai-service")


def _extract_message_text(msg: Any) -> str:
    """Extract text content from a message (string, dict, or content-block list)."""
    if isinstance(msg, dict):
        content = msg.get("content", "")
    else:
        content = getattr(msg, "content", msg)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return str(content)


def _extract_tool_artifact(messages: list[Any]) -> dict[str, Any]:
    """Retrieve artifact dict from the most recent search_documents tool call."""
    for m in reversed(messages):
        if getattr(m, "name", "") == "search_documents" and getattr(m, "artifact", None):
            return m.artifact
    return {}


def _extract_tool_context(messages: list[Any]) -> str:
    """Retrieve raw context text from the search_documents tool call."""
    for m in reversed(messages):
        if getattr(m, "name", "") == "search_documents":
            return _extract_message_text(m)
    return ""


def _parse_agent_result(result: dict[str, Any]) -> tuple[str, dict[str, Any], list[Any], str]:
    """Extract normalized output attributes (raw_answer, artifact, citations, tool_ctx) from agent result."""
    messages = result.get("messages", [])
    raw_answer = result.get("raw_answer") or (_extract_message_text(messages[-1]) if messages else "")
    artifact = result.get("artifact") or _extract_tool_artifact(messages)
    raw_citations = artifact.get("citations") or result.get("citations", [])
    tool_ctx = result.get("context_text") or _extract_tool_context(messages)
    return raw_answer, artifact, raw_citations, tool_ctx


def _resolve_grounding(
    result: dict[str, Any],
    verifier: GroundingVerifier,
    answer: str,
    tool_ctx: str,
    raw_citations: list[dict[str, Any]],
    query_norm: str,
) -> dict[str, Any]:
    """Resolve grounding evaluation from either LangGraph node output or standalone GroundingVerifier."""
    if "is_grounded" in result and result.get("grounding_score") is not None:
        return {
            "is_grounded": result["is_grounded"],
            "grounding_score": result.get("grounding_score", 1.0),
            "unsupported_claims": result.get("unsupported_claims", []),
            "cited_chunk_ids": result.get("cited_chunk_ids", []),
            "citations": result.get("citations", raw_citations),
        }

    has_rag_evidence = bool(tool_ctx.strip() or raw_citations)
    is_non_rag = is_simple(query_norm) or not has_rag_evidence

    return verifier.verify(
        answer=answer,
        context_text=tool_ctx,
        citations=raw_citations,
        is_simple_query=is_non_rag,
    )


class ChatService:
    """Enterprise RAG chat service coordinating LangChain and LangGraph workflows."""

    def __init__(
        self,
        agent: Any,
        agent_context: dict[str, Any],
        weak_model: Any,
        session_manager: BaseChatMessageHistory | SessionManager | None = None,
        grounding_verifier: GroundingVerifier | None = None,
        conversation_analyzer: ConversationAnalyzer | None = None,
        n_paraphrases: int = 3,
    ):
        self.agent = agent
        self.ctx = agent_context
        self.weak_model = weak_model
        self.session_manager = session_manager or SessionManager()
        self.grounding_verifier = grounding_verifier or GroundingVerifier(weak_model=weak_model)
        self.analyzer = conversation_analyzer or ConversationAnalyzer(weak_model=weak_model)
        self.n_paraphrases = n_paraphrases

    # --- Session Management ---

    def reset_session(self, session_id: str, user_id: str = "default_user") -> bool:
        """Clear conversation history for a given session."""
        return self.session_manager.reset_session(session_id, user_id=user_id)

    def list_user_sessions(self, user_id: str = "default_user") -> list[dict[str, Any]]:
        """List active sessions for a user."""
        return self.session_manager.list_user_sessions(user_id=user_id)

    def get_session_history(self, session_id: str, user_id: str = "default_user") -> list[dict[str, Any]]:
        """Retrieve conversation history for a session."""
        return self.session_manager.get_history(session_id, user_id=user_id)

    def paraphrase(self, query_norm: str) -> list[str]:
        """HyDE expansion: generate N diverse search queries from original question."""
        prompt = HYDE_PROMPT.format(n=self.n_paraphrases, question=query_norm)
        raw = self.weak_model.invoke(prompt).content
        out = dedupe_paraphrases(raw.splitlines(), query_norm, self.n_paraphrases)
        log.info("hyde n=%d", len(out))
        return out

    def contextualize_query(self, session_id: str, query_norm: str, user_id: str = "default_user") -> str:
        """Rewrite user question into a standalone query using recent multi-turn context."""
        if not session_id:
            return query_norm
        recent_4_text = self.session_manager.get_recent_messages_text(session_id, n=4, user_id=user_id)
        _, _, final_query = self.analyzer.analyze_and_rewrite(query_norm, recent_4_text)
        return final_query

    # --- Agent Invocation ---

    def _invoke_agent(
        self,
        payload: dict[str, Any],
        ctx: dict[str, Any],
        config: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Invoke agent/graph passing context and config, with clean fallback for legacy test mocks."""
        try:
            return self.agent.invoke(payload, context=ctx, config=config)
        except TypeError:
            return self.agent.invoke(payload, context=ctx)

    # --- Main Execution Pipeline ---

    @traceable(name="ChatService.query")
    def query(self, body: ChatQueryRequest) -> ChatQueryResponse:
        """Execute end-to-end RAG chat turn."""
        t0 = time.perf_counter()
        user_id = getattr(body, "user_id", None) or "default_user"
        session_id = body.session_id or str(uuid.uuid4())

        if body.clear_history:
            self.reset_session(session_id, user_id=user_id)

        query_norm = normalize_ws(body.query)

        # 1. Guardrails: Prompt injection check
        if getattr(settings, "enable_injection_guard", True):
            check_prompt_injection(query_norm)

        # 2. Contextualization: Multi-turn history analysis & rewrite
        recent_4_text = self.session_manager.get_recent_messages_text(session_id, n=4, user_id=user_id)
        is_continue, context_summary, rewritten_query = self.analyzer.analyze_and_rewrite(
            query_norm, recent_4_text
        )

        if is_continue:
            standalone_query = rewritten_query
            input_query = standalone_query
            log.info(
                "topic=CONTINUE session=%s summary='%.60s' rewrite='%.60s' -> '%.60s'",
                session_id,
                context_summary,
                query_norm,
                standalone_query,
            )
        else:
            standalone_query = None
            input_query = body.query
            log.info("topic=NEW_TOPIC session=%s q=%.60s -> direct input", session_id, query_norm)

        # 3. Agent Execution (LangGraph StateGraph / ReAct)
        ctx = {
            **self.ctx,
            "role": body.role,
            "search_cache": {},
            "paraphrase": self.paraphrase,
            "session_id": session_id,
            "standalone_query": standalone_query,
            "tool_budget": ToolBudget(max_calls=getattr(settings, "tool_call_budget", 3)),
        }
        ctx.setdefault("cfg", {})
        agent_config = {"configurable": {"thread_id": session_id}}

        try:
            result = self._invoke_agent(
                {"messages": [{"role": "user", "content": input_query}]},
                ctx=ctx,
                config=agent_config,
            )
        except GraphRecursionError:
            log.warning("chat recursion-limit session=%s role=%s q=%.100s", session_id, body.role, query_norm)
            raise AppError(ErrorCode.AGENT_TIMEOUT, "Search took too many rounds, please ask a more specific question")
        except Exception:
            log.exception("chat agent failed session=%s role=%s q=%.100s", session_id, body.role, query_norm)
            raise AppError(ErrorCode.AGENT_FAILED, "Agent failed to answer, please try again")

        # 4. Result Parsing & Grounding Verification
        raw_answer, artifact, raw_citations, tool_ctx = _parse_agent_result(result)
        grounding_res = _resolve_grounding(
            result=result,
            verifier=self.grounding_verifier,
            answer=raw_answer,
            tool_ctx=tool_ctx,
            raw_citations=raw_citations,
            query_norm=query_norm,
        )

        # 5. Session Turn Recording & Response Packaging
        self.session_manager.record_turn(session_id, body.query, raw_answer, user_id=user_id)

        log.info(
            "chat out session=%s user=%s %.0fms citations=%d grounded=%s score=%s",
            session_id,
            user_id,
            (time.perf_counter() - t0) * 1000,
            len(grounding_res["citations"]),
            grounding_res["is_grounded"],
            grounding_res["grounding_score"],
        )

        return ChatQueryResponse(
            session_id=session_id,
            user_id=user_id,
            answer=raw_answer,
            query_norm=query_norm,
            standalone_query=standalone_query,
            is_new_topic=not is_continue,
            is_grounded=grounding_res["is_grounded"],
            grounding_score=grounding_res["grounding_score"],
            cited_chunk_ids=grounding_res["cited_chunk_ids"],
            unsupported_claims=grounding_res["unsupported_claims"],
            paraphrases=artifact.get("paraphrases", []),
            citations=grounding_res["citations"],
        )
