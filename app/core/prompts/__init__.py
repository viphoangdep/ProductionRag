"""Prompts nạp từ file .md cùng thư mục (đọc 1 lần lúc import, cache vào RAM).

Mỗi hằng số tương ứng 1 file `<tên_thường>.md`; nội dung giữ nguyên
để các prompt dùng `.format()` hoạt động như trước.
"""
from __future__ import annotations

from pathlib import Path

_DIR = Path(__file__).parent


def _load(name: str) -> str:
    return (_DIR / f"{name}.md").read_text(encoding="utf-8").rstrip("\n")


SYSTEM_PROMPT = _load("system_prompt")
SIMPLE_PROMPT = _load("simple_prompt")
ROUTER_INTENT_PROMPT = _load("router_intent_prompt")
HYDE_PROMPT = _load("hyde_prompt")
TOPIC_RELATION_PROMPT = _load("topic_relation_prompt")
SUMMARIZE_MESSAGES_PROMPT = _load("summarize_messages_prompt")
REWRITE_QUERY_WITH_SUMMARY_PROMPT = _load("rewrite_query_with_summary_prompt")
QUERY_CONTEXTUALIZE_PROMPT = _load("query_contextualize_prompt")
GROUNDING_VERIFY_PROMPT = _load("grounding_verify_prompt")
DOC_GRADER_PROMPT = _load("doc_grader_prompt")
CRAG_REWRITE_PROMPT = _load("crag_rewrite_prompt")
SELF_REFINE_PROMPT = _load("self_refine_prompt")

__all__ = [
    "SYSTEM_PROMPT",
    "SIMPLE_PROMPT",
    "ROUTER_INTENT_PROMPT",
    "HYDE_PROMPT",
    "TOPIC_RELATION_PROMPT",
    "SUMMARIZE_MESSAGES_PROMPT",
    "REWRITE_QUERY_WITH_SUMMARY_PROMPT",
    "QUERY_CONTEXTUALIZE_PROMPT",
    "GROUNDING_VERIFY_PROMPT",
    "DOC_GRADER_PROMPT",
    "CRAG_REWRITE_PROMPT",
    "SELF_REFINE_PROMPT",
]
