"""Bộ phân tích chủ đề hội thoại dựa trên LangChain LCEL: kiểm tra liên quan và rewrite query."""
from __future__ import annotations

import logging
import re
from typing import Any

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

from app.core.prompts import (
    QUERY_CONTEXTUALIZE_PROMPT,
    REWRITE_QUERY_WITH_SUMMARY_PROMPT,
    SUMMARIZE_MESSAGES_PROMPT,
    TOPIC_RELATION_PROMPT,
)
from app.core.router import is_simple

log = logging.getLogger("ai-service")

# Regex nhận diện các từ chỉ quan hệ/tham chiếu ngữ cảnh trước khi không có model
_COREFERENCE_PATTERN = re.compile(
    r"\b(nó|cái này|cái đó|chúng|tính năng này|chế độ này|thứ hai|thứ ba|ở đâu|"
    r"bao nhiêu|tại sao|vậy còn|thế còn|cho tôi biết thêm|so sánh|trên máy đó)\b",
    re.IGNORECASE,
)


def _extract_text(res: Any) -> str:
    """Helper trích xuất nội dung văn bản từ kết quả invoke của model."""
    if hasattr(res, "content"):
        content = res.content
    elif isinstance(res, dict):
        content = res.get("content", "")
    else:
        content = str(res)
    return content.strip() if isinstance(content, str) else str(content).strip()


class ConversationAnalyzer:
    """Phân tích xem câu hỏi người dùng có cần context của các câu hội thoại trước không,

    sử dụng LangChain LCEL và prompts chuẩn.
    """

    def __init__(self, weak_model: Any = None):
        self.weak_model = weak_model

    def build_contextualize_chain(self):
        """Khởi tạo LCEL chain chuẩn của LangChain để viết lại câu hỏi thành standalone query.

        Tương đương với pattern create_history_aware_retriever của LangChain.
        """
        if self.weak_model is None:
            return None
        prompt = PromptTemplate.from_template(QUERY_CONTEXTUALIZE_PROMPT)
        return prompt | self.weak_model | StrOutputParser()

    def needs_context(self, question: str, recent_messages_text: str) -> bool:
        """Đánh giá xem câu hỏi có CẦN context của các câu hội thoại trước để hiểu hay không.

        - True: Cần context -> CONTINUE (tiếp nối, cần rewrite).
        - False: Không cần context -> NEW_TOPIC (độc lập, input vào hệ thống luôn).
        """
        if not recent_messages_text.strip():
            return False
        if is_simple(question):
            return False

        if self.weak_model is None:
            return bool(_COREFERENCE_PATTERN.search(question))

        prompt = TOPIC_RELATION_PROMPT.format(
            recent_messages=recent_messages_text, question=question
        )
        try:
            res = self.weak_model.invoke(prompt)
            content = _extract_text(res).upper()
            if "CONTINUE" in content or "RELATED" in content:
                return True
            if "NEW_TOPIC" in content or "NEW" in content:
                return False
        except Exception as e:
            log.warning("context requirement check failed: %s, falling back to heuristic", e)

        return bool(_COREFERENCE_PATTERN.search(question))

    def is_related(self, question: str, recent_messages_text: str) -> bool:
        """Alias cho needs_context."""
        return self.needs_context(question, recent_messages_text)

    def summarize_recent_messages(self, recent_messages_text: str) -> str:
        """Tóm tắt các message gần nhất (ngữ cảnh, thiết bị, thông số đã nói)."""
        if not recent_messages_text.strip():
            return ""
        if self.weak_model is None:
            return recent_messages_text[:300]

        prompt = SUMMARIZE_MESSAGES_PROMPT.format(recent_messages=recent_messages_text)
        try:
            res = self.weak_model.invoke(prompt)
            summary = _extract_text(res)
            return summary or recent_messages_text[:300]
        except Exception as e:
            log.warning("summarize recent messages failed: %s", e)
            return recent_messages_text[:300]

    def rewrite_query_with_summary(self, question: str, summary: str) -> str:
        """Nhét bản tóm tắt vào prompt và viết lại câu hỏi thành standalone search query."""
        if not summary.strip() or self.weak_model is None:
            return question

        prompt = REWRITE_QUERY_WITH_SUMMARY_PROMPT.format(summary=summary, question=question)
        try:
            res = self.weak_model.invoke(prompt)
            raw = _extract_text(res)
            rewritten = raw.splitlines()[0].strip() if raw else question
            if rewritten and len(rewritten) >= 3:
                return rewritten
        except Exception as e:
            log.warning("rewrite query with summary failed: %s", e)

        return question

    def analyze_and_rewrite(
        self, question: str, recent_messages_text: str
    ) -> tuple[bool, str | None, str]:
        """Quy trình chuẩn hóa phân tích & viết lại câu hỏi:

        1. Đánh giá xem câu hỏi có CẦN context của các câu hội thoại trước không.
        2. Nếu CÓ CẦN (is_continue=True):
           - Tóm tắt hội thoại trước và viết lại câu hỏi thành standalone query.
        3. Nếu KHÔNG CẦN (is_continue=False / NEW_TOPIC):
           - Coi là new topic, input câu hỏi gốc vào hệ thống luôn.

        Returns:
            is_continue (bool): True nếu cần context (tiếp nối), False nếu không cần.
            summary (str | None): Tóm tắt các message trước nếu cần context, None nếu new topic.
            final_query (str): Query sau khi rewrite nếu cần context, hoặc query gốc nếu new topic.
        """
        if not recent_messages_text.strip():
            return False, None, question

        needed = self.needs_context(question, recent_messages_text)
        if not needed:
            return False, None, question

        summary = self.summarize_recent_messages(recent_messages_text)
        rewritten = self.rewrite_query_with_summary(question, summary)
        return True, summary, rewritten
