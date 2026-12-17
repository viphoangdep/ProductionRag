"""Thẩm định tính Groundedness (chống ảo giác) và đối soát trích dẫn (citations).

Hỗ trợ structured output chuẩn của LangChain (with_structured_output) kết hợp fallback heuristic.
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any

from pydantic import BaseModel, Field

from app.core.prompts import GROUNDING_VERIFY_PROMPT
from app.core.interfaces import BaseGroundingVerifier

log = logging.getLogger("ai-service")

# Regex bắt token trích dẫn dạng [chunk_id], [c1, c2], hoặc [id_123]
_CITATION_PATTERN = re.compile(r"\[([a-zA-Z0-9_\-,\s]+)\]")

# Mẫu câu từ chối an toàn khi tài liệu không có thông tin
_REFUSAL_PATTERN = re.compile(
    r"(không (có|chứa|tìm thấy)|chưa có|không đủ|does not contain|cannot find|not mentioned|"
    r"tài liệu (không|chưa)|không đề cập)\b",
    re.IGNORECASE,
)


class GroundingEvalResult(BaseModel):
    """Pydantic schema cho kết quả thẩm định chống ảo giác theo chuẩn LangChain structured output."""

    is_grounded: bool = Field(
        default=True,
        description="Whether every statement in the answer is directly supported by the context.",
    )
    grounding_score: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Confidence score between 0.0 and 1.0 regarding factual faithfulness.",
    )
    unsupported_claims: list[str] = Field(
        default_factory=list,
        description="List of statements or claims in the answer not supported by the context.",
    )
    cited_chunk_ids: list[str] = Field(
        default_factory=list,
        description="List of valid chunk_ids cited in the answer.",
    )


def _citation_chunk_id(c: Any) -> str | None:
    """Lấy chunk_id từ citation dù là dict hay Pydantic model."""
    if hasattr(c, "chunk_id"):
        return c.chunk_id
    if isinstance(c, dict):
        return c.get("chunk_id")
    return None


def _citation_as_dict(c: Any) -> dict[str, Any]:
    """Chuyển citation về dạng dict an toàn."""
    if hasattr(c, "model_dump"):
        return c.model_dump()
    if isinstance(c, dict):
        return dict(c)
    return getattr(c, "__dict__", {})


def resolve_chunk_ids(
    raw_ids: list[str],
    citations: list[Any] | None = None,
    valid_chunk_ids: set[str] | None = None,
) -> list[str]:
    """Map bất kỳ alias nào như 'CTX 1', 'CTX_2', 'ctx1' về đúng chunk_id gốc trong citations."""
    ctx_map: dict[str, str] = {}
    valid_ids: set[str] = set(valid_chunk_ids) if valid_chunk_ids else set()
    if citations:
        for idx, c in enumerate(citations, 1):
            cid = _citation_chunk_id(c)
            if cid:
                valid_ids.add(cid)
                ctx_map[f"ctx {idx}"] = cid
                ctx_map[f"ctx_{idx}"] = cid
                ctx_map[f"ctx{idx}"] = cid

    resolved = set()
    for raw in raw_ids:
        raw_clean = str(raw).strip()
        raw_lower = raw_clean.lower()
        if raw_lower in ctx_map:
            target_id = ctx_map[raw_lower]
            if not valid_ids or target_id in valid_ids:
                resolved.add(target_id)
        elif valid_ids:
            if raw_clean in valid_ids:
                resolved.add(raw_clean)
        elif len(raw_clean) >= 2 and not raw_clean.isdigit():
            resolved.add(raw_clean)
    return sorted(resolved)


def extract_cited_chunk_ids(
    answer: str,
    valid_chunk_ids: set[str] | None = None,
    citations: list[Any] | None = None,
) -> list[str]:
    """Trích xuất danh sách chunk_id được trích dẫn trong văn bản, hỗ trợ cả alias [CTX 1]."""
    raw_found = []
    for m in _CITATION_PATTERN.finditer(answer):
        raw = m.group(1).strip()
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        raw_found.extend(parts)

    return resolve_chunk_ids(raw_found, citations=citations, valid_chunk_ids=valid_chunk_ids)


def is_grounded_refusal(answer: str) -> bool:
    """Kiểm tra xem câu trả lời có phải là từ chối hợp lệ do tài liệu không có dữ liệu."""
    a = answer.strip()
    return bool(_REFUSAL_PATTERN.search(a)) and len(a) < 300


def parse_grounding_json(raw_text: str) -> dict[str, Any] | None:
    """Trích xuất và parse JSON fallback an toàn từ phản hồi text của LLM."""
    text = raw_text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if m:
        text = m.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]

    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    return None


class GroundingVerifier(BaseGroundingVerifier):
    """Bộ thẩm định mức độ trung thực của câu trả lời so với tài liệu ngữ cảnh."""

    def __init__(self, weak_model: Any = None, enable_eval: bool = True, threshold: float = 0.7):
        self.weak_model = weak_model
        self.enable_eval = enable_eval
        self.threshold = threshold

    def _eval_with_model(self, prompt: str) -> GroundingEvalResult | None:
        """Đánh giá trung thực qua model: ưu tiên LangChain with_structured_output."""
        if not self.weak_model:
            return None

        # 1. Thử dùng LangChain native with_structured_output nếu model hỗ trợ
        if hasattr(self.weak_model, "with_structured_output"):
            try:
                structured_llm = self.weak_model.with_structured_output(GroundingEvalResult)
                res = structured_llm.invoke(prompt)
                if isinstance(res, GroundingEvalResult):
                    return res
                if isinstance(res, dict):
                    return GroundingEvalResult(**res)
            except Exception as e:
                log.debug("with_structured_output fallback to text invoke: %s", e)

        # 2. Fallback sang text invoke + parse JSON
        try:
            res = self.weak_model.invoke(prompt)
            content = getattr(res, "content", str(res))
            parsed = parse_grounding_json(content)
            if parsed:
                return GroundingEvalResult(
                    is_grounded=bool(parsed.get("is_grounded", True)),
                    grounding_score=float(parsed.get("grounding_score", 1.0)),
                    unsupported_claims=list(parsed.get("unsupported_claims", [])),
                    cited_chunk_ids=list(parsed.get("cited_chunk_ids", [])),
                )
        except Exception as e:
            log.warning("grounding eval via model failed: %s, falling back to heuristics", e)

        return None

    def verify(
        self,
        answer: str,
        context_text: str,
        citations: list[dict],
        is_simple_query: bool = False,
    ) -> dict[str, Any]:
        """Thẩm định câu trả lời, đối soát trích dẫn và tính điểm tin cậy."""
        # 1. Tập hợp các chunk_id hợp lệ từ retrieval
        available_ids = set()
        for c in citations:
            cid = _citation_chunk_id(c)
            if cid:
                available_ids.add(cid)

        cited_ids = extract_cited_chunk_ids(answer, available_ids if available_ids else None, citations=citations)

        # 2. Cập nhật cờ is_cited cho từng citation
        aligned_citations = []
        for c in citations:
            c_copy = _citation_as_dict(c)
            cid = c_copy.get("chunk_id")
            c_copy["is_cited"] = cid in cited_ids if cid else False
            aligned_citations.append(c_copy)

        # 3. Với câu hỏi chào hỏi/xã giao đơn giản
        if is_simple_query:
            return {
                "is_grounded": True,
                "grounding_score": 1.0,
                "cited_chunk_ids": [],
                "unsupported_claims": [],
                "citations": aligned_citations,
            }

        # 4. Với trường hợp model chủ động từ chối vì không có tài liệu
        if is_grounded_refusal(answer):
            return {
                "is_grounded": True,
                "grounding_score": 1.0,
                "cited_chunk_ids": cited_ids,
                "unsupported_claims": [],
                "citations": aligned_citations,
            }

        # 5. Nếu không có context tài liệu nhưng model trả lời khẳng định dài -> nghi ngờ hallucination
        if not context_text.strip() or not citations:
            return {
                "is_grounded": False,
                "grounding_score": 0.0,
                "cited_chunk_ids": [],
                "unsupported_claims": ["No context documents provided but the answer asserts facts"],
                "citations": aligned_citations,
            }

        # 6. LLM-as-a-judge (nếu bật và có weak_model)
        if self.enable_eval and self.weak_model is not None:
            ctx_snippet = context_text[:3000]
            prompt = GROUNDING_VERIFY_PROMPT.format(context=ctx_snippet, answer=answer)
            eval_result = self._eval_with_model(prompt)
            if eval_result:
                is_grounded = eval_result.is_grounded and (eval_result.grounding_score >= self.threshold)
                eval_cited_resolved = resolve_chunk_ids(eval_result.cited_chunk_ids, citations=citations)
                final_cited = cited_ids or eval_cited_resolved
                return {
                    "is_grounded": is_grounded,
                    "grounding_score": eval_result.grounding_score,
                    "cited_chunk_ids": final_cited,
                    "unsupported_claims": eval_result.unsupported_claims,
                    "citations": aligned_citations,
                }

        # 7. Heuristic fallback khi không dùng LLM judge
        if cited_ids:
            score = min(1.0, 0.7 + 0.1 * len(cited_ids))
            is_grounded = True
            unsupported = []
        else:
            score = 0.5
            is_grounded = score >= self.threshold
            unsupported = ["Answer lacks inline citation [chunk_id] supporting the claims"]

        return {
            "is_grounded": is_grounded,
            "grounding_score": score,
            "cited_chunk_ids": cited_ids,
            "unsupported_claims": unsupported,
            "citations": aligned_citations,
        }
