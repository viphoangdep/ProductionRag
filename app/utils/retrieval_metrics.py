"""Các chỉ số đánh giá chất lượng truy xuất và xếp hạng (Retrieval & Ranking Evaluation Metrics).

Bao gồm:
- Recall@k: Tỷ lệ tài liệu liên quan được tìm thấy trong top-k.
- Precision@k: Tỷ lệ tài liệu thực sự liên quan trong số top-k tài liệu trả về.
- Hit@k: Cờ nhị phân (1/0) kiểm tra có ít nhất 1 tài liệu liên quan trong top-k không.
- MRR (Mean Reciprocal Rank): Điểm nghịch đảo của thứ hạng tài liệu liên quan đầu tiên.
- nDCG@k (Normalized Discounted Cumulative Gain at k): Đo lường chất lượng xếp hạng có chiết khấu vị trí.
"""
from __future__ import annotations

import math
from typing import Sequence


def recall_at_k(retrieved: Sequence[str], relevant: Sequence[str] | set[str], k: int) -> float | None:
    """Tính Recall@k cho một truy vấn.

    Recall@k = |{retrieved[:k]} ∩ {relevant}| / |{relevant}|

    Args:
        retrieved: Danh sách ID các tài liệu theo thứ tự xếp hạng (rank 1, rank 2, ...).
        relevant: Tập hợp hoặc danh sách ID các tài liệu liên quan kỳ vọng (ground truth).
        k: Số lượng tài liệu top đầu cần xét (k >= 1).

    Returns:
        float trong đoạn [0.0, 1.0], hoặc None nếu không có tài liệu liên quan (chitchat/out-of-scope).
    """
    rel_set = set(relevant)
    if not rel_set:
        return None
    if k <= 0:
        return 0.0

    top_k = retrieved[:k]
    hits = sum(1 for doc_id in top_k if doc_id in rel_set)
    return min(1.0, hits / len(rel_set))


def precision_at_k(retrieved: Sequence[str], relevant: Sequence[str] | set[str], k: int) -> float | None:
    """Tính Precision@k cho một truy vấn.

    Precision@k = |{retrieved[:k]} ∩ {relevant}| / k
    """
    rel_set = set(relevant)
    if not rel_set:
        return None
    if k <= 0:
        return 0.0

    top_k = retrieved[:k]
    hits = sum(1 for doc_id in top_k if doc_id in rel_set)
    return hits / k


def hit_at_k(retrieved: Sequence[str], relevant: Sequence[str] | set[str], k: int) -> float | None:
    """Tính Hit@k (tồn tại ít nhất 1 tài liệu mong đợi trong top-k hay không).

    Returns:
        1.0 nếu có ít nhất 1 chunk liên quan trong top-k, ngược lại 0.0 (None nếu không có ground truth).
    """
    rel_set = set(relevant)
    if not rel_set:
        return None
    if k <= 0:
        return 0.0

    top_k = retrieved[:k]
    has_hit = any(doc_id in rel_set for doc_id in top_k)
    return 1.0 if has_hit else 0.0


def dcg_at_k(retrieved: Sequence[str], rel_set: set[str], k: int) -> float:
    """Discounted Cumulative Gain tại vị trí k (với binary relevance: rel_i ∈ {0, 1}).

    DCG@k = Σ_{i=1}^k [ rel_i / log2(i + 1) ]
    """
    dcg = 0.0
    for i, doc_id in enumerate(retrieved[:k], start=1):
        if doc_id in rel_set:
            dcg += 1.0 / math.log2(i + 1)
    return dcg


def idcg_at_k(num_relevant: int, k: int) -> float:
    """Ideal DCG tại vị trí k (xếp hạng lý tưởng khi tất cả tài liệu liên quan đứng đầu bảng).

    IDCG@k = Σ_{i=1}^{min(k, num_relevant)} [ 1 / log2(i + 1) ]
    """
    m = min(k, num_relevant)
    if m <= 0:
        return 0.0
    return sum(1.0 / math.log2(i + 1) for i in range(1, m + 1))


def ndcg_at_k(retrieved: Sequence[str], relevant: Sequence[str] | set[str], k: int) -> float | None:
    """Tính Normalized Discounted Cumulative Gain tại k (nDCG@k).

    nDCG@k = DCG@k / IDCG@k

    Đánh giá mức độ tối ưu của việc xếp hạng: Nếu tài liệu liên quan nằm ở Rank 1,
    điểm sẽ cao hơn rất nhiều so với việc nằm ở Rank 3 hoặc Rank 5.

    Args:
        retrieved: Danh sách ID các tài liệu theo thứ tự xếp hạng của RAG pipeline.
        relevant: Danh sách/tập hợp các ID tài liệu liên quan mong đợi.
        k: Ngưỡng top-k (ví dụ: k=3, k=5, k=10).

    Returns:
        float trong [0.0, 1.0], hoặc None nếu không có tài liệu liên quan.
    """
    rel_set = set(relevant)
    if not rel_set:
        return None
    if k <= 0:
        return 0.0

    idcg = idcg_at_k(len(rel_set), k)
    if idcg <= 0.0:
        return 0.0

    dcg = dcg_at_k(retrieved, rel_set, k)
    return min(1.0, dcg / idcg)


def mrr(retrieved: Sequence[str], relevant: Sequence[str] | set[str]) -> float | None:
    """Tính Reciprocal Rank (RR): 1 / thứ hạng của tài liệu liên quan đầu tiên.

    Returns:
        1 / rank (ví dụ: rank 1 -> 1.0; rank 2 -> 0.5; rank 3 -> 0.333), hoặc 0.0 nếu không tìm thấy.
    """
    rel_set = set(relevant)
    if not rel_set:
        return None

    for i, doc_id in enumerate(retrieved, start=1):
        if doc_id in rel_set:
            return 1.0 / i
    return 0.0

