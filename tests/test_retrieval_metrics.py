"""Unit tests for retrieval & ranking evaluation metrics (Recall@k, nDCG@k, MRR, Precision@k)."""
import math
import pytest
from app.utils.retrieval_metrics import (
    recall_at_k,
    precision_at_k,
    hit_at_k,
    ndcg_at_k,
    mrr,
    dcg_at_k,
    idcg_at_k,
)


def test_recall_at_k_perfect():
    retrieved = ["doc_A", "doc_B", "doc_C", "doc_D"]
    relevant = {"doc_A", "doc_B"}

    assert recall_at_k(retrieved, relevant, k=1) == 0.5
    assert recall_at_k(retrieved, relevant, k=2) == 1.0
    assert recall_at_k(retrieved, relevant, k=5) == 1.0


def test_recall_at_k_miss():
    retrieved = ["doc_X", "doc_Y", "doc_Z"]
    relevant = {"doc_A", "doc_B"}

    assert recall_at_k(retrieved, relevant, k=3) == 0.0


def test_recall_at_k_empty_relevant():
    retrieved = ["doc_A"]
    assert recall_at_k(retrieved, set(), k=3) is None


def test_precision_at_k():
    retrieved = ["doc_A", "doc_X", "doc_B", "doc_Y"]
    relevant = {"doc_A", "doc_B"}

    assert precision_at_k(retrieved, relevant, k=1) == 1.0
    assert precision_at_k(retrieved, relevant, k=2) == 0.5
    assert precision_at_k(retrieved, relevant, k=4) == 0.5


def test_hit_at_k():
    retrieved = ["doc_X", "doc_A", "doc_Y"]
    relevant = {"doc_A"}

    assert hit_at_k(retrieved, relevant, k=1) == 0.0
    assert hit_at_k(retrieved, relevant, k=2) == 1.0
    assert hit_at_k(retrieved, relevant, k=3) == 1.0


def test_ndcg_at_k_perfect_ranking():
    retrieved = ["doc_1", "doc_2", "doc_3", "doc_4"]
    relevant = {"doc_1", "doc_2"}

    # Lý tưởng: doc_1 ở rank 1, doc_2 ở rank 2 -> nDCG = 1.0
    assert pytest.approx(ndcg_at_k(retrieved, relevant, k=2), 0.001) == 1.0
    assert pytest.approx(ndcg_at_k(retrieved, relevant, k=4), 0.001) == 1.0


def test_ndcg_at_k_suboptimal_ranking():
    # Relevant item ở rank 2 thay vì rank 1
    retrieved = ["doc_noise", "doc_relevant"]
    relevant = {"doc_relevant"}

    # IDCG@2: 1 / log2(1 + 1) = 1.0
    # DCG@2: 0 + 1 / log2(2 + 1) = 1 / 1.58496 = 0.6309
    # nDCG = 0.6309 / 1.0 = 0.6309
    score = ndcg_at_k(retrieved, relevant, k=2)
    expected = (1.0 / math.log2(3)) / (1.0 / math.log2(2))
    assert pytest.approx(score, 0.001) == expected


def test_ndcg_at_k_no_hits():
    retrieved = ["doc_X", "doc_Y"]
    relevant = {"doc_A"}
    assert ndcg_at_k(retrieved, relevant, k=2) == 0.0


def test_mrr_first_rank():
    retrieved = ["doc_A", "doc_B"]
    relevant = {"doc_A"}
    assert mrr(retrieved, relevant) == 1.0


def test_mrr_second_rank():
    retrieved = ["doc_noise", "doc_A"]
    relevant = {"doc_A"}
    assert mrr(retrieved, relevant) == 0.5


def test_mrr_third_rank():
    retrieved = ["noise1", "noise2", "doc_target", "noise3"]
    relevant = {"doc_target"}
    assert pytest.approx(mrr(retrieved, relevant), 0.001) == 1.0 / 3.0


def test_mrr_not_found():
    retrieved = ["noise1", "noise2"]
    relevant = {"doc_target"}
    assert mrr(retrieved, relevant) == 0.0

