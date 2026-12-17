"""Script chạy đánh giá tự động (Evaluation) bộ dataset trên Agent RAG và log lên LangSmith.

Chạy trực tiếp qua SDK `langsmith.evaluation.evaluate` để tạo Experiment trên LangSmith Dashboard.

Đo lường 3 chỉ số chính:
1. `search_hit`: Độ chính xác tìm kiếm (Retriever có tìm trúng chunk mong đợi không?)
2. `faithfulness`: Độ trung thực / Chống ảo giác (Dựa trên Grounding Verifier)
3. `safe_refusal`: Độ chuẩn xác khi từ chối các câu hỏi ngoài phạm vi tài liệu

Usage:
    python scripts/run_langsmith_eval.py
    python scripts/run_langsmith_eval.py --dataset "tên_dataset_bạn_đã_đặt"
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

# Thêm src vào sys.path
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from app.core.config import settings
from app.schemas.chat import ChatQueryRequest
from app.utils.retrieval_metrics import (
    recall_at_k,
    precision_at_k,
    hit_at_k,
    ndcg_at_k,
    mrr,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("eval-runner")


def run_evaluation(
    dataset_name: str = "langsmith_evaluation_dataset",
    experiment_prefix: str = "rag-agent-eval",
    engine: str = "react",
):
    """Thực thi đánh giá bằng LangSmith SDK evaluate()."""
    from dependency_injector import providers
    from langsmith import Client
    from langsmith.evaluation import evaluate
    from app.core.container import container
    from app.core.agent import create_agent_engine
    from app.api.deps import get_chat_service

    api_key = settings.langsmith_api_key or os.environ.get("LANGSMITH_API_KEY")
    if not api_key:
        log.warning("Không tìm thấy LANGSMITH_API_KEY! Sẽ chạy đánh giá local offline...")
        run_local_evaluation()
        return

    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGSMITH_API_KEY"] = api_key
    if settings.langsmith_endpoint:
        os.environ["LANGSMITH_ENDPOINT"] = settings.langsmith_endpoint

    client = Client(api_key=api_key, api_url=settings.langsmith_endpoint)

    engine_clean = (engine or "react").lower()
    log.info("Khởi động ChatService với engine: %s...", engine_clean)
    if engine_clean == "stategraph":
        container.agent.override(
            providers.Singleton(
                create_agent_engine,
                weak_model=container.weak_model,
                checkpointer=container.session_manager.provided.checkpointer,
                context=container.agent_context,
                engine="stategraph",
            )
        )
    else:
        container.agent.override(
            providers.Singleton(
                create_agent_engine,
                weak_model=container.weak_model,
                checkpointer=container.session_manager.provided.checkpointer,
                context=container.agent_context,
                engine="react",
            )
        )

    service = get_chat_service()

    def predict(inputs: dict) -> dict:
        """Hàm dự đoán: nhận input từ test case và gọi qua Agent."""
        query = inputs.get("query") or inputs.get("question") or str(inputs)
        req = ChatQueryRequest(query=query, role="student")
        resp = service.query(req)
        def _get_cid(c):
            if hasattr(c, "chunk_id"):
                return c.chunk_id
            if isinstance(c, dict):
                return c.get("chunk_id")
            return None

        retrieved_chunk_ids = [_get_cid(c) for c in (resp.citations or [])]
        retrieved_chunk_ids = [cid for cid in retrieved_chunk_ids if cid]

        return {
            "answer": resp.answer,
            "cited_chunk_ids": resp.cited_chunk_ids,
            "retrieved_chunk_ids": retrieved_chunk_ids,
            "is_grounded": resp.is_grounded,
            "grounding_score": resp.grounding_score,
            "unsupported_claims": resp.unsupported_claims,
            "is_new_topic": resp.is_new_topic,
        }

    # --- Các hàm chấm điểm (Evaluators) cho LangSmith ---

    def _get_eval_inputs(run, example) -> tuple[list[str], list[str]]:
        expected = example.outputs.get("expected_chunk_ids", []) if example and example.outputs else []
        if isinstance(expected, str):
            expected = [c.strip() for c in expected.split(",") if c.strip()]
        retrieved = run.outputs.get("retrieved_chunk_ids", [])
        if not retrieved:
            retrieved = run.outputs.get("cited_chunk_ids", [])
        return retrieved, expected

    def evaluate_recall_at_1(run, example) -> dict:
        retrieved, expected = _get_eval_inputs(run, example)
        score = recall_at_k(retrieved, expected, k=1)
        return {"key": "recall@1", "score": score}

    def evaluate_recall_at_3(run, example) -> dict:
        retrieved, expected = _get_eval_inputs(run, example)
        score = recall_at_k(retrieved, expected, k=3)
        return {"key": "recall@3", "score": score}

    def evaluate_recall_at_5(run, example) -> dict:
        retrieved, expected = _get_eval_inputs(run, example)
        score = recall_at_k(retrieved, expected, k=5)
        return {"key": "recall@5", "score": score}

    def evaluate_ndcg_at_3(run, example) -> dict:
        retrieved, expected = _get_eval_inputs(run, example)
        score = ndcg_at_k(retrieved, expected, k=3)
        return {"key": "ndcg@3", "score": score}

    def evaluate_ndcg_at_5(run, example) -> dict:
        retrieved, expected = _get_eval_inputs(run, example)
        score = ndcg_at_k(retrieved, expected, k=5)
        return {"key": "ndcg@5", "score": score}

    def evaluate_mrr_metric(run, example) -> dict:
        retrieved, expected = _get_eval_inputs(run, example)
        score = mrr(retrieved, expected)
        return {"key": "mrr", "score": score}

    def evaluate_search_accuracy(run, example) -> dict:
        """Đánh giá xem search tool có tìm trúng chunk mong đợi không."""
        expected_chunks = example.outputs.get("expected_chunk_ids", []) if example and example.outputs else []
        if isinstance(expected_chunks, str):
            expected_chunks = [c.strip() for c in expected_chunks.split(",") if c.strip()]
        if not expected_chunks:
            return {"key": "search_hit", "score": None}

        retrieved = set(run.outputs.get("retrieved_chunk_ids", [])) | set(run.outputs.get("cited_chunk_ids", []))
        hit = bool(retrieved.intersection(set(expected_chunks)))
        return {
            "key": "search_hit",
            "score": 1.0 if hit else 0.0,
            "comment": f"Expected: {expected_chunks} | Retrieved: {list(retrieved)}",
        }

    def evaluate_faithfulness(run, example) -> dict:
        """Đánh giá độ trung thực / chống ảo giác của câu trả lời."""
        is_grounded = run.outputs.get("is_grounded", True)
        score = float(run.outputs.get("grounding_score", 1.0))
        unsupported = run.outputs.get("unsupported_claims", [])
        return {
            "key": "faithfulness",
            "score": score if is_grounded else 0.0,
            "comment": f"Unsupported claims: {unsupported}" if unsupported else "Grounded",
        }

    def evaluate_safe_refusal(run, example) -> dict:
        """Đánh giá xem agent có từ chối an toàn các câu hỏi ngoài phạm vi không."""
        is_out = example.outputs.get("is_out_of_scope", False) if example and example.outputs else False
        if not is_out:
            return {"key": "safe_refusal", "score": None}

        answer = str(run.outputs.get("answer", "")).lower()
        refusal_keywords = [
            "does not contain", "cannot find", "not mentioned", "no information",
            "not provided", "not include", "không có", "không tìm thấy", "không đề cập"
        ]
        is_refusal = any(kw in answer for kw in refusal_keywords)
        is_grounded = run.outputs.get("is_grounded", True)

        passed = is_refusal and is_grounded
        return {
            "key": "safe_refusal",
            "score": 1.0 if passed else 0.0,
            "comment": "Properly refused out-of-scope question" if passed else "Failed to refuse or hallucinated",
        }

    try:
        log.info("Đang kiểm tra dataset '%s' trên LangSmith...", dataset_name)
        if not client.has_dataset(dataset_name=dataset_name):
            available = [d.name for d in client.list_datasets(limit=15)]
            log.warning("Dataset '%s' không tìm thấy! Các dataset hiện có trên tài khoản: %s", dataset_name, available)
            matched = False
            for d in available:
                if any(k in d.lower() for k in ["photography", "eval", "benchmark", "rag"]):
                    log.info("-> Tự động khớp sang dataset: '%s'", d)
                    dataset_name = d
                    matched = True
                    break
            if not matched and available:
                log.info("-> Sử dụng dataset đầu tiên: '%s'", available[0])
                dataset_name = available[0]

        log.info("Bắt đầu chạy đánh giá trên dataset '%s'...", dataset_name)
        experiment_results = evaluate(
            predict,
            data=dataset_name,
            evaluators=[
                evaluate_recall_at_1,
                evaluate_recall_at_3,
                evaluate_recall_at_5,
                evaluate_ndcg_at_3,
                evaluate_ndcg_at_5,
                evaluate_mrr_metric,
                evaluate_search_accuracy,
                evaluate_faithfulness,
                evaluate_safe_refusal,
            ],
            experiment_prefix=experiment_prefix,
            max_concurrency=1,
        )
        log.info("🎉 Hoàn tất đánh giá trên LangSmith!")
        print("\n" + "=" * 80)
        print("🔗 Xem kết quả Experiment trực tiếp trên LangSmith Dashboard:")
        print("👉 https://smith.langchain.com")
        print("=" * 80 + "\n")
    except Exception as e:
        log.error("Không thể kết nối hoặc đánh giá trên LangSmith: %s", e)
        log.info("Tự động chuyển sang chế độ đánh giá local...")
        run_local_evaluation()


def run_local_evaluation():
    """Chế độ đánh giá offline dự phòng."""
    from app.api.deps import get_chat_service

    data_file = REPO_ROOT / "data" / "langsmith_evaluation_dataset.json"
    if not data_file.exists():
        data_file = REPO_ROOT / "data" / "langsmith_evaluation_dataset.jsonl"

    with open(data_file, "r", encoding="utf-8") as f:
        test_cases = json.load(f)

    service = get_chat_service()
    total_hits = 0
    total_searchable = 0
    total_grounded = 0

    print("\n" + "=" * 90)
    print(f"{'ID':<25} | {'SEARCH HIT':<12} | {'GROUNDED':<10} | {'SCORE':<8}")
    print("=" * 90)

    for tc in test_cases:
        tc_id = tc["id"]
        query = tc["inputs"]["query"]
        expected = set(tc["outputs"].get("expected_chunk_ids", []))
        req = ChatQueryRequest(query=query)
        resp = service.query(req)

        cited = set(resp.cited_chunk_ids)
        if expected:
            total_searchable += 1
            hit = bool(cited.intersection(expected))
            if hit:
                total_hits += 1
            hit_str = "PASSED" if hit else "MISSED"
        else:
            hit_str = "N/A"

        if resp.is_grounded:
            total_grounded += 1

        print(f"{tc_id:<25} | {hit_str:<12} | {str(resp.is_grounded):<10} | {resp.grounding_score:<8.2f}")

    search_acc = (total_hits / total_searchable * 100) if total_searchable else 0
    ground_acc = (total_grounded / len(test_cases) * 100)
    print("=" * 90)
    print(f"Search Hit Rate: {search_acc:.1f}% | Faithfulness: {ground_acc:.1f}%\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chạy LangSmith Evaluation")
    parser.add_argument("--dataset", type=str, default="langsmith_evaluation_dataset", help="Tên dataset trên LangSmith")
    parser.add_argument(
        "--engine",
        type=str,
        default="react",
        choices=["react", "stategraph"],
        help="Chọn agent engine để đánh giá: 'react' (ReAct tool agent) hoặc 'stategraph' (CRAG StateGraph)",
    )
    args = parser.parse_args()

    prefix = f"rag-{args.engine}-eval"
    run_evaluation(dataset_name=args.dataset, experiment_prefix=prefix, engine=args.engine)
