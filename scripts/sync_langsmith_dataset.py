"""Script đồng bộ Test Dataset lên LangSmith Dashboard để kiểm thử RAG.

Usage:
    python scripts/sync_langsmith_dataset.py
"""
from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path

# Thêm src vào sys.path để nạp cấu hình settings
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config.settings import settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("sync-langsmith")


def sync_dataset_to_langsmith(
    dataset_name: str = "rag-photography-benchmark",
    description: str = "RAG Benchmark Dataset: Search Accuracy, Faithfulness & Hallucination Prevention (Fundamentals of Photography)",
    json_path: Path | None = None,
) -> str:
    """Tải bộ dataset JSON lên LangSmith."""
    from langsmith import Client

    api_key = settings.langsmith_api_key or os.environ.get("LANGSMITH_API_KEY")
    if not api_key:
        raise ValueError("Chưa cấu hình LANGSMITH_API_KEY trong file src/.env hoặc biến môi trường!")

    client = Client(api_key=api_key, api_url=settings.langsmith_endpoint)
    data_file = json_path or (REPO_ROOT / "data" / "langsmith_evaluation_dataset.json")

    if not data_file.exists():
        raise FileNotFoundError(f"Không tìm thấy file dataset: {data_file}")

    with open(data_file, "r", encoding="utf-8") as f:
        items = json.load(f)

    log.info("Đã đọc %d test cases từ %s", len(items), data_file.name)

    # 1. Tìm hoặc tạo Dataset trên LangSmith
    dataset = None
    if client.has_dataset(dataset_name=dataset_name):
        log.info("Dataset '%s' đã tồn tại trên LangSmith. Đang lấy thông tin...", dataset_name)
        dataset = client.read_dataset(dataset_name=dataset_name)
    else:
        log.info("Đang tạo Dataset mới '%s' trên LangSmith...", dataset_name)
        dataset = client.create_dataset(
            dataset_name=dataset_name,
            description=description,
            data_type="kv",
        )

    # 2. Xóa các ví dụ cũ nếu cần đồng bộ mới hoàn toàn
    existing_examples = list(client.list_examples(dataset_id=dataset.id))
    if existing_examples:
        log.info("Tìm thấy %d ví dụ cũ trong dataset. Đang dọn dẹp để đồng bộ mới...", len(existing_examples))
        for ex in existing_examples:
            client.delete_example(example_id=ex.id)

    # 3. Đẩy các ví dụ mới lên
    inputs = [item["inputs"] for item in items]
    outputs = [item["outputs"] for item in items]

    client.create_examples(
        inputs=inputs,
        outputs=outputs,
        dataset_id=dataset.id,
    )

    log.info("✅ Đã đồng bộ thành công %d test cases lên LangSmith!", len(items))
    dataset_url = f"{settings.langsmith_endpoint.replace('api.', '')}/datasets/{dataset.id}"
    log.info("🔗 Xem dataset tại: %s", dataset_url)
    return str(dataset.id)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Đồng bộ dataset lên LangSmith")
    parser.add_argument("--dataset", default="langsmith_evaluation_dataset", help="Tên dataset trên LangSmith")
    args = parser.parse_args()

    try:
        sync_dataset_to_langsmith(dataset_name=args.dataset)
    except Exception as e:
        log.error("Lỗi khi đồng bộ dataset: %s", e)
        sys.exit(1)

