from pathlib import Path
import pytest
from service.corpus_service import (
    CorpusService,
    make_doc_slug,
    make_chunk_id,
    point_id_for,
    heading_info,
)


def test_pure_helpers():
    slug = make_doc_slug(Path("my sample document.pdf"))
    assert slug == "my_sample_document"
    
    cid = make_chunk_id(slug, "v1", 42)
    assert cid == "my_sample_document-v1-0042"
    
    pid = point_id_for(cid)
    assert isinstance(pid, str) and len(pid) == 36

    sp, sid, pid_node, ptitle, anc, depth = heading_info("test.pdf", ["Chap 1", "Sec 1"])
    assert sp == "Chap 1 > Sec 1"
    assert depth == 2
    assert ptitle == "Chap 1"


def test_task_lifecycle_tracking():
    service = CorpusService()
    task_id = service._create_task(total_files=2)
    status = service.get_task_status(task_id)
    assert status["status"] == "QUEUED"
    assert status["total_files"] == 2
    assert status["processed_files"] == 0

    service._update_task_progress(task_id, processed_files=1, current_file="doc1.pdf")
    status = service.get_task_status(task_id)
    assert status["status"] == "PROCESSING"
    assert status["processed_files"] == 1
    assert status["current_file"] == "doc1.pdf"

    service._complete_task(task_id, result={"docs": 2})
    status = service.get_task_status(task_id)
    assert status["status"] == "COMPLETED"
    assert status["result"]["docs"] == 2


def test_task_failure_tracking():
    service = CorpusService()
    task_id = service._create_task(total_files=1)
    service._fail_task(task_id, error="Docling conversion error")
    status = service.get_task_status(task_id)
    assert status["status"] == "FAILED"
    assert "Docling conversion error" in status["error"]


def test_cumulative_merge_outputs(tmp_path):
    import json
    from infra.corpus_pipeline import merge_outputs

    # Giả lập tài liệu A trong per_doc
    doc_a = tmp_path / "per_doc" / "doc_a"
    doc_a.mkdir(parents=True)
    (doc_a / "chunks_metadata.json").write_text(json.dumps([{"chunk_id": "doc_a-001"}]), encoding="utf-8")
    (doc_a / "images_metadata.json").write_text("[]", encoding="utf-8")
    (doc_a / "tables_metadata.json").write_text("[]", encoding="utf-8")
    (doc_a / "section_nodes.json").write_text(json.dumps({"root_id": "root_a", "nodes": {}}), encoding="utf-8")

    # Lần 1: merge doc_a
    merge_outputs(tmp_path, [{"slug": "doc_a"}])
    chunks = json.loads((tmp_path / "chunks_metadata.json").read_text(encoding="utf-8"))
    assert len(chunks) == 1
    assert chunks[0]["chunk_id"] == "doc_a-001"

    # Giả lập tài liệu B trong per_doc sau đó
    doc_b = tmp_path / "per_doc" / "doc_b"
    doc_b.mkdir(parents=True)
    (doc_b / "chunks_metadata.json").write_text(json.dumps([{"chunk_id": "doc_b-001"}]), encoding="utf-8")
    (doc_b / "images_metadata.json").write_text("[]", encoding="utf-8")
    (doc_b / "tables_metadata.json").write_text("[]", encoding="utf-8")
    (doc_b / "section_nodes.json").write_text(json.dumps({"root_id": "root_b", "nodes": {}}), encoding="utf-8")

    # Lần 2: merge chỉ truyền doc_b trong results, nhưng hàm phải tích lũy cả doc_a lẫn doc_b
    manifest = merge_outputs(tmp_path, [{"slug": "doc_b"}])
    chunks = json.loads((tmp_path / "chunks_metadata.json").read_text(encoding="utf-8"))
    assert len(chunks) == 2
    assert {c["chunk_id"] for c in chunks} == {"doc_a-001", "doc_b-001"}
    assert "doc_a" in manifest
    assert "doc_b" in manifest


