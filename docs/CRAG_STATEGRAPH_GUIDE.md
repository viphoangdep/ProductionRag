# Cẩm Nang Kiến Trúc LangGraph StateGraph (CRAG + Self-RAG)

Tài liệu này hướng dẫn chi tiết về cấu trúc, cơ chế vận hành và cách sử dụng **Agent Engine StateGraph** độc lập trong hệ thống RAG.

---

## 1. Giới thiệu tổng quan

Hệ thống hiện tại hỗ trợ 2 cơ chế Agent Engine có thể hoán đổi linh hoạt:
1. **`react` (Mặc định)**: LangChain Tool-calling ReAct Agent (`Thought -> Action: search_documents -> Observation -> Synthesize`).
2. **`stategraph` (Mới)**: LangGraph StateGraph triển khai **Corrective RAG (CRAG)** kết hợp **Self-RAG (Self-Correction)**.

### Sơ đồ luồng đồ thị trạng thái (StateGraph Flow)

```mermaid
flowchart TD
    Start([User Input]) --> Retrieve[Node 1: retrieve]
    Retrieve --> GradeDocs{Node 2: grade_documents}
    
    GradeDocs -- Chunks Irrelevant & Retries < Max --> Rewrite[Node 3: rewrite_query]
    Rewrite --> Retrieve
    
    GradeDocs -- Chunks Relevant or Retries Exceeded --> Generate[Node 4: generate]
    
    Generate --> GradeGen{Node 5: grade_generation}
    
    GradeGen -- Has Hallucination & Retries < Max --> Refine[Node 6: refine_generation]
    Refine --> GradeGen
    
    GradeGen -- Grounded or Retries Exceeded --> End([End: Return Response])
```

---

## 2. Chi tiết các Nodes trong StateGraph

| Tên Node | Trách nhiệm chính | Cơ chế tối ưu |
| :--- | :--- | :--- |
| **`retrieve`** | Gọi `RAGPipeline.execute` để thực hiện tìm kiếm 2 giai đoạn (Direct hybrid search + Reranker hoặc HyDE fallback). | Tận dụng cache và RRF fusion có sẵn. |
| **`grade_documents`** (CRAG) | Đánh giá tài liệu tìm được có thực sự liên quan đến câu hỏi không. | **Fast-path Gating**: Nếu điểm CrossEncoder Reranker $\ge$ `crag_doc_relevance_threshold` (mặc định 0.4), đánh dấu hợp lệ ngay mà **không cần gọi LLM**. Chỉ khi ở vùng nghi ngờ mới dùng `weak_model` để phân xử. |
| **`rewrite_query`** | Tối ưu hóa lại câu truy vấn khi tài liệu tìm kiếm lần đầu bị rác hoặc lệch chủ đề. | Chuyển câu hỏi hội thoại thành dạng từ khóa kỹ thuật trọng tâm; có chốt chặn số lần thử lại (`crag_max_retrieval_retries`). |
| **`generate`** | Tổng hợp câu trả lời dựa trên context đã được xác thực, tuân thủ các quy tắc trích dẫn nguồn `[chunk_id]`. | Dùng `strong_model` (GPT-4o) kèm System Prompt chống ảo giác. |
| **`grade_generation`** (Self-RAG) | Thẩm định tính trung thực của câu trả lời, bóc tách `unsupported_claims` và danh sách chunk ID được trích dẫn. | Tích hợp trực tiếp `GroundingVerifier`. |
| **`refine_generation`** | Tự sửa lỗi: Đưa danh sách `unsupported_claims` cùng context chuẩn vào LLM để viết lại câu trả lời sạch hoặc từ chối an toàn. | Có chốt chặn số lần tự sửa (`crag_max_generation_retries`). |

---

## 3. Cấu hình hệ thống (Settings)

Các biến môi trường có thể cấu hình trong file `.env`:

```bash
# Chọn Agent Engine: 'react' hoặc 'stategraph'
AGENT_ENGINE=stategraph

# Giới hạn số lần viết lại query và tìm kiếm lại (CRAG Retrieval Retry)
CRAG_MAX_RETRIEVAL_RETRIES=1

# Giới hạn số lần tự sửa câu trả lời nếu phát hiện ảo giác (Self-RAG Refinement)
CRAG_MAX_GENERATION_RETRIES=1

# Ngưỡng điểm tương quan CrossEncoder để coi tài liệu là hữu ích (Fast-path threshold)
CRAG_DOC_RELEVANCE_THRESHOLD=0.4
```

---

## 4. Hướng dẫn chạy Benchmark so sánh trên LangSmith

Bạn có thể chạy đánh giá so sánh trực tiếp giữa 2 engine trên cùng bộ benchmark 20 test cases:

### Bước 1: Chạy đánh giá ReAct Agent
```powershell
python scripts/run_langsmith_eval.py --engine react
```
*(Kết quả sẽ được gắn prefix: `rag-react-eval-...` trên LangSmith Dashboard)*

### Bước 2: Chạy đánh giá StateGraph CRAG Agent
```powershell
python scripts/run_langsmith_eval.py --engine stategraph
```
*(Kết quả sẽ được gắn prefix: `rag-stategraph-eval-...` trên LangSmith Dashboard)*

### Bước 3: Xem báo cáo kết quả chi tiết
```powershell
python scripts/report_langsmith_eval.py
```

---

## 5. Cấu trúc mã nguồn

- `src/core/crag/state.py`: Định nghĩa schema trạng thái `CRAGState`.
- `src/core/crag/nodes.py`: Cài đặt logic cho 6 nodes nghiệp vụ.
- `src/core/crag/graph.py`: Định nghĩa `StateGraph`, các `conditional_edges` và biên dịch đồ thị.
- `src/core/crag/agent_engine.py`: Adapter class `CRAGAgentEngine` đóng gói StateGraph để tương thích hoàn toàn với interface của `ChatService`.
- `tests/test_crag_agent.py`: Bộ unit & integration test toàn diện mô phỏng các nhánh rẽ điều kiện.

