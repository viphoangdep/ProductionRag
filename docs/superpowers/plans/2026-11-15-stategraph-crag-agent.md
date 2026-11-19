# LangGraph StateGraph (Self-Correction CRAG) Agent Engine Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Xây dựng một Agent Engine độc lập dựa trên LangGraph StateGraph triển khai kiến trúc Self-Correction RAG (Corrective RAG + Self-RAG) với các node đánh giá tài liệu (Doc Grading), viết lại truy vấn (Query Rewriting), sinh câu trả lời (Grounded Generation) và tự sửa lỗi ảo giác (Self-Refinement), đồng thời tích hợp pluggable vào `ChatService` và hỗ trợ chuyển đổi linh hoạt qua cấu hình.

**Architecture:** 
- Tạo đồ thị trạng thái tường minh `CRAGStateGraph` gồm 6 nodes: `retrieve`, `grade_documents`, `rewrite_query`, `generate`, `grade_generation`, và `refine_generation` với các `conditional_edges` xử lý vòng lặp sửa sai có kiểm soát ngân sách (budget control).
- Tận dụng `RAGPipeline.execute` cho retrieval, fast-gating từ điểm Reranker kết hợp `weak_model` cho doc grading, và `GroundingVerifier` cho generation grading.
- Kết nối vào hệ thống qua factory trong `src/core/agent.py` và cờ cấu hình `AGENT_ENGINE="stategraph"|"react"` trong `Settings`.

**Tech Stack:** Python 3.11+, LangGraph, LangChain Core, Pydantic v2, Qdrant Client, Pytest.

---

## Global Constraints

- Không làm phá vỡ hoặc thay đổi hành vi mặc định của ReAct Agent hiện tại (`settings.agent_engine = "react"` là mặc định).
- Đầu ra của StateGraph Agent phải tương thích hoàn toàn với cấu trúc `messages` và artifacts mà `ChatService` đang phân giải để tạo `ChatQueryResponse`.
- Tất cả các vòng lặp (retrieval retry, generation refine) phải có chốt chặn số lần tối đa (`max_retries`) để chống loop vô tận hoặc timeout.
- 100% mã nguồn mới phải có unit tests đạt độ phủ đầy đủ các nhánh rẽ điều kiện (happy path, query rewrite loop, hallucination refine loop, safe refusal).

## Review Focus

1. **Vòng lặp vô tận (Infinite loop)**: Trường hợp tài liệu liên tục không khớp hoặc câu trả lời liên tục bị chấm hallucination -> Phải thoát an toàn khi chạm `max_retries` và trả về safe refusal.
2. **Đồng bộ hóa Context & Citations**: Metadata citations, chunk IDs và text context trích xuất từ các nodes phải nguyên vẹn truyền sang `ChatQueryResponse`.
3. **Hiệu năng & Độ trễ (Latency)**: Các câu hỏi rõ ràng có tài liệu điểm cao (`is_evidence_sufficient = True`) phải đi thẳng theo fast-path `generate -> pass`, không gọi thêm LLM doc grader không cần thiết.
4. **Tương thích Session & Tracing**: StateGraph phải nhận `configurable: {"thread_id": ...}` và được log tường minh từng node span trên LangSmith.
5. **Khả năng chuyển đổi động**: Chạy được cả `--engine stategraph` và `--engine react` trên script `run_langsmith_eval.py`.

---

## File Structure

- **Tạo mới**:
  - `src/core/crag/state.py`: Định nghĩa `CRAGState` (TypedDict/Pydantic) lưu trữ toàn bộ trạng thái trong suốt chu trình RAG.
  - `src/core/crag/nodes.py`: Chứa các hàm thực thi cho 6 nodes: `retrieve`, `grade_documents`, `rewrite_query`, `generate`, `grade_generation`, `refine_generation`.
  - `src/core/crag/graph.py`: Định nghĩa và compile StateGraph với các conditional edges và checkpointer.
  - `tests/test_crag_agent.py`: Bộ unit test chuyên sâu cho đồ thị trạng thái CRAG.
- **Sửa đổi**:
  - `src/config/settings.py`: Thêm các tham số cấu hình: `agent_engine`, `crag_max_retrieval_retries`, `crag_max_generation_retries`, `crag_doc_relevance_threshold`.
  - `src/config/prompts.py`: Bổ sung prompts cho `DOC_GRADER_PROMPT`, `QUERY_REWRITE_PROMPT`, `SELF_CORRECTION_REFINE_PROMPT`.
  - `src/core/agent.py`: Cập nhật hàm factory hỗ trợ khởi tạo engine theo cấu hình (`create_agent_engine`).
  - `src/service/chat_service.py`: Cho phép `ChatService` gọi StateGraph Engine mượt mà và trích xuất đúng citations/artifacts.
  - `scripts/run_langsmith_eval.py`: Thêm tham số dòng lệnh `--engine` để benchmark độc lập hoặc so sánh giữa ReAct và StateGraph.

---

### Task 1: Cấu hình và Prompts cho Self-Correction CRAG

**Files:**
- Modify: `src/config/settings.py`
- Modify: `src/config/prompts.py`
- Test: `tests/test_crag_prompts_and_settings.py`

- [x] **Step 1.1**: Viết test kiểm tra cấu hình mặc định và các prompt template mới trong `tests/test_crag_prompts_and_settings.py`.
- [x] **Step 1.2**: Chạy pytest để xác nhận test fail do chưa có settings và prompts.
- [x] **Step 1.3**: Bổ sung `agent_engine`, `crag_max_retrieval_retries`, `crag_max_generation_retries` vào `src/config/settings.py`.
- [x] **Step 1.4**: Bổ sung `DOC_GRADER_PROMPT`, `CRAG_REWRITE_PROMPT`, `SELF_REFINE_PROMPT` vào `src/config/prompts.py`.
- [x] **Step 1.5**: Chạy lại pytest để đảm bảo test Task 1 pass 100%.

---

### Task 2: Định nghĩa CRAG State và Document / Query Grading Logic

**Files:**
- Create: `src/core/crag/state.py`
- Create: `src/core/crag/nodes.py`
- Test: `tests/test_crag_nodes.py`

- [x] **Step 2.1**: Viết failing test cho `CRAGState` và các node logic (`retrieve_node`, `grade_documents_node`, `rewrite_query_node`) trong `tests/test_crag_nodes.py`.
- [x] **Step 2.2**: Cài đặt `CRAGState` trong `src/core/crag/state.py` kế thừa từ TypedDict với các trường quản lý query, documents, citations, scores, và retry counters.
- [x] **Step 2.3**: Cài đặt `retrieve_node` (gọi RAGPipeline), `grade_documents_node` (kết hợp reranker score + weak_model fallback), và `rewrite_query_node` trong `src/core/crag/nodes.py`.
- [x] **Step 2.4**: Chạy test kiểm tra các hàm node xử lý đúng dữ liệu đầu vào / đầu ra và tăng biến đếm `retry_retrieval_count`.

---

### Task 3: Cài đặt Generation & Self-Refinement Nodes

**Files:**
- Modify: `src/core/crag/nodes.py`
- Modify: `tests/test_crag_nodes.py`

- [x] **Step 3.1**: Viết test cho `generate_node`, `grade_generation_node`, và `refine_generation_node` mô phỏng các kịch bản:
  - Trường hợp tài liệu đủ và không ảo giác -> Hoàn thành.
  - Trường hợp câu trả lời bị ảo giác -> Kích hoạt refine và sửa thành công.
  - Trường hợp không có tài liệu -> Sinh câu từ chối an toàn (Safe Refusal).
- [x] **Step 3.2**: Cài đặt `generate_node` sử dụng prompt có căn cứ và truyền context từ `documents`.
- [x] **Step 3.3**: Cài đặt `grade_generation_node` tích hợp `GroundingVerifier` để lấy `is_grounded` và `unsupported_claims`.
- [x] **Step 3.4**: Cài đặt `refine_generation_node` sử dụng `weak_model` để viết lại câu trả lời dựa trên phản hồi lỗi `unsupported_claims`.
- [x] **Step 3.5**: Chạy pytest xác nhận toàn bộ node logic hoạt động chính xác.

---

### Task 4: Xây dựng LangGraph StateGraph và Conditional Routing

**Files:**
- Create: `src/core/crag/graph.py`
- Create: `tests/test_crag_agent.py`

- [x] **Step 4.1**: Viết test tích hợp end-to-end cho StateGraph trong `tests/test_crag_agent.py` kiểm tra luồng rẽ nhánh:
  - Branch 1: Query -> Retrieve -> Grade (Relevant) -> Generate -> Grade (Grounded) -> END.
  - Branch 2: Query -> Retrieve -> Grade (Irrelevant) -> Rewrite -> Retrieve -> Generate -> END.
  - Branch 3: Query -> Retrieve -> Grade -> Generate -> Grade (Hallucinated) -> Refine -> END.
- [x] **Step 4.2**: Trong `src/core/crag/graph.py`, khởi tạo `StateGraph(CRAGState)`.
- [x] **Step 4.3**: Thêm các nodes và thiết lập các conditional edges:
  - `decide_to_generate(state)`: Quyết định chuyển sang `generate` hay `rewrite_query` hay `fallback_refusal`.
  - `decide_generation_outcome(state)`: Quyết định kết thúc (`END`) hay chuyển sang `refine_generation`.
- [x] **Step 4.4**: Compile đồ thị với `checkpointer` hỗ trợ luồng hội thoại.
- [x] **Step 4.5**: Chạy pytest để xác nhận toàn bộ luồng rẽ nhánh của đồ thị StateGraph vượt qua kiểm thử.

---

### Task 5: Tích hợp StateGraph vào ChatService và Cấu hình Factory

**Files:**
- Modify: `src/core/agent.py`
- Modify: `src/service/chat_service.py`
- Modify: `src/web/deps.py`
- Test: `tests/test_chat_service.py`

- [x] **Step 5.1**: Cập nhật `src/core/agent.py` với hàm `create_agent_engine()`: nếu `settings.agent_engine == "stategraph"` thì trả về compiled `CRAGStateGraph`, ngược lại giữ nguyên ReAct agent.
- [x] **Step 5.2**: Cập nhật `ChatService` để nhận diện cấu trúc trả về từ StateGraph (trích xuất `answer`, `citations`, `artifacts` từ State hoặc Messages một cách thống nhất).
- [x] **Step 5.3**: Chạy lại toàn bộ test suite cũ (`tests/test_chat_service.py`, `tests/test_grounding.py`, `tests/test_rag_fusion.py`) với `agent_engine="react"` để chứng minh tính tương thích ngược 100%.
- [x] **Step 5.4**: Chạy test suite với `agent_engine="stategraph"` để kiểm chứng luồng hoạt động mượt mà qua `ChatService`.

---

### Task 6: Tích hợp Benchmark Script & Tài liệu Hướng dẫn

**Files:**
- Modify: `scripts/run_langsmith_eval.py`
- Create: `docs/CRAG_STATEGRAPH_GUIDE.md`

- [x] **Step 6.1**: Bổ sung tham số `--engine` (`react` hoặc `stategraph`) vào `scripts/run_langsmith_eval.py`.
- [x] **Step 6.2**: Viết tài liệu `docs/CRAG_STATEGRAPH_GUIDE.md` giải thích chi tiết kiến trúc StateGraph, sơ đồ các node, cách thức debug trên LangSmith, và hướng dẫn chuyển đổi cấu hình.
- [x] **Step 6.3**: Chạy thử một lượt test mẫu với StateGraph và kiểm tra tracing trên LangSmith.

