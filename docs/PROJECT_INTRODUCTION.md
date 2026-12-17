# Giới thiệu Dự án ODS Chatbot (Bản ngắn gọn cho Phỏng vấn)

## 1. Giới thiệu nhanh (Nói trong ~1 phút)

> *"Trong dự án gần nhất — **ODS Chatbot**, em tham gia với vai trò **Junior AI Engineer**, phụ trách phần **AI Service** xây dựng hệ thống hỏi đáp tài liệu doanh nghiệp (Enterprise RAG) giúp người dùng tra cứu hướng dẫn sử dụng và kiến thức nghiệp vụ nội bộ.*
>
> *Bên em dùng **Python (FastAPI)** kết hợp **LangChain / LangGraph**, lưu vector trên **Qdrant**, lưu lịch sử chat trên **PostgreSQL**, tài liệu gốc trên **AWS S3**, tích hợp với backend **Java SpringBoot** và theo dõi hiệu năng qua **LangSmith**.*
>
> *Luồng xử lý một câu hỏi gồm 5 bước đơn giản:*
> 1. **Tiền xử lý & Ngữ cảnh:** *Kiểm tra bảo mật (Prompt Injection) và viết lại câu hỏi nếu người dùng hỏi nối tiếp từ các lượt chat trước.*
> 2. **Phân luồng (Router):** *Câu chào hỏi đơn giản đẩy sang model nhẹ (`gpt-4o-mini`) cho nhanh và rẻ; câu hỏi nghiệp vụ đẩy sang model mạnh (`gpt-4o`) kèm tool tìm kiếm.*
> 3. **Tìm kiếm 2 giai đoạn (Hybrid Retrieval):** *Tìm kết hợp từ khóa + ngữ nghĩa (BM25 + Dense trên Qdrant), mở rộng thêm ngữ cảnh đoạn cha, rồi chấm lại điểm bằng Cross-Encoder Reranker. Nếu kết quả chưa đủ tin cậy mới bật thêm HyDE + RRF Fusion để tìm lại.*
> 4. **Sinh câu trả lời (Agent / CRAG):** *Tổng hợp câu trả lời từ tài liệu tìm được, có bước tự kiểm tra nếu tài liệu lệch đề hoặc câu trả lời có dấu hiệu bịa thông tin.*
> 5. **Kiểm tra trích dẫn & Trả về:** *Đối soát lại nguồn trích dẫn `[chunk_id]` để đảm bảo trả lời đúng sự thật rồi lưu lịch sử và trả về cho người dùng.*
>
> *Kết quả đo trên bộ test nội bộ đạt **86% Recall@10**, **0.75+ nDCG@10** và **95% faithfulness** (độ trung thực), độ trễ trung bình **P50 khoảng 10 giây**."*

---

## 2. Tóm tắt 5 bước dễ nhớ (Nhìn lướt trước khi vào phòng)

1. **Nhận câu hỏi** → Chặn prompt injection + viết lại câu hỏi theo lịch sử chat (`ConversationAnalyzer`).
2. **Router** → Câu dễ dùng model nhỏ; câu nghiệp vụ dùng model lớn + RAG.
3. **Tìm tài liệu (2 tầng)**:
   - *Tầng 1:* Hybrid Search (Dense + BM25) → Mở rộng section cha → Cross-Encoder Rerank.
   - *Tầng 2 (khi tầng 1 điểm thấp):* Sinh câu hỏi mở rộng (HyDE) → Trộn kết quả (RRF) → Rerank lại.
4. **Trả lời (LangGraph CRAG / ReAct)** → Đánh giá tài liệu liên quan, viết câu trả lời kèm `[chunk_id]`.
5. **Hậu kiểm (Grounding)** → Khớp trích dẫn với tài liệu gốc → Lưu PostgreSQL → Trả kết quả.

---

## 3. Con số & Tech Stack cần nhớ

- **Tech Stack:** Python, FastAPI, LangChain, LangGraph, Qdrant, PostgreSQL, AWS S3, LangSmith (tích hợp Java SpringBoot & RBAC).
- **Metrics:** `86% Recall@10` | `0.75+ nDCG@10` | `95% faithfulness` | `P50 ≈ 10s`, `P99 ≈ 40s`.

---

## 4. Câu hỏi nhà tuyển dụng hay hỏi (Trả lời ngắn)

- **Tại sao dùng Hybrid Search (Dense + BM25)?**  
  Dense hiểu nghĩa nhưng dễ sót từ khóa/mã kỹ thuật chính xác; BM25 bắt từ khóa chuẩn. Kết hợp cả hai giúp tìm đủ tài liệu hơn.
- **Tại sao phải có Reranker?**  
  Tìm kiếm vector ban đầu chỉ để lấy nhanh top ứng viên. Cross-Encoder đọc trực tiếp cả câu hỏi và đoạn văn để sắp xếp lại chính xác nhất trước khi đưa cho LLM.
- **Tại sao không chạy HyDE ngay từ đầu?**  
  Vì HyDE tốn thêm lượt gọi LLM làm chậm phản hồi. Chỉ bật khi điểm rerank ở bước 1 thấp hơn ngưỡng.
- **Làm sao giảm ảo giác (Hallucination)?**  
  *"Bên em không chỉ dựa vào prompt mà dựng **3 lớp phòng thủ** để đạt **95% faithfulness**: lớp 1 ép prompt trả lời bám context và gắn nhãn trích dẫn `[chunk_id]`; lớp 2 dùng **LangGraph (CRAG/Self-RAG)** để tự đánh giá tài liệu và tự viết lại nếu câu trả lời có dấu hiệu suy diễn; lớp 3 là **GroundingVerifier** hậu kiểm lại toàn bộ trích dẫn trước khi trả về — nếu không đủ bằng chứng hệ thống sẽ từ chối an toàn thay vì đoán bừa."*
