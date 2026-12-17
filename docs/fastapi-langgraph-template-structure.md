# Cấu trúc thư mục — fastapi-langgraph-agent-production-ready-template

> Nguồn tham chiếu: https://github.com/wassim249/fastapi-langgraph-agent-production-ready-template
> Mục đích: tài liệu tham chiếu để refactor project RAG hiện tại theo cấu trúc này.
> Stack của template: Python ≥3.13, FastAPI, LangGraph 1.x, LangChain 1.x, PostgreSQL + pgvector, Langfuse, Prometheus/Grafana.

---

## 1. Cây thư mục đã chú thích

```
app/
├── main.py                  # Entry point: tạo FastAPI app, lifespan (pre-warm graph/cache/memory),
│                            #   gắn middleware stack, exception handlers, /health, / (root)
├── api/
│   └── v1/
│       ├── api.py           # Router aggregation: include các sub-router (auth, chatbot) tại 1 chỗ
│       ├── auth.py          # Routes auth JWT (login/register, session)
│       └── chatbot.py       # Routes chat + khởi tạo agent singleton (LangGraphAgent)
├── core/
│   ├── config.py            # Pydantic Settings — settings singleton toàn cục
│   ├── logging.py           # Setup structlog (log cấu trúc, lowercase_with_underscores)
│   ├── cache.py             # Cache service (Valkey/Redis, fallback in-memory)
│   ├── limiter.py           # Rate limiting (slowapi)
│   ├── metrics.py           # Prometheus metrics setup + metric definitions
│   ├── middleware.py        # ASGI middleware: LoggingContext, Metrics, Profiling (DEBUG only)
│   ├── observability.py     # Langfuse init + callback handler cho tracing LLM
│   ├── prompts/
│   │   ├── __init__.py      # load_system_prompt(): đọc file .md 1 lần lúc startup, cache vào ram
│   │   ├── system.md        # System prompt chính (markdown thuần, không phải code)
│   │   ├── memory_capture.md
│   │   └── session_title.md
│   └── langgraph/
│       ├── graph.py         # LangGraphAgent: StateGraph 2 node (chat <-> tool_call),
│       │                    #   AsyncPostgresSaver checkpointer, streaming, connection pool
│       └── tools/
│           ├── __init__.py  # Danh sách tools tập trung (tools = [...])
│           ├── ask_human.py        # Tool human-in-the-loop (interrupt)
│           └── duckduckgo_search.py
├── models/                  # SQLModel ORM models (bảng DB)
│   ├── base.py              # Declarative base + mixins dùng chung
│   ├── database.py          # Re-export các model (registry để Alembic autogenerate)
│   ├── user.py
│   ├── session.py
│   └── thread.py
├── schemas/                 # Pydantic request/response + LangGraph state
│   ├── __init__.py          # Public exports (ChatRequest, ChatResponse, GraphState, Token...)
│   ├── base.py              # BaseResponse envelope dùng chung
│   ├── auth.py              # Token...
│   ├── chat.py              # ChatRequest, ChatResponse, Message, StreamResponse
│   └── graph.py             # GraphState — schema state của LangGraph (TypedDict/Pydantic)
├── services/                # Business logic (singleton instance ở cuối module)
│   ├── database.py          # CRUD user/session — instance: database_service
│   ├── memory.py            # mem0 AsyncMemory (semantic memory + cache) — instance: memory_service
│   ├── session_naming.py    # Sinh title session bằng LLM ở background task
│   └── llm/
│       ├── __init__.py      # Export LLMRegistry, LLMService, llm_service singleton
│       ├── registry.py      # LLMRegistry: catalog model + thứ tự fallback
│       └── service.py       # LLMService: retry (tenacity), fallback vòng tròn có time-bound
└── utils/
    ├── auth.py              # Helper password/JWT
    ├── graph.py             # Message utils: dump_messages, prepare_messages, process_llm_response
    ├── sanitization.py      # Làm sạch input
    └── tasks.py             # Background task helper (create_background_task)

evals/                       # Framework eval LLM-as-judge (dựa trên Langfuse traces)
├── main.py, evaluator.py, helpers.py, schemas.py
└── metrics/prompts/         # Mỗi metric 1 file .md: hallucination, relevancy, helpfulness,
                             #   conciseness, toxicity

alembic/                     # DB migrations (env.py, versions/)
scripts/                     # build-docker.sh, docker-entrypoint.sh, set_env.sh
grafana/ + prometheus/       # Observability stack (dashboards JSON, prometheus.yml)
docs/                        # architecture.md, configuration.md, database.md, docker.md,
                             #   evaluation.md, getting-started.md, llm-service.md,
                             #   memory.md, observability.md, authentication.md
.github/workflows/           # ci.yaml, deploy.yaml
Makefile                     # install / dev / lint / format / typecheck / eval / migrate / docker-up
AGENTS.md, CLAUDE.md         # Convention docs cho AI agent làm việc trong repo (rất đáng học)
.cursor/rules/               # Rules cho Cursor
pyproject.toml               # uv.lock đi kèm — quản lý deps bằng uv
Dockerfile, docker-compose.yml, .env.example, .pre-commit-config.yaml
```

## 2. Trách nhiệm từng lớp

| Lớp | Vai trò | Quy tắc |
|---|---|---|
| `app/api/v1/` | Route handlers thuần HTTP | Chỉ parse request → gọi service/agent → trả response. Không chứa logic nghiệp vụ |
| `app/core/` | Hạ tầng dùng chung | Config, logging, middleware, observability, prompts, agent graph |
| `app/models/` | Định nghĩa bảng DB (SQLModel) | Chỉ schema ORM, không logic |
| `app/schemas/` | Contract I/O | Pydantic req/res **và** LangGraph `GraphState` — mọi DTO tập trung 1 chỗ |
| `app/services/` | Business logic | Singleton instance ở mỗi module (`database_service`, `memory_service`, `llm_service`), init trong `lifespan` |
| `app/utils/` | Helper thuần | Không state, không I/O nặng |

## 3. Pattern đáng học nhất từ template

1. **`lifespan` pre-warm** (`app/main.py:41-79`): tạo graph + connection pool + memory ngay lúc startup → request đầu tiên không chịu cold-start. Cleanup đối xứng lúc shutdown.
2. **Router aggregation** (`app/api/v1/api.py`): 1 file include toàn bộ sub-router với prefix + tags. Thêm endpoint mới = thêm 1 dòng.
3. **LLM Registry + Service tách riêng**: `registry.py` chỉ khai báo catalog/fallback; `service.py` xử lý retry + fallback theo vòng tròn, toàn bộ loop bị bound bởi `asyncio.wait_for(timeout)` — không treo vô hạn.
4. **Prompts là file `.md`**: đọc 1 lần lúc load module, cache vào RAM; mỗi request chỉ `.format()` — không I/O lúc runtime. Sửa prompt không cần đụng code.
5. **GraphState nằm trong `schemas/`**: state của LangGraph là DTO rõ ràng, export public qua `schemas/__init__.py`.
6. **Tools đăng ký tập trung**: `core/langgraph/tools/__init__.py` export list `tools`; graph bind 1 lần lúc init (`llm_service.bind_tools(tools)`).
7. **Singleton service + module-level instance**: pattern `x_service = XService()` ở cuối module, import trực tiếp mọi nơi — đơn giản hơn DI container.
8. **Health check thật**: `/health` ping DB, trả `503` khi DB down để load balancer loại instance.
9. **`evals/` riêng biệt**: metric đo bằng file `.md` (prompt chấm điểm) — thêm metric mới không sửa code eval.
10. **Convention docs trong repo**: `AGENTS.md`/`CLAUDE.md` ghi rõ rule (import top-of-file, structlog lowercase, tenacity retry, rate limit mọi route...) — agent/kỹ sư mới vào đều theo 1 chuẩn.

## 4. Mapping: project hiện tại → template

| Hiện tại (`src/…`) | Đích theo template |
|---|---|
| `main.py` | `app/main.py` (thêm lifespan pre-warm) |
| `web/controller/chat_controller.py` | `app/api/v1/chatbot.py` |
| `web/controller/corpus_controller.py` | `app/api/v1/corpus.py` (mới, cùng pattern) |
| `web/controller/health_controller.py` | `/health` trong `app/main.py` hoặc `api/v1/api.py` |
| `web/middleware/*` | `app/core/middleware.py` (gộp 1 file hoặc giữ package đều được) |
| `web/deps.py` | `app/api/deps.py` (đặt cạnh routes) |
| `config/settings.py` | `app/core/config.py` |
| `config/prompts.py` | `app/core/prompts/*.md` + loader |
| `model/req/*`, `model/res/*` | `app/schemas/chat.py`, `corpus.py`, `base.py` |
| `core/crag/graph.py` + `nodes.py` | `app/core/langgraph/graph.py` (+ `nodes.py` tách riêng nếu node nhiều) |
| `core/crag/state.py` | `app/schemas/graph.py` (`GraphState`) |
| `core/crag/agent_engine.py` | Vào `app/core/langgraph/graph.py` (wrapper class) hoặc giữ file riêng cạnh graph |
| `tools/search_tool.py` | `app/core/langgraph/tools/search_documents.py` |
| `core/models/factory.py`, `chat_model.py` | `app/services/llm/registry.py` + `service.py` |
| `core/models/embeddings.py`, `reranker.py` | `app/services/rag/` (mới — template không có lớp RAG riêng) |
| `core/rag/pipeline.py`, `fusion.py`, `context_builder.py` | `app/services/rag/pipeline.py`, `fusion.py`, `context.py` |
| `core/rag/types.py` | `app/schemas/graph.py` hoặc `schemas/rag.py` |
| `core/grounding/verifier.py` | `app/services/grounding.py` |
| `core/session/session_manager.py`, `analyzer.py` | `app/services/memory.py` (giữ nguyên impl, thay tên slot) |
| `core/database/vector_store.py`, `assets.py` | `app/services/vector_store.py`, `assets.py` |
| `core/security.py` | Tách: `app/utils/auth.py` (JWT/prompt-injection) + `app/core/limiter.py` |
| `core/container.py` | `app/main.py` lifespan + module-level singleton (template không dùng container) |
| `core/router.py` | `app/core/router.py` hoặc `app/utils/router.py` |
| `core/agent.py` | `app/core/langgraph/__init__.py` (factory) hoặc trong `chatbot.py` |
| `core/interfaces/*` | Template không có lớp này — gộp interface vào `services/`/`schemas/` (tuỳ chọn giữ nếu muốn DI sạch) |
| `core/exception/errors.py` | `app/core/errors.py` + đăng ký handler trong `main.py` (template dùng `HTTPException`) |
| `infra/retrieval.py` | `app/services/rag/retrieval.py` |
| `infra/corpus_pipeline.py` | `app/services/ingestion.py` |
| `infra/section_store.py` | `app/services/sections.py` |
| `infra/postgres_session_store.py` | `app/services/database.py` (CRUD) / `app/models/` nếu có ORM |
| `service/chat_service.py` | `app/services/chat.py` |
| `service/corpus_service.py`, `task_tracker.py` | `app/services/corpus.py`, `tasks.py` |
| `util/*` | `app/utils/*` |
| `data_pipeline.ipynb` | `scripts/ingest.py` |
| `tests/` | Giữ nguyên; cân nhắc tách `evals/` từ `util/retrieval_metrics.py` |

## 5. Cấu trúc đích đề xuất cho project RAG này

Giữ khung của template, thêm lớp riêng cho RAG (điểm template không có):

```
app/
├── main.py                     # lifespan pre-warm: graph + checkpointer + vector store client
├── api/
│   ├── deps.py
│   └── v1/
│       ├── api.py              # aggregation: chat + corpus routers
│       ├── chat.py
│       └── corpus.py
├── core/
│   ├── config.py
│   ├── logging.py
│   ├── middleware.py
│   ├── limiter.py
│   ├── errors.py
│   ├── observability.py        # (tuỳ chọn) Langfuse — hiện đang dùng langsmith @traceable
│   ├── prompts/                # *.md: system, contextualize, hyde, graders...
│   └── langgraph/
│       ├── graph.py            # CRAG StateGraph (retrieve -> grade -> generate -> grade -> refine)
│       ├── nodes.py
│       └── tools/
│           ├── __init__.py
│           └── search_documents.py
├── models/                     # Chỉ cần nếu chuyển sang SQLModel/Alembic
├── schemas/
│   ├── __init__.py
│   ├── base.py
│   ├── chat.py
│   ├── corpus.py
│   └── graph.py                # CRAGState
├── services/
│   ├── llm/                    # registry.py + service.py (từ core/models/factory)
│   ├── rag/                    # pipeline.py, fusion.py, context.py, retrieval.py
│   ├── ingestion.py            # từ infra/corpus_pipeline.py
│   ├── chat.py                 # từ service/chat_service.py
│   ├── corpus.py
│   ├── grounding.py            # từ core/grounding/verifier.py
│   ├── memory.py               # SessionManager + ConversationAnalyzer (giữ impl hiện tại)
│   ├── vector_store.py         # từ core/database/vector_store.py
│   ├── assets.py
│   ├── sections.py
│   └── database.py
└── utils/                      # fusion, corpus_util, string_util, retrieval_metrics, tasks
evals/                          # (tuỳ chọn) phát triển từ retrieval_metrics.py
scripts/ingest.py               # thay data_pipeline.ipynb
```

## 6. Thứ tự refactor gợi ý (rủi ro thấp → cao)

1. **Prompts → `core/prompts/*.md`** + loader cache lúc startup. Không đổi logic, test xanh ngay.
2. **Gộp `model/req+res` → `schemas/`**. Chỉ đổi import path.
3. **`web/controller` → `api/v1` + aggregation `api.py`; `web/middleware` → `core/middleware.py`**. Đổi import + prefix route giữ nguyên.
4. **`core/crag` → `core/langgraph`** (graph/nodes/tools), `state` → `schemas/graph.py`.
5. **`core/models/factory` → `services/llm`** (registry + service). Đây là chỗ template mạnh nhất — đáng học cách fallback time-bounded.
6. **Tách `infra/` → `services/`** (retrieval, ingestion, vector_store) và `service/` → `services/`.
7. **`main.py` lifespan pre-warm** graph/checkpointer theo pattern template.
8. **(Phase riêng, tốn kém nhất)** Chuyển sync → async toàn bộ + `AsyncPostgresSaver` + SQLModel/Alembic. Chỉ làm khi thật sự cần scale/concurrent; cấu trúc thư mục không bắt buộc phần này.

## 7. Cảnh báo khi áp dụng

- **Lệch phiên bản**: template dùng `langchain>=1.0.5`, `langgraph>=1.0.2`, Python ≥3.13. Kiểm tra version hiện tại trước khi copy pattern (`AsyncPostgresSaver`, `Command`, structured output API có thể khác).
- **Sync vs async**: template async 100% (Qdrant async client, `aget_state`...). Project hiện tại sync (Qdrant sync client trong `corpus_pipeline.py`, pipeline sync). Chuyển async là refactor lớn nhất — tách thành phase riêng, đừng gộp với đổi cấu trúc.
- **Không copy nguyên thành phần không cần**: mem0 memory (đã có `SessionManager` tốt), tool `duckduckgo_search` (thay bằng `search_documents`), dependency Supabase, auth JWT (chỉ thêm nếu có nhu cầu), Grafana/Prometheus (tuỳ chọn — hiện bạn dùng langsmith `@traceable`).
- **Giữ lại điểm mạnh riêng của bạn** mà template không có: CRAG graph nhiều node (thay vì 2-node chat/tool), parent-child chunk expansion, HyDE fallback theo confidence gate, grounding verifier + Self-RAG refine. Template chỉ nên là **khung thư mục + conventions**, không thay nghiệp vụ RAG.
- **Đừng refactor big-bang**: làm theo từng bước ở mục 6, chạy tests sau mỗi bước. Đổi tên thư mục hàng loạt 1 lần = mất dấu vết git history và khó rollback.

