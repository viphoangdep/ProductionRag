"""Application Settings & Configuration.

Tất cả cấu hình được nạp tự động từ biến môi trường (OS environment) hoặc file `.env`
thông qua Pydantic Settings (v2) và SettingsConfigDict.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PKG_ROOT = Path(__file__).resolve().parents[1]   # src/
REPO_ROOT = PKG_ROOT.parent                        # repo root


class Settings(BaseSettings):
    """Cấu hình toàn hệ thống, tự động đọc từ .env và environment variables."""

    model_config = SettingsConfigDict(
        # Hỗ trợ tìm file .env tại cả thư mục src/ lẫn repo root
        env_file=(PKG_ROOT / ".env", REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- Vector Database (Qdrant) ---
    qdrant_url: str = Field(default="http://localhost:6333", description="URL kết nối tới Qdrant")
    ollama_url: str = Field(default="http://localhost:11434", description="URL kết nối tới Ollama local")
    collection: str = Field(default="rag_docs", description="Tên Qdrant collection chứa corpus tài liệu")

    # --- Embedding & Reranker Models ---
    embed_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        description="Spec embedding model, ví dụ: 'ollama:...' hoặc 'sentence-transformers/...'",
    )
    embed_api_key: str = Field(default="", description="API key cho embedding service nếu cần")
    embed_model_id: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        description="Model ID dùng cho fastembed / corpus pipeline",
    )
    reranker_model: str = Field(
        default="BAAI/bge-reranker-base",
        description="Spec reranker model (CrossEncoder), ví dụ: 'BAAI/bge-reranker-base' hoặc 'Qwen/...'",
    )

    # --- LLM Models & API Keys ---
    # Tier 1 (cheap/fast): HyDE paraphrases, query rewrite, chitchat
    llm_lv1: str = Field(
        default="openai:gpt-4o-mini",
        description="Model Tier 1: spec 'provider:model', ví dụ 'openai:gpt-4o-mini' hoặc 'ollama:qwen3:1.7b'",
    )
    llm_lv1_api_key: str = Field(default="", description="API key cho model Tier 1")

    # Tier 2 (strong): Final answer synthesis với tools RAG
    llm_lv2: str = Field(
        default="openai:gpt-4o",
        description="Model Tier 2: spec 'provider:model', ví dụ 'openai:gpt-4o' hoặc 'ollama:qwen3:1.7b'",
    )
    llm_lv2_api_key: str = Field(default="", description="API key cho model Tier 2")

    # API Keys dùng chung
    openai_api_key: str = Field(default="", description="OpenAI API Key")
    openrouter_api_key: str = Field(default="", description="OpenRouter API Key")
    llm_timeout: int = Field(default=60, description="Timeout gọi LLM (giây)")

    # --- RAG Retrieval & Fusion Pipeline ---
    n_paraphrases: int = Field(default=3, description="Số lượng câu hỏi viết lại cho HyDE")
    direct_k: int = Field(default=10, description="Top-k retrieval cho Stage 1 direct search")
    evidence_top1_thr: float = Field(default=0.5, description="Ngưỡng điểm top-1 để bypass HyDE")
    evidence_mean_thr: float = Field(default=0.3, description="Ngưỡng điểm trung bình để bypass HyDE")
    hyde_k: int = Field(default=10, description="Top-k retrieval cho mỗi query con trong HyDE")
    fused_k: int = Field(default=20, description="Số lượng chunk sau khi fuse bằng RRF")
    rrf_k: int = Field(default=60, description="Hằng số làm mịn rank trong RRF formula")
    top_parents: int = Field(default=3, description="Số lượng parent section được mở rộng")
    max_child_per_parent: int = Field(default=10, description="Số lượng chunk tối đa lấy từ mỗi parent section")
    top_n: int = Field(default=5, description="Số lượng chunk cuối cùng sau khi rerank")
    max_table_rows: int = Field(default=50, description="Số dòng tối đa hiển thị cho bảng biểu trích xuất")
    normalize_ws: bool = Field(default=True, description="Tự động chuẩn hóa khoảng trắng câu query")

    # --- Grounding & Hallucination Check ---
    enable_grounding_eval: bool = Field(default=True, description="Bật thẩm định trung thực chống ảo giác")
    grounding_score_threshold: float = Field(default=0.7, description="Điểm tin cậy tối thiểu để coi là grounded")

    # --- Session & Multi-turn History ---
    session_ttl_minutes: int = Field(default=60, description="Thời gian sống của session trong RAM (phút)")
    max_sessions: int = Field(default=1000, description="Số lượng session tối đa lưu trong RAM")
    max_history_turns: int = Field(default=6, description="Số message lịch sử tối đa giữ lại")
    session_store_backend: str = Field(default="memory", description="Backend lưu session: 'memory' hoặc 'postgres'")
    postgres_url: str = Field(
        default="postgresql://postgres:postgres@localhost:5432/rag_db",
        description="Chuỗi kết nối PostgreSQL nếu dùng postgres backend",
    )
    postgres_table_name: str = Field(default="langchain_chat_history", description="Tên bảng chat history trong Postgres")

    # --- Rate Limit, Timeouts & Security ---
    rate_limit_requests: int = Field(default=30, description="Số request tối đa trong 1 window")
    rate_limit_window_seconds: int = Field(default=60, description="Độ dài sliding window rate limit (giây)")
    request_timeout_seconds: int = Field(default=60, description="Timeout tối đa cho 1 request chat (giây)")
    enable_injection_guard: bool = Field(default=True, description="Chặn prompt injection & jailbreak patterns")
    tool_call_budget: int = Field(default=3, description="Số lần gọi search tool tối đa trong 1 lượt")

    # --- Agent Engine & StateGraph CRAG Settings ---
    agent_engine: str = Field(
        default="react",
        description="Loại agent engine: 'react' (Tool-calling ReAct agent) hoặc 'stategraph' (Self-Correction CRAG StateGraph)",
    )
    crag_max_retrieval_retries: int = Field(
        default=1,
        description="Số lần viết lại query và tìm kiếm lại tối đa trong CRAG StateGraph",
    )
    crag_max_generation_retries: int = Field(
        default=1,
        description="Số lần tự sửa câu trả lời bị ảo giác tối đa trong Self-RAG StateGraph",
    )
    crag_doc_relevance_threshold: float = Field(
        default=0.4,
        description="Ngưỡng điểm tương quan tối thiểu để coi chunk tài liệu là hữu ích trong StateGraph",
    )

    # --- Paths & Corpus Settings ---
    output_dir: str = Field(default="output", description="Thư mục chứa kết quả build corpus")
    docs_dir: str = Field(default="docs", description="Thư mục chứa tài liệu PDF đầu vào")
    max_upload_size_bytes: int = Field(default=1024 * 1024 * 1024, description="Kích thước upload tối đa (1GB)")
    chunk_max_tokens: int = Field(default=512, description="Kích thước chunk tối đa")
    text_batch: int = Field(default=4, description="Batch size khi trích xuất text PDF")

    # --- AWS S3 Storage ---
    skip_s3: bool = Field(default=False, description="Bỏ qua upload ảnh/bảng lên S3")
    aws_access_key_id: str = Field(default="", description="AWS Access Key")
    aws_secret_access_key: str = Field(default="", description="AWS Secret Key")
    aws_region: str = Field(default="", description="AWS Region")
    aws_s3_bucket: str = Field(default="", description="Tên S3 Bucket")

    # --- LangSmith Tracing ---
    langsmith_tracing: bool = Field(default=False, description="Bật LangSmith tracing")
    langsmith_endpoint: str = Field(default="https://api.smith.langchain.com", description="Endpoint LangSmith")
    langsmith_api_key: str = Field(default="", description="API key cho LangSmith")
    langsmith_project: str = Field(default="super-rag", description="Project name trên LangSmith")
    langsmith_agent_id: str = Field(default="", description="Agent ID cho LangSmith")
    langsmith_agent_environment: str = Field(default="production", description="Environment tag cho LangSmith")

    @property
    def docs_path(self) -> Path:
        """Thư mục chứa tài liệu PDF gốc."""
        p = Path(self.docs_dir)
        return p if p.is_absolute() else (REPO_ROOT / p)

    @property
    def output_path(self) -> Path:
        """Thư mục corpus luôn nằm tương đối theo REPO_ROOT nếu không phải đường dẫn tuyệt đối."""
        p = Path(self.output_dir)
        return p if p.is_absolute() else (REPO_ROOT / p)

    def model_post_init(self, __context: Any) -> None:
        """Tự động đồng bộ các API keys và tracing flags vào os.environ để SDKs nhận diện."""
        # 1. Fallback API keys cho LLM tiers nếu chưa set riêng
        if not self.llm_lv1_api_key:
            if self.openai_api_key and self.llm_lv1.startswith("openai:"):
                self.llm_lv1_api_key = self.openai_api_key
            elif self.openrouter_api_key and self.llm_lv1.startswith("openrouter:"):
                self.llm_lv1_api_key = self.openrouter_api_key

        if not self.llm_lv2_api_key:
            if self.openai_api_key and self.llm_lv2.startswith("openai:"):
                self.llm_lv2_api_key = self.openai_api_key
            elif self.openrouter_api_key and self.llm_lv2.startswith("openrouter:"):
                self.llm_lv2_api_key = self.openrouter_api_key

        # 2. Đẩy API keys vào os.environ cho các provider SDKs
        if self.openai_api_key:
            os.environ.setdefault("OPENAI_API_KEY", self.openai_api_key)
        if self.openrouter_api_key:
            os.environ.setdefault("OPENROUTER_API_KEY", self.openrouter_api_key)
        if self.aws_access_key_id:
            os.environ.setdefault("AWS_ACCESS_KEY_ID", self.aws_access_key_id)
        if self.aws_secret_access_key:
            os.environ.setdefault("AWS_SECRET_ACCESS_KEY", self.aws_secret_access_key)
        if self.aws_region:
            os.environ.setdefault("AWS_REGION", self.aws_region)

        # 3. Đồng bộ cấu hình LangSmith / LangChain sang os.environ
        if self.langsmith_tracing or os.environ.get("LANGSMITH_TRACING", "").lower() in ("true", "1"):
            os.environ["LANGCHAIN_TRACING_V2"] = "true"
            os.environ["LANGSMITH_TRACING"] = "true"
        if self.langsmith_api_key:
            os.environ.setdefault("LANGCHAIN_API_KEY", self.langsmith_api_key)
            os.environ.setdefault("LANGSMITH_API_KEY", self.langsmith_api_key)
        if self.langsmith_endpoint:
            os.environ.setdefault("LANGCHAIN_ENDPOINT", self.langsmith_endpoint)
            os.environ.setdefault("LANGSMITH_ENDPOINT", self.langsmith_endpoint)

        project = self.langsmith_project or self.langsmith_agent_id
        if project:
            os.environ.setdefault("LANGCHAIN_PROJECT", project)
            os.environ.setdefault("LANGSMITH_PROJECT", project)


settings = Settings()
