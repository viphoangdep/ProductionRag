"""Chat request/response schemas."""
from pydantic import BaseModel, Field


class ChatQueryRequest(BaseModel):
    model_config = {"extra": "forbid"}

    query: str = Field(min_length=1)
    user_id: str = Field(
        default="default_user",
        description="ID người dùng cho multi-user session management.",
    )
    session_id: str | None = Field(
        default=None,
        description="ID phiên hội thoại. Nếu không truyền, hệ thống tự sinh session mới.",
    )
    clear_history: bool = Field(
        default=False,
        description="Nếu True, xóa toàn bộ lịch sử trước đó của session_id này.",
    )
    role: str | None = None  # ponytail: chưa enforce, forward vào context chờ RBAC


class TableRef(BaseModel):
    """Shape đúng như tables_metadata.json + rows đọc từ CSV."""

    table_id: str
    page_no: int | None = None
    csv: str | None = None
    html: str | None = None
    doc_item_ref: str | None = None
    rows: list[list[str]] = []


class ImageRef(BaseModel):
    """Shape đúng như images_metadata.json (image_id là id tra ảnh qua API)."""

    image_id: str
    file: str | None = None
    page_no: int | None = None
    match: str | None = None  # "exact" | "bbox" - cách ảnh gắn vào chunk
    doc_item_ref: str | None = None


class Citation(BaseModel):
    """Mirror metadata chunk đã lưu (chunks_metadata.json) + điểm rerank."""

    chunk_id: str
    chunk_index: int | None = None
    source_file: str | None = None
    parent_id: str | None = None
    parent_title: str | None = None
    section_id: str | None = None
    section_title: str | None = None
    section_path: str | None = None
    ancestor_ids: list[str] = []
    depth: int = 0
    page_nos: list[int] = []
    rerank_score: float
    tables: list[TableRef] = []
    images: list[ImageRef] = []
    is_cited: bool = False


class ChatQueryResponse(BaseModel):
    session_id: str = ""
    user_id: str = "default_user"
    answer: str
    query_norm: str
    standalone_query: str | None = None
    is_new_topic: bool = True
    is_grounded: bool = True
    grounding_score: float | None = None
    cited_chunk_ids: list[str] = []
    unsupported_claims: list[str] = []
    paraphrases: list[str] = []
    citations: list[Citation] = []
