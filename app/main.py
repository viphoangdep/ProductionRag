"""FastAPI entrypoint. Mọi wiring nằm ở web/deps.py — main chỉ lắp router + middleware."""
import os
from pathlib import Path
from dotenv import load_dotenv

# Tự động nạp .env sớm nhất
load_dotenv(Path(__file__).resolve().parent / ".env")

# Suppress trước mọi import ML: TF/oneDNN/absl/tokenizers ồn lúc import CrossEncoder.
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import warnings
warnings.filterwarnings("ignore", message=".*sparse_softmax_cross_entropy.*")

import logging
# uvicorn chỉ config logger của nó; không có dòng này thì log INFO của
# "ai-service" lan lên root (không handler) rồi rơi mất -> không thấy gì.
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")

from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.core.config import settings
from app.core.errors import AppError
from app.api.v1.api import api_router
from app.core.middleware.exception_handler import app_error_handler, app_exception_handler
from app.core.middleware.logging_middleware import LoggingMiddleware
from app.core.middleware.payload_size_middleware import PayloadSizeLimitMiddleware
from app.core.middleware.rate_limit_middleware import RateLimitMiddleware
from app.core.middleware.timeout_middleware import TimeoutMiddleware


@asynccontextmanager
async def lifespan(app: FastAPI):
    from app.api import deps  # lazy: sau khi env suppress đã set

    deps.warmup()  # fail-fast: lỗi là crash để biết đường fix
    try:
        yield
    finally:
        deps.close()  # đóng client vector store


def create_app() -> FastAPI:
    app = FastAPI(title="ai-service", lifespan=lifespan)
    app.add_middleware(LoggingMiddleware)
    app.add_middleware(PayloadSizeLimitMiddleware, max_size_bytes=settings.max_upload_size_bytes)
    app.add_middleware(RateLimitMiddleware)
    app.add_middleware(TimeoutMiddleware)
    app.add_exception_handler(AppError, app_error_handler)
    app.add_exception_handler(Exception, app_exception_handler)
    app.include_router(api_router)
    return app


app = create_app()
