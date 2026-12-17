"""API v1 router aggregation: include toàn bộ sub-router tại 1 chỗ."""
from fastapi import APIRouter

from app.api.v1.chat import router as chat_router
from app.api.v1.corpus import router as corpus_router
from app.api.v1.health import router as health_router

api_router = APIRouter()

api_router.include_router(chat_router, tags=["Chat"])
api_router.include_router(corpus_router, tags=["Corpus"])
api_router.include_router(health_router, tags=["Health"])
