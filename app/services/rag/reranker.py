"""Factory reranker model (CrossEncoder). Re-exports from unified factory."""
from app.services.llm.factory import create_reranker_model

__all__ = ["create_reranker_model"]
