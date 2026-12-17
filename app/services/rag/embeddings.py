"""Factory embedding model. Re-exports from unified factory."""
from app.services.llm.factory import create_embeddings, timeout_kwarg

__all__ = ["create_embeddings", "timeout_kwarg"]
