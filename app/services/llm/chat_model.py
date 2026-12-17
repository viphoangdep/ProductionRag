"""Factory chat model. Re-exports from unified factory."""
from app.services.llm.factory import create_chat_model, timeout_kwarg

__all__ = ["create_chat_model", "timeout_kwarg"]
