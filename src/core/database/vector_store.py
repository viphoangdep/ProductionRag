"""Vector store gateway: manages QdrantClient lifecycle and langchain-qdrant store."""
from __future__ import annotations

from typing import Any

from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode
from qdrant_client import QdrantClient


class VectorStore:
    """Vector store (Qdrant) wrapper leveraging langchain-qdrant hybrid mode."""

    def __init__(self, url: str, collection: str, embedding: Any):
        self.client = QdrantClient(url)
        self.store = QdrantVectorStore(
            client=self.client,
            collection_name=collection,
            embedding=embedding,
            sparse_embedding=FastEmbedSparse(model_name="Qdrant/bm25"),
            retrieval_mode=RetrievalMode.HYBRID,
            vector_name="dense",
            sparse_vector_name="sparse",
            content_payload_key="page_content",
            metadata_payload_key="metadata",
        )

    def as_retriever(self, k: int = 10, filter: Any = None, **kwargs: Any):
        """Return native LangChain VectorStoreRetriever with hybrid search enabled."""
        search_kwargs = {"k": k, **kwargs}
        if filter is not None:
            search_kwargs["filter"] = filter
        return self.store.as_retriever(search_kwargs=search_kwargs)

    def close(self) -> None:
        """Close client connection on app shutdown."""
        self.client.close()
