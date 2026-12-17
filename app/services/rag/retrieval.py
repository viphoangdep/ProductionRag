"""Infra adapters: Qdrant, Weaviate, and CrossEncoder conforming to core interfaces and langchain-qdrant."""
from __future__ import annotations

import logging
from typing import Any, Sequence

from langchain_core.documents import Document
from langchain_core.documents.compressor import BaseDocumentCompressor
from langchain_core.retrievers import BaseRetriever
from qdrant_client import models

log = logging.getLogger("ai-service")


def build_ancestor_filter(node_id: str) -> models.Filter:
    """Qdrant filter lấy cả subtree (dùng kèm hybrid_search)."""
    return models.Filter(
        should=[
            models.FieldCondition(key="metadata.section_id", match=models.MatchValue(value=node_id)),
            models.FieldCondition(key="metadata.ancestor_ids", match=models.MatchValue(value=node_id)),
        ]
    )


def to_qdrant_filter(filter_spec: Any) -> models.Filter | None:
    """Translates provider-agnostic SearchFilter, dict, or models.Filter into Qdrant models.Filter."""
    if filter_spec is None:
        return None

    if isinstance(filter_spec, models.Filter):
        return filter_spec

    must_conditions = []
    should_conditions = []

    node_id = getattr(filter_spec, "node_id", None)
    if node_id:
        should_conditions.extend([
            models.FieldCondition(key="metadata.section_id", match=models.MatchValue(value=node_id)),
            models.FieldCondition(key="metadata.ancestor_ids", match=models.MatchValue(value=node_id)),
        ])

    meta = getattr(filter_spec, "metadata", None)
    if meta is None and isinstance(filter_spec, dict):
        meta = filter_spec
    elif meta is None:
        meta = {}

    for k, v in meta.items():
        must_conditions.append(models.FieldCondition(key=f"metadata.{k}", match=models.MatchValue(value=v)))

    if must_conditions and should_conditions:
        return models.Filter(must=must_conditions, should=should_conditions)
    if must_conditions:
        return models.Filter(must=must_conditions)
    if should_conditions:
        return models.Filter(should=should_conditions)
    return None


class QdrantRetriever(BaseRetriever):
    """Retriever adapter leveraging langchain-qdrant native hybrid search and LangChain interfaces."""

    model_config = {"arbitrary_types_allowed": True, "extra": "allow"}
    vector_store: Any = None

    def __init__(self, vector_store: Any, **kwargs: Any):
        super().__init__(vector_store=vector_store, **kwargs)

    def _get_relevant_documents(self, query: str, *, run_manager: Any = None) -> list[Document]:
        """Implement LangChain's abstract method by delegating to search()."""
        results = self.search(query, k=4)
        return [doc for doc, _ in results] if results and isinstance(results[0], tuple) else results

    def search(
        self,
        query: str,
        k: int,
        filter: Any = None,
        qdrant_filter: Any = None,
    ) -> list[tuple[Document, float]]:
        """Retrieve documents with relevance scores via native hybrid fusion."""
        active_filter = filter if filter is not None else qdrant_filter
        q_filter = to_qdrant_filter(active_filter)
        try:
            return self.vector_store.similarity_search_with_score(
                query=query,
                k=k,
                filter=q_filter,
                hybrid_fusion=models.FusionQuery(fusion=models.Fusion.DBSF),
            )
        except (TypeError, AttributeError):
            return self.vector_store.similarity_search_with_score(
                query=query,
                k=k,
                filter=q_filter,
            )

    def as_langchain_retriever(
        self,
        k: int = 10,
        filter: Any = None,
        search_type: str = "similarity",
    ):
        """Return native LangChain VectorStoreRetriever (Runnable) leveraging langchain-qdrant."""
        q_filter = to_qdrant_filter(filter)
        search_kwargs: dict[str, Any] = {"k": k}
        if q_filter is not None:
            search_kwargs["filter"] = q_filter
        if hasattr(self.vector_store, "as_retriever"):
            return self.vector_store.as_retriever(search_type=search_type, search_kwargs=search_kwargs)
        raise NotImplementedError("Underlying vector_store does not support as_retriever")

    def invoke(self, input: str, config: Any = None, **kwargs: Any) -> list[Document]:
        """LangChain Runnable compatibility: returns list of Document objects."""
        if kwargs.get("filter") is not None or kwargs.get("k") is not None:
            k = kwargs.get("k", 10)
            filter_spec = kwargs.get("filter")
            results = self.search(input, k=k, filter=filter_spec)
            return [doc for doc, _ in results] if results and isinstance(results[0], tuple) else results
        return super().invoke(input, config=config, **kwargs)


class WeaviateRetriever(BaseRetriever):
    """Retriever adapter for Weaviate vector database.

    Supports both langchain_weaviate.WeaviateVectorStore and direct Weaviate client collections.
    Translates provider-agnostic SearchFilter into Weaviate where filter.
    """

    model_config = {"arbitrary_types_allowed": True, "extra": "allow"}
    vector_store: Any = None
    alpha: float = 0.5

    def __init__(self, vector_store: Any, alpha: float = 0.5, **kwargs: Any):
        super().__init__(vector_store=vector_store, alpha=alpha, **kwargs)

    def _get_relevant_documents(self, query: str, *, run_manager: Any = None) -> list[Document]:
        """Implement LangChain's abstract method by delegating to search()."""
        results = self.search(query, k=4)
        return [doc for doc, _ in results] if results and isinstance(results[0], tuple) else results

    def _translate_filter(self, filter_spec: Any) -> dict | None:
        if filter_spec is None:
            return None
        if isinstance(filter_spec, dict) and "operator" in filter_spec:
            return filter_spec

        operands = []
        node_id = getattr(filter_spec, "node_id", None)
        if node_id:
            operands.append({
                "operator": "Or",
                "operands": [
                    {"path": ["metadata", "section_id"], "operator": "Equal", "valueText": str(node_id)},
                    {"path": ["metadata", "ancestor_ids"], "operator": "Equal", "valueText": str(node_id)},
                ],
            })

        meta = getattr(filter_spec, "metadata", None)
        if meta is None and isinstance(filter_spec, dict):
            meta = filter_spec
        elif meta is None:
            meta = {}

        for k, v in meta.items():
            operands.append({
                "path": ["metadata", k],
                "operator": "Equal",
                "valueText": str(v),
            })

        if len(operands) == 1:
            return operands[0]
        if len(operands) > 1:
            return {"operator": "And", "operands": operands}
        return None

    def search(self, query: str, k: int, filter: Any = None) -> list:
        where_filter = self._translate_filter(filter)
        if hasattr(self.vector_store, "similarity_search_with_score"):
            try:
                return self.vector_store.similarity_search_with_score(
                    query=query,
                    k=k,
                    where_filter=where_filter,
                    alpha=self.alpha,
                )
            except (TypeError, AttributeError):
                return self.vector_store.similarity_search_with_score(
                    query=query,
                    k=k,
                    where_filter=where_filter,
                )
        elif hasattr(self.vector_store, "search"):
            return self.vector_store.search(query=query, k=k, filter=where_filter)
        elif hasattr(self.vector_store, "similarity_search"):
            return self.vector_store.similarity_search(query=query, k=k, filter=where_filter)
        return []

    def invoke(self, input: str, config: Any = None, **kwargs: Any) -> list[Document]:
        """LangChain Runnable compatibility: returns list of Document objects."""
        if kwargs.get("filter") is not None or kwargs.get("k") is not None:
            k = kwargs.get("k", 4)
            results = self.search(input, k=k, filter=kwargs.get("filter"))
            return [doc for doc, _ in results] if results and isinstance(results[0], tuple) else results
        return super().invoke(input, config=config, **kwargs)


class CrossEncoderReranker(BaseDocumentCompressor):
    """Reranker adapter trên CrossEncoder model. Đổi ở core/container.py."""

    model_config = {"arbitrary_types_allowed": True, "extra": "allow"}
    reranker: Any = None

    def __init__(self, reranker: Any, **kwargs: Any):
        super().__init__(reranker=reranker, **kwargs)

    def rerank(self, query_norm: str, docs: list) -> list[tuple[Any, float]]:
        pairs = [(query_norm, d.page_content) for d in docs]
        scores = self.reranker.predict(pairs)
        return sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)

    def compress_documents(
        self,
        documents: Sequence[Document],
        query: str,
        callbacks: Any = None,
    ) -> Sequence[Document]:
        """Implement LangChain's abstract compression method by delegating to rerank()."""
        scored = self.rerank(query, list(documents))
        return [doc for doc, _ in scored]
