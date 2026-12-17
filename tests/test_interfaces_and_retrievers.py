"""Tests for core interfaces (BaseRetriever, BaseReranker, etc.) and provider interchangeability."""
from __future__ import annotations

import pytest
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.documents import Document
from langchain_core.documents.compressor import BaseDocumentCompressor
from langchain_core.retrievers import BaseRetriever
from langchain_core.stores import BaseStore

from app.core.interfaces.asset_store import BaseAssetStore
from app.core.interfaces.expander import BaseQueryExpander
from app.core.interfaces.verifier import BaseGroundingVerifier
from app.services.rag.pipeline import RAGPipeline
from app.services.rag.types import RAGRuntimeContext, SearchFilter
from app.services.rag.retrieval import CrossEncoderReranker, QdrantRetriever, WeaviateRetriever


class DummyStore:
    def __init__(self, docs=None):
        self.docs = docs or [
            Document(page_content="Content 1", metadata={"chunk_id": "c1", "parent_id": "p1"}),
            Document(page_content="Content 2", metadata={"chunk_id": "c2", "parent_id": "p1"}),
        ]

    def similarity_search_with_score(self, query, k, **kwargs):
        return [(d, 0.85) for d in self.docs[:k]]


class DummyAssets:
    def resolve_for_chunk(self, metadata, max_rows=50):
        return {"images": [], "tables": []}

    def image_bytes(self, image_id):
        return (b"fake_image", "image/png")


class DummySections:
    nodes = {}

    def resolve(self, name):
        return "sec_1"

    def depth_of(self, doc):
        return 1

    def subtree_filter(self, node_id):
        return SearchFilter(node_id=node_id)


class DummyReranker(BaseDocumentCompressor):
    def rerank(self, query: str, docs: list[Document]) -> list[tuple[Document, float]]:
        return [(d, 0.9 - i * 0.1) for i, d in enumerate(docs)]

    def compress_documents(self, documents, query, callbacks=None):
        scored = self.rerank(query, list(documents))
        return [doc for doc, _ in scored]


def test_interfaces_are_abstract():
    with pytest.raises(TypeError):
        BaseRetriever()  # type: ignore

    with pytest.raises(TypeError):
        BaseDocumentCompressor()  # type: ignore

    with pytest.raises(TypeError):
        BaseStore()  # type: ignore

    with pytest.raises(TypeError):
        BaseAssetStore()  # type: ignore

    with pytest.raises(TypeError):
        BaseQueryExpander()  # type: ignore

    with pytest.raises(TypeError):
        BaseGroundingVerifier()  # type: ignore

    with pytest.raises(TypeError):
        BaseChatMessageHistory()  # type: ignore


def test_qdrant_retriever_subclasses_base_retriever():
    retriever = QdrantRetriever(DummyStore())
    assert isinstance(retriever, BaseRetriever)


def test_weaviate_retriever_subclasses_base_retriever():
    retriever = WeaviateRetriever(DummyStore())
    assert isinstance(retriever, BaseRetriever)


def test_weaviate_filter_translation():
    retriever = WeaviateRetriever(DummyStore())

    # Empty filter
    assert retriever._translate_filter(None) is None

    # Filter with node_id and metadata
    f = SearchFilter(node_id="section_42", metadata={"source_file": "manual.pdf"})
    w_filter = retriever._translate_filter(f)
    assert w_filter is not None
    assert w_filter["operator"] == "And"
    assert len(w_filter["operands"]) == 2

    # Check node condition (Or across section_id and ancestor_ids)
    or_cond = w_filter["operands"][0]
    assert or_cond["operator"] == "Or"
    assert or_cond["operands"][0]["valueText"] == "section_42"


def test_weaviate_retriever_search_executes():
    retriever = WeaviateRetriever(DummyStore())
    f = SearchFilter(node_id="sec_1")
    results = retriever.search("query", k=2, filter=f)
    assert len(results) == 2
    assert results[0][0].page_content == "Content 1"


def test_pipeline_swaps_retriever_seamlessly():
    """Verify RAGPipeline runs with WeaviateRetriever and custom BaseReranker without modifying any pipeline code."""
    weaviate_retriever = WeaviateRetriever(DummyStore())
    custom_reranker = DummyReranker()
    assets = DummyAssets()
    sections = DummySections()

    ctx = RAGRuntimeContext(
        retriever=weaviate_retriever,
        reranker=custom_reranker,
        assets=assets,
        sections=sections,
        cfg={"evidence_top1_thr": 0.5, "evidence_mean_thr": 0.3},
    )

    context_str, artifact = RAGPipeline.execute(
        query="test query for weaviate",
        section="chapter 1",
        metadata={"category": "spec"},
        ctx=ctx,
    )

    assert "Content 1" in context_str
    assert artifact["branch"] == "direct"
    assert len(artifact["citations"]) > 0
    assert artifact["citations"][0]["chunk_id"] == "c1"


def test_direct_langchain_base_inheritance():
    """Verify concrete classes inherit directly from standard LangChain Base classes with no wrappers."""
    from langchain_core.chat_history import BaseChatMessageHistory
    from langchain_core.documents.compressor import BaseDocumentCompressor
    from langchain_core.retrievers import BaseRetriever as LCBaseRetriever
    from langchain_core.stores import BaseStore
    from app.services.memory import SessionManager
    from app.services.postgres_session_store import PostgresSessionStore
    from app.services.sections import SectionStore

    assert QdrantRetriever.__bases__ == (LCBaseRetriever,)
    assert WeaviateRetriever.__bases__ == (LCBaseRetriever,)
    assert CrossEncoderReranker.__bases__ == (BaseDocumentCompressor,)
    assert SectionStore.__bases__ == (BaseStore,)
    assert SessionManager.__bases__ == (BaseChatMessageHistory,)
    assert PostgresSessionStore.__bases__ == (BaseChatMessageHistory,)


def test_retriever_and_reranker_langchain_delegation():
    """Verify LangChain's abstract methods are directly implemented on concrete subclasses."""
    retriever = WeaviateRetriever(DummyStore())
    docs = retriever._get_relevant_documents("test query")
    assert len(docs) == 2
    assert docs[0].page_content == "Content 1"

    reranker = CrossEncoderReranker(reranker=type("MockCE", (), {"predict": lambda s, p: [0.8, 0.9]})())
    comp_docs = reranker.compress_documents(docs, "test query")
    assert len(comp_docs) == 2
    assert comp_docs[0].page_content == "Content 2"


def test_section_store_base_store_methods():
    """Verify SectionStore implements BaseStore KV methods directly."""
    from app.services.sections import SectionStore

    store = SectionStore(nodes={"a": 1, "b": 2})
    assert store.mget(["a", "b", "c"]) == [1, 2, None]
    store.mset([("c", 3)])
    assert store.mget(["c"]) == [3]
    assert set(store.yield_keys()) == {"a", "b", "c"}
    store.mdelete(["a"])
    assert store.mget(["a"]) == [None]


def test_session_manager_base_chat_message_history_methods():
    """Verify SessionManager conforms fully to LangChain BaseChatMessageHistory methods."""
    from app.services.memory import SessionManager
    from langchain_core.messages import AIMessage, HumanMessage

    sm = SessionManager()
    assert sm.messages == []

    sm.add_user_message("Hello from user")
    sm.add_ai_message("Hello from AI")
    assert len(sm.messages) == 2
    assert isinstance(sm.messages[0], HumanMessage)
    assert sm.messages[0].content == "Hello from user"
    assert isinstance(sm.messages[1], AIMessage)
    assert sm.messages[1].content == "Hello from AI"

    # Test bulk add_messages
    sm.add_messages([HumanMessage(content="Another turn")])
    assert len(sm.messages) == 3

    # Test clear
    sm.clear()
    assert sm.messages == []


def test_postgres_session_store_base_chat_message_history_methods():
    """Verify PostgresSessionStore implements BaseChatMessageHistory methods directly."""
    from unittest.mock import MagicMock, patch
    from app.services.postgres_session_store import PostgresSessionStore
    from langchain_core.messages import HumanMessage

    with patch("app.services.postgres_session_store.psycopg.connect") as mock_connect:
        mock_conn = MagicMock()
        mock_connect.return_value = mock_conn

        store = PostgresSessionStore(
            connection_string="postgresql://dummy:5432/dummy",
            auto_create_tables=False,
        )

        with patch("app.services.postgres_session_store.PostgresChatMessageHistory") as mock_pg_hist_cls:
            mock_hist_inst = MagicMock()
            mock_hist_inst.messages = [HumanMessage(content="PG message")]
            mock_pg_hist_cls.return_value = mock_hist_inst

            # messages property
            assert len(store.messages) == 1
            assert store.messages[0].content == "PG message"

            # add_messages
            store.add_user_message("Hello PG")
            mock_hist_inst.add_messages.assert_called()

            # clear
            with patch.object(store, "reset_session", return_value=True) as mock_reset:
                store.clear()
                mock_reset.assert_called_once_with(session_id="default_session")


def test_domain_interface_modules_isolated_imports():
    """Verify domain-specific port modules can be imported independently without cross-leakage."""
    import app.core.interfaces.asset_store as m_asset
    import app.core.interfaces.expander as m_expander
    import app.core.interfaces.router as m_router
    import app.core.interfaces.verifier as m_verifier

    assert hasattr(m_router, "BaseQueryRouter")
    assert hasattr(m_router, "QueryIntent")
    assert hasattr(m_router, "RouteDecision")
    assert hasattr(m_verifier, "BaseGroundingVerifier")
    assert hasattr(m_expander, "BaseQueryExpander")
    assert hasattr(m_asset, "BaseAssetStore")



