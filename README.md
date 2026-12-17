# AI-Service — Enterprise RAG & Agent Architecture (FastAPI + LangChain + LangGraph)

Enterprise-grade RAG and Autonomous Agent backend built with **FastAPI**, **LangChain**, and **LangGraph**. Features Corrective RAG (CRAG), Self-RAG reflection, Qdrant Hybrid Search (Dense + BM25 Sparse), Reciprocal Rank Fusion (RRF), Hierarchical Section Tree Expansion, CrossEncoder reranking, and Grounding verification.

---

## 1. System Architecture

The service adopts a **Ports & Adapters (Hexagonal)** clean architecture layered into API, Application Use-Cases, Domain/Graph Workflows, and Infrastructure Adapters.

```mermaid
graph TD
    Client[Client / Frontend] -->|HTTP POST /api/v1/chat/query| API[FastAPI Web Layer]
    API --> Deps[Dependencies & DI]
    Deps --> ChatService[ChatService Use-Case]

    subgraph Chat Lifecycle & LangGraph State Machine
        ChatService --> Safety[1. Security & Prompt Injection Guard]
        Safety --> Contextualizer[2. Multi-turn Contextualization]
        Contextualizer --> AgentEngine[3. Agent Engine Runtime]
        
        subgraph LangGraph CRAG StateGraph
            AgentEngine --> RetrieveNode[Node: Retrieve Documents]
            RetrieveNode --> GradeNode{Node: Grade Documents}
            GradeNode -->|Irrelevant + Retry| RewriteNode[Node: Rewrite Query]
            RewriteNode --> RetrieveNode
            GradeNode -->|Relevant| GenerateNode[Node: Generate Answer]
            GenerateNode --> GradeGenNode{Node: Grade Generation}
            GradeGenNode -->|Hallucination + Retry| RefineNode[Node: Refine Answer]
            RefineNode --> GradeGenNode
            GradeGenNode -->|Grounded| GraphEnd((StateGraph END))
        end

        GraphEnd --> Verifier[4. Grounding & Citation Alignment]
        Verifier --> SessionStore[5. Session Persistence]
    end

    RetrieveNode --> HybridSearch[Qdrant Hybrid Search]
    RetrieveNode --> Reranker[CrossEncoder Reranker]
    RetrieveNode --> SectionTree[Hierarchical Section Store]
    SessionStore --> SessionBackend[(Memory / PostgreSQL)]
```

---

## 2. Directory Layout & Module Responsibilities

```
src/
├── main.py                     # FastAPI application entrypoint & ASGI middleware pipeline
├── config/
│   ├── settings.py             # Pydantic Settings (v2): models, tiers, paths, thresholds
│   └── prompts.py              # System prompts, HyDE, CRAG, Grounding & Context Analyzer prompts
├── core/                       # Core domain & workflow logic
│   ├── agent.py                # Agent Engine factory (ReAct vs LangGraph StateGraph)
│   ├── container.py            # Composition root / Bean initialization
│   ├── router.py               # Semantic query intent classification & dynamic model routing
│   ├── security.py             # Prompt injection detector & tool call budget tracker
│   ├── crag/                   # LangGraph StateGraph (Corrective RAG & Self-RAG)
│   │   ├── state.py            # CRAGState schema (TypedDict with message & pipeline keys)
│   │   ├── nodes.py            # Testable LangGraph nodes (retrieve, grade, rewrite, generate)
│   │   ├── graph.py            # StateGraph builder and conditional edge definitions
│   │   └── agent_engine.py     # Clean wrapper adapting StateGraph to standard agent interface
│   ├── rag/                    # Pure RAG algorithms & retrieval pipeline
│   │   ├── fusion.py           # Canonical RRF fusion, parent aggregation & evidence gating
│   │   ├── pipeline.py         # Two-stage retrieval, HyDE expansion & citation packing
│   │   ├── context_builder.py  # Context formatting & section tree depth resolution
│   │   └── types.py            # Typed dataclasses for search filters and runtime context
│   ├── models/                 # Model factories
│   │   └── factory.py          # Unified factory for Chat LLMs, Embeddings & Rerankers
│   ├── grounding/
│   │   └── verifier.py         # Anti-hallucination evaluator & citation cross-referencing
│   ├── session/
│   │   ├── analyzer.py         # History-aware topic continuation & standalone query rewriter
│   │   └── session_manager.py  # In-memory multi-turn session store with TTL & LRU eviction
│   ├── interfaces/             # Abstract ports / contracts decomposed by domain
│   │   ├── retriever.py        # BaseRetriever port interface
│   │   ├── reranker.py         # BaseReranker / BaseDocumentCompressor port interface
│   │   ├── stores.py           # Domain stores port module (BaseStore, BaseSessionStore, BaseAssetStore)
│   │   ├── router.py           # BaseQueryRouter, QueryIntent, RouteDecision
│   │   ├── verifier.py         # BaseGroundingVerifier port interface
│   │   ├── expander.py         # BaseQueryExpander port interface
│   │   └── asset_store.py      # BaseAssetStore port interface
│   └── exception/
│       └── errors.py           # Domain AppError and ErrorCode definitions
├── infra/                      # External infrastructure adapters
│   ├── retrieval.py            # Qdrant adapter with ancestor filtering & CrossEncoder reranker
│   ├── section_store.py        # Hierarchical JSON section tree resolver
│   ├── postgres_session_store.py # Persistent PostgreSQL session store adapter
│   └── corpus_pipeline.py      # PDF parsing (Docling), chunking & Qdrant ingestion pipeline
├── service/                    # Application use-case services
│   ├── chat_service.py         # Primary orchestrator for chat conversations
│   ├── corpus_service.py       # Asynchronous PDF document upload & ingestion coordinator
│   └── task_tracker.py         # Thread-safe in-memory background task status tracker
├── model/                      # API Data Transfer Objects (DTOs)
│   ├── req/                    # Request models (ChatQueryRequest, CorpusBuildRequest)
│   └── res/                    # Response models (ChatQueryResponse, Citation, TableRef, ImageRef)
├── tools/                      # LangChain tool adapters
│   └── search_tool.py          # search_documents tool definition
└── web/                        # Web Presentation Layer
    ├── deps.py                 # FastAPI Depends providers
    ├── controller/             # FastAPI APIRouters (chat, corpus, health)
    └── middleware/             # ASGI middleware (logging, rate limit, timeout, payload size)
```

---

## 3. Developer Guide for New Contributors ("Followers")

### How to Switch Agent Engines
The application supports both a Tool-Calling ReAct agent and a LangGraph StateGraph (CRAG):
- Configure via `.env`:
  ```ini
  # Options: "react" or "stategraph"
  AGENT_ENGINE=stategraph
  ```

### How to Add a New LLM or Provider
Edit `.env` without modifying application code:
- Local Ollama:
  ```ini
  LLM_LV1=ollama:qwen2.5:3b
  LLM_LV2=ollama:qwen2.5:7b
  ```
- OpenAI:
  ```ini
  LLM_LV1=openai:gpt-4o-mini
  LLM_LV2=openai:gpt-4o
  OPENAI_API_KEY=sk-...
  ```

### How to Extend the LangGraph StateGraph
1. Define any new state fields in `src/core/crag/state.py`.
2. Implement your node function in `src/core/crag/nodes.py`.
3. Wire the node and conditional edges in `src/core/crag/graph.py`.

---

## 4. Quickstart

### Prerequisites
- Python >= 3.12
- Docker & Docker Compose

### 1. Launch Qdrant Vector Store
```powershell
docker compose up -d
```

### 2. Configure Environment
```powershell
cp src/.env.example src/.env
# Edit src/.env with your API keys if using cloud models
```

### 3. Run FastAPI Application
```powershell
cd src
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Interactive API documentation will be available at `http://localhost:8000/docs`.

### 4. Run Automated Test Suite
```powershell
# Run all unit and integration tests from repo root
python -m pytest tests -vv
```
