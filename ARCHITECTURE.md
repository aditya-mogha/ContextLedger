# Architecture: Agentic RAG Research Assistant

## Overview

This system implements a **Planner-Executor-Critic** agent pattern using LangGraph's `StateGraph`. It wraps three existing components (RAG retrieval, fine-tuned LLM, FastAPI deployment) into an autonomous research pipeline.

## System Diagram

```mermaid
graph TD
    subgraph "FastAPI Layer (Week 7)"
        A[POST /research] --> B[Content Filter]
        B --> C[Rate Limiter]
        C --> D[Agent Pipeline]
        D --> E[PII Redaction]
        E --> F[SQLite Logging]
        F --> G[SSE Stream Response]
    end

    subgraph "LangGraph Agent"
        D --> P[Planner Node]
        P --> X[Executor Node]
        X --> CR[Critic Node]
        CR -->|needs_revision| X
        CR -->|accepted| G
    end

    subgraph "RAG Pipeline (Week 4)"
        X --> R1[Semantic Chunking]
        R1 --> R2[FAISS Dense Index]
        R1 --> R3[BM25 Sparse Index]
        R2 --> R4[Hybrid Retrieval + RRF]
        R3 --> R4
        R4 --> R5[Cross-Encoder Reranking]
    end

    subgraph "Generation (Week 5)"
        R5 --> G1{LLM Available?}
        G1 -->|Yes| G2[Qwen2.5-1.5B-Instruct]
        G1 -->|No| G3[Extractive Fallback]
    end
```

## Component Details

### 1. RAG Pipeline (`rag_pipeline/`)

Extracted from the Week 4 notebook. Implements the **Config C** setup (best-performing):

| Module | Purpose | Key Models |
|--------|---------|------------|
| `chunking.py` | Recursive + semantic chunking | `BAAI/bge-small-en-v1.5` (for semantic split) |
| `indexing.py` | FAISS inner-product + BM25Okapi dual indexes | — |
| `retrieval.py` | Dense, hybrid (RRF), and reranked retrieval | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| `generator.py` | Extractive answer (top-2 similar sentences) | `BAAI/bge-small-en-v1.5` |
| `corpus.py` | 7 domain documents + 20 golden Q&A pairs | — |

**Retrieval Flow:**
1. Query → FAISS (top-20 dense) + BM25 (top-20 sparse)
2. Reciprocal Rank Fusion (k=60) combines ranked lists
3. Cross-encoder reranker scores query-chunk pairs jointly
4. Top-4 chunks returned

### 2. Fine-tuned Model (`finetuned_model/`)

Extracted from the Week 5 notebook.

| Module | Purpose | Environment |
|--------|---------|-------------|
| `inference.py` | CPU-compatible model loading + generation | CPU (float32) or GPU |
| `training.py` | Full QLoRA pipeline with `trainer.train()` | GPU only (CUDA required) |

**Key Design Decisions:**
- **CPU Inference:** No `BitsAndBytesConfig` (requires CUDA). Model loads in `float32` on CPU.
- **SKIP_LLM:** Environment variable to bypass LLM loading entirely (fast extractive mode).
- **Adapter Loading:** If `ADAPTER_PATH` points to a saved adapter, `PeftModel.from_pretrained` loads it.
- **Training Fix:** The original notebook was missing `trainer.train()` — this is now included.

**Training Config (QLoRA):**
- Base model: `Qwen/Qwen2.5-1.5B-Instruct`
- Quantization: NF4, double-quant, bfloat16 compute
- LoRA: r=16, alpha=32, targets all projection layers
- Dataset: `mlabonne/guanaco-llama2-1k`

### 3. Agent Graph (`agent/`)

LangGraph `StateGraph` with three nodes and a conditional revision loop.

**State Schema (`AgentState`):**
```python
class AgentState(TypedDict):
    query: str                   # Original query
    sub_steps: list[str]         # Planner output
    retrieved_chunks: list[dict] # RAG results
    draft_answer: str            # Executor output
    critique: str                # Critic assessment
    needs_revision: bool         # Loop control
    revision_count: int          # Max 1 revision
    final_answer: str            # Final response
    trace: list[str]             # Observability log
```

**Node Behaviors:**

| Node | Strategy | Fallback |
|------|----------|----------|
| **Planner** | LLM decomposition into sub-questions | Heuristic: split on comparisons, conjunctions, multiple `?` |
| **Executor** | Rerank-retrieve per sub-step → LLM generation | Extractive generator (top-2 similar sentences) |
| **Critic** | Embedding similarity of draft sentences vs evidence | Accept if avg support ≥ 0.5, else request 1 revision |

**Graph Flow:**
```
START → planner → executor → critic →(accepted)→ END
                     ↑                    |
                     └──(needs_revision)──┘
```

### 4. FastAPI Deployment (`app/`)

Adapted from the Week 7 codebase.

| Module | Functionality |
|--------|--------------|
| `main.py` | Routes: `/research` (SSE), `/health`, `/metrics`, `/dashboard` |
| `guardrails.py` | PII redaction (SSN, CC, phone, email), content filter (prompt injection), rate limiter |
| `logging_middleware.py` | SQLite logging with token/cost estimation |
| `dashboard.py` | Glassmorphism dark-mode Chart.js dashboard |

**Guardrails Applied:**
1. **Rate Limiting** — Sliding window per user (default: 10 req/60s)
2. **Content Filter** — Blocks prompt injection patterns and long queries (>500 chars)
3. **PII Redaction** — Regex-based SSN, credit card, phone, email scrubbing on input/output
4. **Request Logging** — Every request logged to SQLite with latency, trace, revision count

### 5. Evaluation (`eval/`)

12 test queries across three categories:

| Category | Count | Description |
|----------|-------|-------------|
| Single-fact | 4 | Direct retrieval questions |
| Multi-hop | 4 | Require combining multiple chunks |
| Synthesis | 4 | Comparison and contrast questions |

**Scoring:** Embedding-based approximation of RAGAS metrics (faithfulness, answer relevancy, context precision, context recall) — no API key required.

## Performance Characteristics

| Mode | First Query | Subsequent | Memory |
|------|-------------|------------|--------|
| Extractive (`SKIP_LLM=1`) | ~40s (model download) | ~5s | ~400MB |
| LLM (CPU) | ~3min (model download) | ~60-120s/query | ~3.5GB |
| LLM (GPU) | ~30s (model download) | ~2-5s/query | ~1.5GB VRAM |

## Data Flow

```
User Query
    │
    ▼
[Content Filter] ──blocked──→ 400 error
    │
    ▼ (clean)
[Rate Limiter] ──exceeded──→ 429 error
    │
    ▼ (allowed)
[Planner] → sub-steps
    │
    ▼
[Executor] → retrieve(sub_step₁) + retrieve(sub_step₂) + ...
    │           → deduplicate chunks
    │           → generate(query, context)
    ▼
[Critic] → embed(draft_sentences) vs embed(evidence_chunks)
    │        → avg cosine similarity check
    │
    ├──(< 0.5 && rev_count < 1)──→ [Executor] (with revision note)
    │
    ▼ (accepted)
[PII Redaction] → [SQLite Log] → [SSE Stream]
```
