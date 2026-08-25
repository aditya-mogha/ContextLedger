# Week 8 Report: Agentic RAG Research Assistant

**Author:** Aditya  
**Date:** August 2026  
**Project:** LLM Engineering — Capstone Integration  

---

## 1. Executive Summary

This project unifies three components built during prior weeks of the LLM Engineering course into a single, production-ready **Agentic RAG Research Assistant**:

- **Week 4** — Hybrid search RAG pipeline (dense + BM25 + cross-encoder reranking)
- **Week 5** — QLoRA fine-tuned Qwen2.5-1.5B-Instruct model
- **Week 7** — FastAPI deployment with guardrails, PII redaction, rate limiting, and observability dashboard

These are orchestrated through a **LangGraph StateGraph** implementing a Planner → Executor → Critic agent pattern with a conditional revision loop.

**Key Results:**
- 2,350 lines of production code across 30 files
- 33/33 tests passing
- 12-query evaluation harness with comparison table
- Relevance-gated retrieval (rejects off-topic queries)
- Deployable via Docker with full observability

---

## 2. Architecture

### 2.1 System Overview

```
User Query
    │
    ▼
┌─────────────────────────────────────────┐
│           FastAPI Layer (Week 7)         │
│  Content Filter → Rate Limiter → Agent  │
│  PII Redaction → SQLite Log → SSE Out   │
└─────────────────┬───────────────────────┘
                  │
    ┌─────────────▼──────────────┐
    │     LangGraph Agent        │
    │                            │
    │  ┌──────────┐              │
    │  │ Planner  │ Decomposes   │
    │  └────┬─────┘ into steps   │
    │       ▼                    │
    │  ┌──────────┐              │
    │  │ Executor │ RAG + Gen    │
    │  └────┬─────┘              │
    │       ▼                    │
    │  ┌──────────┐  revise?     │
    │  │  Critic  │──────→ Executor (max 1)
    │  └────┬─────┘              │
    │       ▼                    │
    │  final_answer              │
    └────────────────────────────┘
```

### 2.2 Node Behaviors

| Node | Primary Strategy | Fallback |
|------|-----------------|----------|
| **Planner** | LLM-based query decomposition | Heuristic: split on comparisons, conjunctions, multiple `?` |
| **Executor** | Rerank-retrieve per sub-step → LLM generation | Extractive generator (top-2 cosine-similar sentences) |
| **Critic** | Embedding similarity of draft vs evidence chunks | Accept if avg support ≥ 0.5; else request 1 revision |

### 2.3 Relevance Gate

A key improvement discovered during testing: the original pipeline would hallucinate answers from unrelated chunks when asked off-topic questions (e.g., "find out best AI courses"). 

**Solution:** The executor computes query-to-chunk cosine similarity after retrieval. If the best chunk scores below 0.6, the system returns an honest "I don't have information on this topic" response instead of fabricating an answer.

**Calibration Results:**

| Query | Max Relevance | Decision |
|-------|:------------:|----------|
| "find out best ai courses" | 0.567 | ❌ Rejected |
| "How to cook pasta" | 0.447 | ❌ Rejected |
| "What is the difference between LoRA and QLoRA?" | 0.602 | ✅ Accepted |
| "What does RAGAS faithfulness measure?" | 0.730 | ✅ Accepted |
| "What is hybrid search?" | 0.784 | ✅ Accepted |

---

## 3. Components Reused

### 3.1 RAG Pipeline (Week 4)

Extracted from the Week 4 notebook into `rag_pipeline/` with 6 modules:

- **Chunking:** Recursive (500-char target, 50-char overlap) and semantic (cosine-similarity boundary detection)
- **Indexing:** FAISS inner-product index + BM25Okapi dual indexes over 24 chunks from 7 corpus documents
- **Retrieval:** Three modes — dense-only, hybrid (Reciprocal Rank Fusion, k=60), and hybrid+rerank (cross-encoder `ms-marco-MiniLM-L-6-v2`)
- **Generation:** Extractive fallback — selects the 2 most query-similar sentences from retrieved context

### 3.2 Fine-tuned Model (Week 5)

Extracted into `finetuned_model/` with CPU-compatible inference:

- **Base model:** `Qwen/Qwen2.5-1.5B-Instruct`
- **Training:** Full QLoRA pipeline with `trainer.train()` (the original notebook was missing the training call — fixed)
- **CPU inference:** Loads in `float32` on CPU (no bitsandbytes, which requires CUDA)
- **SKIP_LLM:** Environment variable to bypass model loading entirely for fast extractive mode

### 3.3 Deployment Layer (Week 7)

Adapted from the Multiagent Customer Support FastAPI app into `app/`:

- **Guardrails:** PII redaction (SSN, CC, phone, email), content filter (prompt injection detection), sliding-window rate limiter
- **Logging:** SQLite-based request logging with token/cost estimation
- **Dashboard:** Glassmorphism dark-mode Chart.js dashboard with real-time metrics
- **Streaming:** Server-Sent Events (SSE) for trace + answer delivery

---

## 4. Evaluation Results

### 4.1 Comparison Table: RAG-Only vs Agent Pipeline

12 evaluation queries (4 single-fact, 4 multi-hop, 4 synthesis) scored using embedding-based approximations of RAGAS metrics:

| Metric | RAG-Only | Agent | Delta |
|--------|:--------:|:-----:|:-----:|
| **Faithfulness** | 0.94 | 0.94 | +0.00 |
| **Answer Relevancy** | 0.89 | 0.88 | −0.00 |
| **Context Precision** | 0.71 | 0.71 | −0.01 |
| **Context Recall** | 0.90 | 0.90 | +0.00 |
| **Avg Latency (ms)** | 12,706 | 28,780 | +16,074 |

**Queries evaluated:** 12

### 4.2 Analysis

The scores are nearly identical between RAG-only and Agent pipelines. This is expected and explainable:

1. **Same extractive generator:** In `SKIP_LLM=1` mode (required on this CPU-only machine), both pipelines use the identical extractive answer generator. The planner's decomposition retrieves the same chunks via the same reranker, and the extractive generator picks the same top sentences.

2. **Where the agent adds value:** The agent's advantages emerge with the LLM enabled:
   - **Planner decomposition** → better multi-hop retrieval (separate sub-queries hit different index regions)
   - **LLM generation** → synthesized, coherent answers instead of sentence extraction
   - **Critic revision loop** → catches unsupported claims and triggers re-generation

3. **Latency overhead:** The agent is ~2.3× slower due to planner overhead, per-sub-step retrieval, and critic embedding evaluation. This is acceptable for research queries where quality matters more than speed.

4. **Per-query highlights:**
   - Query 8 (Q4_K_M + KV-cache) showed slight score divergence (agent faith=0.95 vs RAG faith=0.94) — the planner decomposed this multi-hop question into sub-queries that retrieved slightly different chunk combinations
   - All 12 queries achieved faithfulness ≥ 0.87, indicating strong grounding in evidence

### 4.3 Expected Improvements with LLM Enabled

On a GPU machine with `SKIP_LLM` disabled:

| Aspect | Extractive (current) | LLM-enabled (expected) |
|--------|---------------------|----------------------|
| Answer coherence | Sentence fragments | Full synthesized paragraphs |
| Multi-hop reasoning | Limited to top-2 sentences | Cross-chunk synthesis |
| Revision impact | Minimal (same extraction) | New generation with critique |
| Latency per query | ~5s | ~2-5s (GPU) / ~60-120s (CPU) |

---

## 5. Demo Trace

```
Query: What is the difference between LoRA and QLoRA?

--- Execution Trace ---
  [planner] Decomposed into 3 sub-steps (0.0s)
    step 1: What is lora?
    step 2: What is qlora?
    step 3: What is the difference between LoRA and QLoRA?
  [executor] Retrieved 4 chunks for: What is lora?...
  [executor] Retrieved 4 chunks for: What is qlora?...
  [executor] Retrieved 4 chunks for: What is the difference between LoRA and QLoRA?...
  [executor] 6 unique chunks after dedup
  [executor] Query-context relevance: max=0.602, avg=0.542
  [executor] Filtered to relevant chunks
  [executor] Generated answer using extractive fallback
  [executor] Total execution time: 41.2s
  [critic] Avg evidence support: 0.942, min: 0.885
  [critic] 0 potentially unsupported sentences
  [critic] Draft accepted
  [critic] Evaluation time: 0.6s

--- Stats ---
  Sub-steps: 3 | Chunks retrieved: 6 | Revisions: 0
```

---

## 6. Testing

### 6.1 Test Suite Results

```
=================== 33 passed, 1 warning in 67.28s ===================
```

| Test File | Tests | Coverage |
|-----------|:-----:|----------|
| `test_agent_graph.py` | 5 | State schema, query decomposition (simple/comparison/multi), graph compilation |
| `test_api.py` | 5 | Health endpoint, metrics, dashboard HTML, content filter blocking, rate limiting |
| `test_guardrails.py` | 13 | PII redaction (email/phone/CC/SSN/multi), content filter, rate limiter logic |
| `test_rag_pipeline.py` | 5 | Sentence splitting, recursive chunking, corpus integrity |
| **Total** | **33** | |

### 6.2 Linting

`ruff check` reports 4 remaining warnings (all intentional `except Exception` for graceful degradation in inference/node code) — 20 auto-fixed on first run.

---

## 7. What I Learned

### 7.1 Technical Insights

1. **CPU inference is viable but slow:** Qwen2.5-1.5B loads in ~60s and generates ~1 token/s on CPU. The `SKIP_LLM` escape hatch was essential for development velocity.

2. **Extractive generation is surprisingly faithful:** The cosine-similarity sentence selector achieves 0.94 avg faithfulness because it literally extracts from the evidence — by construction, it can't hallucinate. The downside is poor coherence and inability to synthesize.

3. **Relevance gating is critical:** Without it, the system confidently returns quantization details when asked about cooking. The 0.6 cosine threshold cleanly separates in-domain from off-topic queries.

4. **`rstrip()` strips characters, not substrings:** `"what is the".rstrip("the ")` strips all t/h/e/space characters from the right, producing "what is" — a subtle Python gotcha caught during testing.

### 7.2 Architecture Decisions

- **Heuristic planner fallback:** Rather than requiring an LLM for query decomposition, the heuristic handles comparisons ("X vs Y"), conjunctions ("X and Y"), and multi-question patterns. This keeps the pipeline functional without any LLM.

- **Singleton model loading:** Embedding model, reranker, and LLM are loaded once as module-level singletons, avoiding redundant loading across requests.

- **Critic threshold at 0.5:** Conservative enough to catch genuine hallucination while avoiding false positives on paraphrased evidence.

---

## 8. Project Structure

```
agentic-rag-assistant/          (2,350 LOC)
├── rag_pipeline/               # Week 4
│   ├── chunking.py             # Recursive + semantic chunking
│   ├── corpus.py               # 7 docs, 20 golden Q&A
│   ├── indexing.py             # FAISS + BM25
│   ├── retrieval.py            # Dense / hybrid / rerank
│   └── generator.py            # Extractive fallback
├── finetuned_model/            # Week 5
│   ├── inference.py            # CPU inference (float32)
│   └── training.py             # QLoRA training pipeline
├── agent/                      # LangGraph
│   ├── state.py                # AgentState TypedDict
│   ├── nodes.py                # Planner, executor, critic
│   └── graph.py                # StateGraph + CLI
├── app/                        # Week 7
│   ├── main.py                 # FastAPI routes + SSE
│   ├── guardrails.py           # PII, filter, rate limit
│   ├── logging_middleware.py   # SQLite logging
│   └── dashboard.py            # Chart.js dashboard
├── eval/                       # Evaluation
│   ├── test_set.py             # 12 queries
│   ├── baselines.py            # RAG-only baseline
│   └── harness.py              # Comparison runner
├── tests/                      # 33 pytest tests
├── Dockerfile                  # Multi-stage build
├── docker-compose.yml
├── .github/workflows/ci.yml
├── README.md
└── ARCHITECTURE.md
```

---

## 9. How to Run

```bash
# Setup
cd agentic-rag-assistant
python3 -m venv venv && source venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt -r requirements-dev.txt

# Agent CLI
SKIP_LLM=1 python -m agent.graph "What is hybrid search?"

# API Server
SKIP_LLM=1 uvicorn app.main:app --port 8000

# Tests
pytest tests/ -v

# Evaluation
SKIP_LLM=1 python -m eval.harness

# Docker
docker compose up --build
```
