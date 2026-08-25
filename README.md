# Agentic RAG Research Assistant

A **LangGraph-based research agent** that unifies three components from an LLM Engineering course into a single, running pipeline:

| Component | Origin | What it does |
|-----------|--------|-------------|
| **RAG Pipeline** | Week 4 | Hybrid search (dense + BM25) with cross-encoder reranking |
| **Fine-tuned Model** | Week 5 | QLoRA-adapted Qwen2.5-1.5B-Instruct for answer generation |
| **Deployment Layer** | Week 7 | FastAPI with guardrails, PII redaction, rate limiting, dashboard |

## Architecture

```
           ┌──────────┐
  query →  │ planner  │  decomposes into sub-steps
           └────┬─────┘
                ▼
           ┌──────────┐
           │ executor  │  retrieves (RAG) + generates (LLM or extractive)
           └────┬─────┘
                ▼
           ┌──────────┐     needs_revision?
           │  critic   │ ──────────────────→ executor (max 1 revision)
           └────┬─────┘
                ▼
           final_answer
```

## Quick Start

```bash
# Clone and setup
cd agentic-rag-assistant
python3 -m venv venv
source venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# Run the agent (extractive mode — no GPU needed)
SKIP_LLM=1 python -m agent.graph "What is the difference between LoRA and QLoRA?"

# Run the agent (with Qwen LLM — slow on CPU, fast on GPU)
python -m agent.graph "What does RAGAS faithfulness measure?"

# Start the API server
SKIP_LLM=1 uvicorn app.main:app --host 0.0.0.0 --port 8000

# Run tests
pip install -r requirements-dev.txt
pytest tests/ -v
```

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/research` | Submit a research query (SSE streaming response) |
| `GET` | `/health` | Health check |
| `GET` | `/metrics` | Aggregated metrics (JSON) |
| `GET` | `/dashboard` | Observability dashboard (HTML) |

### POST /research

```json
{
  "query": "What is the retrieve-wide, rerank-narrow pattern?",
  "user_id": "user123",
  "thread_id": "optional-thread-id"
}
```

Response: Server-Sent Events stream with `metadata`, `trace`, `data`, and `done` events.

## Project Structure

```
agentic-rag-assistant/
├── rag_pipeline/          # Week 4: Hybrid search + reranking
│   ├── chunking.py        # Recursive + semantic chunking
│   ├── corpus.py          # 7 documents, 20 Q&A golden set
│   ├── indexing.py         # FAISS + BM25 dual indexing
│   ├── retrieval.py       # Dense, hybrid, and reranked retrieval
│   └── generator.py       # Extractive answer generator
├── finetuned_model/       # Week 5: QLoRA fine-tuning
│   ├── inference.py       # CPU-compatible Qwen inference
│   └── training.py        # Full QLoRA training pipeline (GPU only)
├── agent/                 # LangGraph StateGraph
│   ├── state.py           # AgentState TypedDict
│   ├── nodes.py           # Planner, executor, critic nodes
│   └── graph.py           # Graph assembly + CLI runner
├── app/                   # Week 7: FastAPI deployment
│   ├── main.py            # Routes, SSE streaming
│   ├── guardrails.py      # PII redaction, content filter, rate limiter
│   ├── logging_middleware.py  # SQLite request logging
│   └── dashboard.py       # Chart.js observability dashboard
├── eval/                  # Evaluation harness
│   ├── test_set.py        # 12 eval queries (single-fact / multi-hop / synthesis)
│   ├── baselines.py       # RAG-only baseline
│   └── harness.py         # Comparison runner + table output
├── tests/                 # pytest test suite (33 tests)
├── Dockerfile             # Multi-stage production build
├── docker-compose.yml     # One-command deployment
└── requirements.txt
```

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `SKIP_LLM` | `""` | Set to `1` to disable LLM loading (use extractive fallback) |
| `FINETUNED_MODEL_NAME` | `Qwen/Qwen2.5-1.5B-Instruct` | Base model for inference |
| `ADAPTER_PATH` | `""` | Path to QLoRA adapter checkpoint |
| `LOG_DB_PATH` | `data/logs.db` | SQLite log database path |
| `RATE_LIMIT_MAX` | `10` | Max requests per window |
| `RATE_LIMIT_WINDOW` | `60` | Rate limit window (seconds) |
| `STREAM_DELAY_MS` | `50` | Delay between SSE tokens |

## Training (GPU Required)

The QLoRA training pipeline requires a CUDA GPU (e.g., Colab T4):

```bash
# On a GPU machine
python -m finetuned_model.training

# This saves the adapter to ./qlora-adapter/
# Then set ADAPTER_PATH=./qlora-adapter when running inference
```

## Docker

```bash
docker compose up --build
# API at http://localhost:8000
# Dashboard at http://localhost:8000/dashboard
```

## Evaluation

```bash
SKIP_LLM=1 python -m eval.harness
```

Compares RAG-only baseline vs full agent pipeline on 12 queries across faithfulness, answer relevancy, context precision, and context recall.

## License

MIT
