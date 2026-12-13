# ContextLedger

**When is a second retrieval pass worth the wait?**

ContextLedger is a research prototype for answering technical questions from documents. It compares a single-pass retrieval-augmented generation (RAG) pipeline with a LangGraph agent that can split a question, inspect the evidence behind its answer, and try once more.

[Quick start](#quick-start) · [How it works](#how-it-works) · [API](#api) · [Evaluation](#evaluation) · [Roadmap](#roadmap)

> **Project status** — The current code runs on seven bundled technical documents. The next phase is a knowledge workspace for developer teams, where each claim can be traced to a specific document version the reader has permission to see.

## Why ContextLedger?

Imagine asking a team assistant, *“Why did we choose PostgreSQL, and do we still use Redis?”* An old proposal may mention Redis more often than the accepted design. A search engine can rank that proposal first even though the team has moved on.

The long-term goal is to show **which passage supports each claim, which decision it belongs to, and whether a later decision replaced it**. This repository starts with a smaller experiment. Given the same collection of documents, how much does planning and reviewing an answer improve on a single search?

## Quick start

Use Python 3.11, the version used by [CI](.github/workflows/ci.yml). The following commands assume a POSIX shell.

```bash
git clone https://github.com/aditya-mogha/Agentic-Rag-Assistant.git ContextLedger
cd ContextLedger
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export SKIP_LLM=1
python -m agent.graph "What is the difference between LoRA and QLoRA?"
```

The first query downloads the embedding and reranking models and builds the indexes in memory. **Extractive mode** runs on CPU and selects sentences from retrieved passages. It skips the generative model but still needs the retrieval models. No hosted LLM key is required.

The CLI prints the execution trace, final answer, critique, and counts for sub-questions, passages, and revisions. For the example above, the rule-based planner produces three searches:

1. What is LoRA?
2. What is QLoRA?
3. What is the difference between LoRA and QLoRA?

**What to watch for.** In one extractive run at commit `4a2c43a`, the agent retrieved five unique chunks and made no revision. The answer described LoRA, then switched to Ollama without explaining QLoRA. The critic still reported 0.94 average support. Both sentences matched retrieved text, but the answer missed half the comparison. This is a useful test for a future question-coverage check.

Try a single-fact question next and compare the trace.

```bash
python -m agent.graph "What replaced recurrence in the Transformer architecture?"
```

## How it works

```mermaid
flowchart TD
    Q[Question] --> P[Planner]
    P --> H[BM25 and FAISS search per sub-question]
    H --> R[Rank fusion and cross-encoder reranking]
    R --> G{Relevant evidence?}
    G -->|No| A[Abstain]
    G -->|Yes| D[Draft answer]
    D --> C{Critic}
    C -->|Low support and retry available| H
    C -->|Accepted or retry spent| F[Return answer and trace]
```

| Stage | What the code does |
| --- | --- |
| [Indexing](rag_pipeline/indexing.py) | Splits the [sample corpus](rag_pipeline/corpus.py) into semantic chunks. Builds a FAISS index with BGE embeddings and a BM25 keyword index. |
| [Planning](agent/nodes.py) | Uses the configured language model when available, with rules for comparisons and multipart questions as a fallback. |
| [Retrieval](rag_pipeline/retrieval.py) | Takes up to 20 candidates from each retriever, combines rankings with reciprocal rank fusion, then reranks the union with a MiniLM cross-encoder. Keeps up to four passages per sub-question. |
| [Execution](agent/nodes.py) | Deduplicates chunks and compares them with the original question. If the highest cosine similarity is below 0.60, the agent reports insufficient evidence. Otherwise it retains chunks scoring at least 0.48. |
| [Review](agent/graph.py) | The critic finds each draft sentence’s closest passage. Mean similarity below 0.50 permits one retry. The graph then stops, even if support remains low. |

The retry reuses the same sub-questions. In generative mode it adds a stricter instruction to the prompt. In extractive mode it can return the same sentences again. Similarity measures relatedness, so the critic can miss contradictions or unsupported details.

## API

Start the local server from the activated environment.

```bash
SKIP_LLM=1 python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

In a second terminal, check the service and submit a question.

```bash
curl -sS http://127.0.0.1:8000/health
curl -N http://127.0.0.1:8000/research \
  -H 'Content-Type: application/json' \
  -d '{"query":"What does RAGAS faithfulness measure?","user_id":"demo"}'
```

| Endpoint | Purpose |
| --- | --- |
| `POST /research` | Accepts a required `query` and optional `user_id` and `thread_id`. Returns server-sent events. |
| `GET /health` | Reports service status and version. The retrieval models load on demand. |
| `GET /metrics` | Returns aggregate request statistics from SQLite. |
| `GET /dashboard` | Displays recent requests, latency, and activity in a browser. |
| `GET /docs` | Opens the FastAPI interactive API reference. |

The [API](app/main.py) finishes the graph run before streaming. Read the `metadata` event first, followed by `trace` events, answer words in unnamed messages, and a `done` event containing `[DONE]`. The reported latency excludes playback delays.

**Local demo scope.** The request IDs label logs. They provide neither authentication nor conversational memory. The service redacts selected patterns in logged questions and answers, but raw traces may contain input text. Use sample data and keep the dashboard private.

<details>
<summary><strong>Configuration, optional generation, and Docker</strong></summary>

| Variable | Default | Purpose |
| --- | --- | --- |
| `SKIP_LLM` | unset | Set to `1` for rule-based planning and extractive answers. |
| `FINETUNED_MODEL_NAME` | `Qwen/Qwen2.5-1.5B-Instruct` | Base model used for optional CPU generation. |
| `ADAPTER_PATH` | empty | Local directory containing a compatible PEFT adapter. Weights are supplied separately. |
| `LOG_DB_PATH` | `data/logs.db` | SQLite request log. |
| `RATE_LIMIT_MAX` / `RATE_LIMIT_WINDOW` | `10` / `60` | Request limit per user ID and window in seconds. |
| `STREAM_DELAY_MS` | `50` | Delay between answer words during playback. |

To try generation, run `unset SKIP_LLM` and restart the process. The [inference module](finetuned_model/inference.py) loads the base model in CPU float32. Allow extra memory and download time. The repository includes [training code](finetuned_model/training.py) for a separate experiment.

For an extractive container using the supplied [Dockerfile](Dockerfile):

```bash
docker build -t contextledger .
docker run --rm -p 127.0.0.1:8000:8000 -e SKIP_LLM=1 contextledger
```

The [Compose configuration](docker-compose.yml) mounts `./data` for persistent logs and leaves generation enabled by default.

</details>

## Evaluation

Run both paths on the same [12 questions](eval/test_set.py), split evenly between single facts, multi-hop reasoning, and synthesis.

```bash
SKIP_LLM=1 python -m eval.harness
```

The [baseline](eval/baselines.py) searches once, reranks, and extracts sentences. The agent adds planning, relevance filtering, and review. The [harness](eval/harness.py) prints the comparison and writes aggregate metrics and per-question scores to `eval_results.json`.

### Preliminary observation

In the initial CPU experiment documented in the November 2026 project synopsis (§3.11, Fig. 3.11), mean latency rose from **1,094 ms** for plain RAG to **1,356 ms** for the agent, about **24% higher**. The four similarity scores were essentially unchanged at the reported precision. This motivates testing which question types benefit from extra retrieval.

Two limits matter when interpreting that run:

- **Scoring.** The harness uses cosine similarity. “Faithfulness” is the best answer-to-passage match. “Answer relevancy” compares the answer to the reference. “Context precision” and “context recall” use the mean and maximum passage-to-reference similarity. These proxies cannot establish factual correctness or citation accuracy.
- **Timing.** The baseline timer starts after indexing. The agent timer wraps the entire call, including first-use initialization. A controlled comparison needs matched warm-up, identical timing boundaries, and a larger held-out set.

### Tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest tests/ -q
```

The [tests](tests/) cover graph assembly, query decomposition, chunking, corpus structure, API behavior, and guardrails. Run the evaluation separately to exercise retrieval with model weights.

## Roadmap

The proposed developer workspace builds on this prototype in four stages.

- [ ] **Permission-aware retrieval** — Resolve workspace access before keyword and vector search. Recheck access for citations, previews, and cached answers.
- [ ] **Versioned evidence** — Preserve immutable document versions, track superseded decisions, and link each claim to a passage and source location.
- [ ] **Adaptive retrieval** — Route straightforward questions through one pass. Allow one targeted follow-up when evidence is incomplete, with time and token limits.
- [ ] **Controlled evaluation** — Compare fixed and adaptive retrieval on at least 100 labelled questions. Measure citation accuracy, stale answers, appropriate abstention, access failures, p50/p95 latency, and cost per correct answer.

---

**Aditya Mogha** · B.Tech Computer Science & Engineering major project · [GitHub](https://github.com/aditya-mogha) · [Portfolio](https://adityamogha.dev)
