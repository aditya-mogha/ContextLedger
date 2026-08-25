"""FastAPI service wrapping the Agentic RAG Research Assistant.

Adapted from Week 7 LLMOps deployment patterns.
Provides /research (SSE streaming), /health, /metrics, and /dashboard.
"""

import asyncio
import os
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from app.dashboard import render_dashboard
from app.guardrails import RateLimiter, check_content_filter, redact_pii
from app.logging_middleware import (
    get_hourly_stats,
    get_metrics,
    get_recent_requests,
    init_log_db,
    log_request,
)

# Configuration
LOG_DB_PATH = os.getenv("LOG_DB_PATH", "data/logs.db")
RATE_LIMIT_MAX = int(os.getenv("RATE_LIMIT_MAX", "10"))
RATE_LIMIT_WINDOW = int(os.getenv("RATE_LIMIT_WINDOW", "60"))
STREAM_DELAY_MS = int(os.getenv("STREAM_DELAY_MS", "50"))

rate_limiter = RateLimiter(max_requests=RATE_LIMIT_MAX, window_seconds=RATE_LIMIT_WINDOW)


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_log_db(LOG_DB_PATH)
    yield


app = FastAPI(
    title="Agentic RAG Research Assistant",
    description="LangGraph-based research agent with RAG retrieval + fine-tuned model generation.",
    version="1.0.0",
    lifespan=lifespan,
)


class ResearchRequest(BaseModel):
    query: str = Field(..., description="Research question")
    user_id: str = Field(default="anonymous", description="User identifier")
    thread_id: str | None = Field(default=None, description="Thread ID for continuity")


class HealthResponse(BaseModel):
    status: str
    version: str


@app.post("/research")
async def research(request: ResearchRequest):
    # Rate limiting
    if not rate_limiter.is_allowed(request.user_id):
        retry_after = rate_limiter.get_retry_after(request.user_id)
        return JSONResponse(
            status_code=429,
            content={
                "detail": f"Rate limit exceeded. Retry after {retry_after}s.",
                "retry_after": retry_after,
            },
            headers={"Retry-After": str(retry_after)},
        )

    # Content filter
    block_reason = check_content_filter(request.query)
    if block_reason:
        return JSONResponse(status_code=400, content={"detail": f"Blocked: {block_reason}"})

    # Run agent
    start = time.perf_counter()
    from agent.graph import run_agent
    thread_id = request.thread_id or str(uuid.uuid4())
    result = run_agent(request.query)
    latency_ms = (time.perf_counter() - start) * 1000

    # Log (PII-redacted)
    log_request(
        db_path=LOG_DB_PATH,
        user_id=request.user_id,
        thread_id=thread_id,
        input_query=redact_pii(request.query),
        final_answer=redact_pii(result.get("final_answer", "")),
        node_trace="; ".join(result.get("trace", [])),
        revision_count=result.get("revision_count", 0),
        retrieved_chunks_count=len(result.get("retrieved_chunks", [])),
        latency_ms=round(latency_ms, 2),
    )

    # SSE streaming
    async def generate_sse():
        import json as json_mod
        metadata = {
            "thread_id": thread_id,
            "sub_steps": result.get("sub_steps", []),
            "revision_count": result.get("revision_count", 0),
            "chunks_retrieved": len(result.get("retrieved_chunks", [])),
            "latency_ms": round(latency_ms, 2),
        }
        yield f"event: metadata\ndata: {json_mod.dumps(metadata)}\n\n"

        # Stream trace
        for line in result.get("trace", []):
            yield f"event: trace\ndata: {line}\n\n"
            await asyncio.sleep(0.02)

        # Stream answer word by word
        answer = result.get("final_answer", "")
        words = answer.split()
        for i, word in enumerate(words):
            token = word if i == len(words) - 1 else word + " "
            yield f"data: {token}\n\n"
            await asyncio.sleep(STREAM_DELAY_MS / 1000)

        yield "event: done\ndata: [DONE]\n\n"

    return StreamingResponse(
        generate_sse(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Thread-ID": thread_id},
    )


@app.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(status="ok", version="1.0.0")


@app.get("/metrics")
async def metrics():
    return get_metrics(LOG_DB_PATH)


@app.get("/dashboard", response_class=HTMLResponse)
async def dashboard():
    m = get_metrics(LOG_DB_PATH)
    recent = get_recent_requests(LOG_DB_PATH, limit=10)
    hourly = get_hourly_stats(LOG_DB_PATH, hours=24)
    return render_dashboard(metrics=m, recent_requests=recent, hourly_stats=hourly)
