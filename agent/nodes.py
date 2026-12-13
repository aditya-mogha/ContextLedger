"""Node functions for the Planner-Executor-Critic agent graph."""

import logging
import time

import numpy as np

from agent.state import AgentState

logger = logging.getLogger(__name__)

# Lazy imports to avoid circular deps and heavy loading at import time
_index_bundle = None
_embed_model = None


def _get_rag_resources():
    """Lazy-load RAG index and embedding model."""
    global _index_bundle, _embed_model
    if _index_bundle is None:
        from rag_pipeline.chunking import semantic_chunk
        from rag_pipeline.corpus import CORPUS_DOCS
        from rag_pipeline.indexing import build_indexes, get_embed_model
        
        _embed_model = get_embed_model()
        
        # Build semantic chunks + indexes (matches Week 4 Config C — best config)
        chunks = []
        for doc in CORPUS_DOCS:
            for i, ch in enumerate(semantic_chunk(doc["text"], _embed_model)):
                chunks.append({"doc_id": doc["id"], "chunk_id": f'{doc["id"]}_s{i}', "text": ch})
        
        _index_bundle = build_indexes(chunks, _embed_model)
        logger.info("RAG index built: %d chunks", len(chunks))
    return _index_bundle, _embed_model


def _decompose_query(query: str) -> list[str]:
    """Heuristic query decomposition.
    
    Splits multi-part questions; keeps simple queries as single step.
    """
    # Check for comparison patterns
    comparison_markers = ["difference between", "compared to", " vs ", " versus "]
    for marker in comparison_markers:
        if marker in query.lower():
            parts = query.lower().split(marker, 1)
            if len(parts) == 2:
                # Extract the two topics being compared
                topic_b = parts[1].strip().rstrip("?").strip()
                # For "difference between X and Y", topic_b is "X and Y"
                if " and " in topic_b:
                    sub_topics = topic_b.split(" and ", 1)
                    return [
                        f"What is {sub_topics[0].strip()}?",
                        f"What is {sub_topics[1].strip()}?",
                        query,  # The full comparison question
                    ]
                return [
                    f"What is {topic_b}?",
                    query,
                ]
    
    # Check for multiple questions
    if query.count("?") > 1:
        sub_qs = [q.strip() + "?" for q in query.split("?") if q.strip()]
        return sub_qs
    
    # Check for conjunction-based multi-part
    conjunctions = [" and also ", " and why ", " and how ", " and what "]
    for conj in conjunctions:
        if conj in query.lower():
            parts = query.split(conj)
            return [p.strip() for p in parts if p.strip()]
    
    # Single-step query
    return [query]


def planner(state: AgentState) -> dict:
    """Decompose the research query into sub-steps."""
    start = time.time()
    query = state["query"]
    trace = list(state.get("trace", []))
    
    # Try using the fine-tuned model for decomposition
    sub_steps = []
    try:
        from finetuned_model.inference import generate, is_available
        if is_available():
            prompt = (
                f"Break down this research question into 2-3 specific sub-questions "
                f"that can be answered independently. Return only the sub-questions, "
                f"one per line.\n\nQuestion: {query}"
            )
            response = generate(prompt, max_new_tokens=100)
            # Parse lines that look like questions
            lines = [l.strip().lstrip("0123456789.-) ") for l in response.split("\n") if l.strip()]
            sub_steps = [l for l in lines if len(l) > 10]
    except Exception:
        logger.debug("LLM decomposition failed, using heuristic", exc_info=True)
    
    # Fallback to heuristic if LLM didn't produce good results
    if len(sub_steps) < 1:
        sub_steps = _decompose_query(query)
    
    elapsed = time.time() - start
    trace.append(f"[planner] Decomposed into {len(sub_steps)} sub-steps ({elapsed:.1f}s)")
    for i, step in enumerate(sub_steps):
        trace.append(f"  step {i+1}: {step}")
    
    return {
        "sub_steps": sub_steps,
        "trace": trace,
        "revision_count": state.get("revision_count", 0),
    }


def executor(state: AgentState) -> dict:
    """Execute retrieval and generation for each sub-step."""
    start = time.time()
    sub_steps = state["sub_steps"]
    trace = list(state.get("trace", []))
    revision_count = state.get("revision_count", 0)
    
    index_bundle, embed_model = _get_rag_resources()
    
    # Retrieve for all sub-steps
    from rag_pipeline.retrieval import rerank_retrieve
    
    all_chunks = []
    for step in sub_steps:
        chunks = rerank_retrieve(step, index_bundle, embed_model, top_k=4)
        all_chunks.extend(chunks)
        trace.append(f"[executor] Retrieved {len(chunks)} chunks for: {step[:60]}...")
    
    # Deduplicate by chunk_id
    seen = set()
    unique_chunks = []
    for c in all_chunks:
        cid = c.get("chunk_id", c["text"][:50])
        if cid not in seen:
            seen.add(cid)
            unique_chunks.append(c)
    
    trace.append(f"[executor] {len(unique_chunks)} unique chunks after dedup")
    
    # Relevance gate: check if retrieved chunks are actually relevant to the query
    query_emb = embed_model.encode([state["query"]], normalize_embeddings=True)
    chunk_texts_for_rel = [c["text"] for c in unique_chunks]
    chunk_embs_for_rel = embed_model.encode(chunk_texts_for_rel, normalize_embeddings=True)
    relevance_scores = (query_emb @ chunk_embs_for_rel.T)[0]  # (n_chunks,)
    max_relevance = float(np.max(relevance_scores)) if len(relevance_scores) > 0 else 0.0
    avg_relevance = float(np.mean(relevance_scores)) if len(relevance_scores) > 0 else 0.0
    
    RELEVANCE_THRESHOLD = 0.6
    trace.append(f"[executor] Query-context relevance: max={max_relevance:.3f}, avg={avg_relevance:.3f}")
    
    if max_relevance < RELEVANCE_THRESHOLD:
        # Retrieved chunks are not relevant to the query
        draft_answer = (
            f"I don't have relevant information about '{state['query']}' in my knowledge base. "
            f"My corpus covers topics like: Transformer architecture, RAG pipelines, "
            f"hybrid search, LoRA/QLoRA fine-tuning, model quantization (GGUF), "
            f"RAGAS evaluation, and inference engines (vLLM, llama.cpp, Ollama)."
        )
        trace.append(f"[executor] No relevant context found (max_relevance={max_relevance:.3f} < {RELEVANCE_THRESHOLD})")
        trace.append("[executor] Returned 'no information' response")
        elapsed = time.time() - start
        trace.append(f"[executor] Total execution time: {elapsed:.1f}s")
        return {
            "retrieved_chunks": unique_chunks,
            "draft_answer": draft_answer,
            "trace": trace,
        }
    
    # Filter to only relevant chunks
    relevant_chunks = [c for c, s in zip(unique_chunks, relevance_scores) if s >= RELEVANCE_THRESHOLD * 0.8]
    if relevant_chunks:
        unique_chunks = relevant_chunks
        trace.append(f"[executor] Filtered to {len(unique_chunks)} relevant chunks")
    
    # Generate answer
    context_text = "\n\n".join(f"[{c.get('doc_id', 'unknown')}] {c['text']}" for c in unique_chunks)
    
    revision_note = ""
    if revision_count > 0:
        revision_note = (
            "IMPORTANT: Your previous answer contained claims not supported by the evidence. "
            "Stick strictly to what the evidence states. Do not add information not in the context."
        )
    
    draft_answer = None
    try:
        from finetuned_model.inference import generate, is_available
        if is_available():
            prompt = (
                f"{revision_note}\n"
                f"Based on the following evidence, answer the question comprehensively.\n\n"
                f"Evidence:\n{context_text}\n\n"
                f"Question: {state['query']}\n\n"
                f"Answer:"
            )
            draft_answer = generate(prompt, max_new_tokens=200)
            trace.append("[executor] Generated answer using fine-tuned model")
    except Exception:
        logger.debug("LLM generation failed, using extractive", exc_info=True)
    
    if not draft_answer:
        from rag_pipeline.generator import generate_answer
        draft_answer = generate_answer(state["query"], unique_chunks)
        trace.append("[executor] Generated answer using extractive fallback")
    
    elapsed = time.time() - start
    trace.append(f"[executor] Total execution time: {elapsed:.1f}s")
    
    return {
        "retrieved_chunks": unique_chunks,
        "draft_answer": draft_answer,
        "trace": trace,
    }


def critic(state: AgentState) -> dict:
    """Evaluate the draft answer against retrieved evidence."""
    start = time.time()
    trace = list(state.get("trace", []))
    draft = state["draft_answer"]
    chunks = state["retrieved_chunks"]
    revision_count = state.get("revision_count", 0)
    
    _, embed_model = _get_rag_resources()
    
    from rag_pipeline.chunking import split_sentences
    
    # Split draft into sentences and check each against evidence
    draft_sentences = split_sentences(draft)
    if not draft_sentences or not chunks:
        trace.append("[critic] No sentences or chunks to evaluate — accepting draft")
        return {
            "critique": "No evidence to verify against.",
            "needs_revision": False,
            "final_answer": draft,
            "trace": trace,
        }
    
    chunk_texts = [c["text"] for c in chunks]
    
    # Check if the answer is a "no information" response (relevance gate)
    if "I don't have relevant information" in draft:
        trace.append("[critic] Draft is a 'no relevant info' response — accepting")
        elapsed = time.time() - start
        trace.append(f"[critic] Evaluation time: {elapsed:.1f}s")
        return {
            "critique": "Query outside corpus domain. No relevant information found.",
            "needs_revision": False,
            "final_answer": draft,
            "trace": trace,
        }
    
    # Compute embeddings
    sent_embs = embed_model.encode(draft_sentences, normalize_embeddings=True)
    chunk_embs = embed_model.encode(chunk_texts, normalize_embeddings=True)
    
    # Check query-context relevance (is the evidence actually about the query?)
    query_emb = embed_model.encode([state["query"]], normalize_embeddings=True)
    query_ctx_sims = (query_emb @ chunk_embs.T)[0]
    query_relevance = float(np.mean(query_ctx_sims))
    trace.append(f"[critic] Query-context relevance: {query_relevance:.3f}")
    
    # For each sentence, find max similarity to any chunk
    similarities = sent_embs @ chunk_embs.T  # (n_sents, n_chunks)
    max_sims = np.max(similarities, axis=1)  # best match per sentence
    
    avg_support = float(np.mean(max_sims))
    min_support = float(np.min(max_sims))
    unsupported = [draft_sentences[i] for i in range(len(draft_sentences)) if max_sims[i] < 0.4]
    
    trace.append(f"[critic] Avg evidence support: {avg_support:.3f}, min: {min_support:.3f}")
    trace.append(f"[critic] {len(unsupported)} potentially unsupported sentences")
    
    # Decision: revise if avg support is low AND we haven't revised yet
    needs_revision = avg_support < 0.5 and revision_count < 1
    
    if needs_revision:
        critique = (
            f"Draft has low evidence support (avg={avg_support:.2f}). "
            f"Unsupported claims: {'; '.join(s[:80] for s in unsupported[:3])}"
        )
        trace.append(f"[critic] Requesting revision (attempt {revision_count + 1})")
        return {
            "critique": critique,
            "needs_revision": True,
            "revision_count": revision_count + 1,
            "trace": trace,
        }
    else:
        critique = f"Draft adequately supported by evidence (avg={avg_support:.2f})." 
        trace.append("[critic] Draft accepted")
        elapsed = time.time() - start
        trace.append(f"[critic] Evaluation time: {elapsed:.1f}s")
        return {
            "critique": critique,
            "needs_revision": False,
            "final_answer": draft,
            "trace": trace,
        }
