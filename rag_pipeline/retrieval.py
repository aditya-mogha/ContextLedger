"""Retrieval strategies from Week 4 RAG pipeline: dense, hybrid, and reranked."""

import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer

RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

_reranker = None

def get_reranker() -> CrossEncoder:
    """Lazy-load the cross-encoder reranker (singleton)."""
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder(RERANKER_MODEL_NAME)
    return _reranker

def dense_retrieve(
    query: str,
    index_bundle: dict,
    embed_model: SentenceTransformer,
    top_k: int = 4,
) -> list[dict]:
    """Dense-only retrieval using FAISS inner product."""
    q_emb = embed_model.encode([query], normalize_embeddings=True).astype("float32")
    scores, idxs = index_bundle["faiss"].search(q_emb, top_k)
    return [index_bundle["chunks"][i] for i in idxs[0] if i != -1]

def hybrid_retrieve(
    query: str,
    index_bundle: dict,
    embed_model: SentenceTransformer,
    top_k: int = 4,
    wide_k: int = 20,
    rrf_k: int = 60,
) -> list[dict]:
    """Hybrid retrieval combining dense + BM25 via Reciprocal Rank Fusion."""
    q_emb = embed_model.encode([query], normalize_embeddings=True).astype("float32")
    n = len(index_bundle["chunks"])
    _, dense_idxs = index_bundle["faiss"].search(q_emb, min(wide_k, n))
    dense_rank = {int(idx): rank for rank, idx in enumerate(dense_idxs[0]) if idx != -1}

    bm25_scores = index_bundle["bm25"].get_scores(query.lower().split())
    bm25_order = np.argsort(bm25_scores)[::-1][:wide_k]
    sparse_rank = {int(idx): rank for rank, idx in enumerate(bm25_order)}

    fused: dict[int, float] = {}
    for idx, rank in dense_rank.items():
        fused[idx] = fused.get(idx, 0.0) + 1.0 / (rrf_k + rank)
    for idx, rank in sparse_rank.items():
        fused[idx] = fused.get(idx, 0.0) + 1.0 / (rrf_k + rank)

    ranked = sorted(fused.items(), key=lambda x: x[1], reverse=True)[:top_k]
    return [index_bundle["chunks"][idx] for idx, _ in ranked]

def _hybrid_retrieve_wide(
    query: str,
    index_bundle: dict,
    embed_model: SentenceTransformer,
    wide_k: int = 20,
    rrf_k: int = 60,
) -> list[dict]:
    """Hybrid retrieval returning full candidate list for reranking."""
    q_emb = embed_model.encode([query], normalize_embeddings=True).astype("float32")
    n = len(index_bundle["chunks"])
    _, dense_idxs = index_bundle["faiss"].search(q_emb, min(wide_k, n))
    dense_rank = {int(idx): rank for rank, idx in enumerate(dense_idxs[0]) if idx != -1}

    bm25_scores = index_bundle["bm25"].get_scores(query.lower().split())
    bm25_order = np.argsort(bm25_scores)[::-1][:wide_k]
    sparse_rank = {int(idx): rank for rank, idx in enumerate(bm25_order)}

    fused: dict[int, float] = {}
    for idx, rank in dense_rank.items():
        fused[idx] = fused.get(idx, 0.0) + 1.0 / (rrf_k + rank)
    for idx, rank in sparse_rank.items():
        fused[idx] = fused.get(idx, 0.0) + 1.0 / (rrf_k + rank)

    ranked = sorted(fused.items(), key=lambda x: x[1], reverse=True)
    return [index_bundle["chunks"][idx] for idx, _ in ranked]

def rerank_retrieve(
    query: str,
    index_bundle: dict,
    embed_model: SentenceTransformer,
    top_k: int = 4,
    wide_k: int = 20,
) -> list[dict]:
    """Hybrid retrieval + cross-encoder reranking."""
    reranker = get_reranker()
    candidates = _hybrid_retrieve_wide(query, index_bundle, embed_model, wide_k=wide_k)
    pairs = [[query, c["text"]] for c in candidates]
    scores = reranker.predict(pairs)
    order = np.argsort(scores)[::-1][:top_k]
    return [candidates[i] for i in order]
