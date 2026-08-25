"""FAISS + BM25 dual indexing from Week 4 RAG pipeline."""

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"

_embed_model = None

def get_embed_model() -> SentenceTransformer:
    """Lazy-load the embedding model (singleton)."""
    global _embed_model
    if _embed_model is None:
        _embed_model = SentenceTransformer(EMBED_MODEL_NAME)
    return _embed_model

def build_indexes(chunks: list[dict], embed_model: SentenceTransformer | None = None) -> dict:
    """Build FAISS (inner product) and BM25 indexes from a list of chunk dicts.
    
    Each chunk dict must have a 'text' key.
    Returns dict with keys: chunks, embeddings, faiss, bm25.
    """
    if embed_model is None:
        embed_model = get_embed_model()
    texts = [c["text"] for c in chunks]
    embs = embed_model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    embs = np.asarray(embs, dtype="float32")

    dim = embs.shape[1]
    faiss_index = faiss.IndexFlatIP(dim)
    faiss_index.add(embs)

    tokenized = [t.lower().split() for t in texts]
    bm25_index = BM25Okapi(tokenized)

    return {"chunks": chunks, "embeddings": embs, "faiss": faiss_index, "bm25": bm25_index}
