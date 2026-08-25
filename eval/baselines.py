"""RAG-only baseline for comparison with the agent pipeline."""

import time


def run_rag_only(query: str) -> dict:
    """Run RAG-only pipeline: rerank_retrieve + generate_answer.
    
    No planner, no critic, no revision loop.
    Returns dict with answer, contexts, and latency.
    """
    from rag_pipeline.chunking import semantic_chunk
    from rag_pipeline.corpus import CORPUS_DOCS
    from rag_pipeline.generator import generate_answer
    from rag_pipeline.indexing import build_indexes, get_embed_model
    from rag_pipeline.retrieval import rerank_retrieve
    
    embed_model = get_embed_model()
    
    # Build index (will be cached by the module's global state)
    chunks = []
    for doc in CORPUS_DOCS:
        for i, ch in enumerate(semantic_chunk(doc["text"], embed_model)):
            chunks.append({"doc_id": doc["id"], "chunk_id": f'{doc["id"]}_s{i}', "text": ch})
    
    index_bundle = build_indexes(chunks, embed_model)
    
    start = time.time()
    retrieved = rerank_retrieve(query, index_bundle, embed_model, top_k=4)
    answer = generate_answer(query, retrieved)
    latency_ms = (time.time() - start) * 1000
    
    return {
        "query": query,
        "answer": answer,
        "contexts": [c["text"] for c in retrieved],
        "latency_ms": latency_ms,
    }
