"""Extractive answer generator from Week 4 RAG pipeline."""

import numpy as np

from rag_pipeline.chunking import split_sentences
from rag_pipeline.indexing import get_embed_model


def generate_answer(query: str, context_chunks: list[dict]) -> str:
    """Extract the most query-relevant sentences from retrieved context.
    
    This is the dependency-free extractive generator from Week 4.
    It finds the top 2 sentences most similar to the query and returns them.
    """
    embed_model = get_embed_model()
    context_text = " ".join(c["text"] for c in context_chunks)
    sentences = split_sentences(context_text)
    if not sentences:
        return "No answer could be generated from the retrieved context."
    sent_embs = embed_model.encode(sentences, normalize_embeddings=True)
    q_emb = embed_model.encode([query], normalize_embeddings=True)[0]
    sims = sent_embs @ q_emb
    top_idx = np.argsort(sims)[::-1][:2]
    top_idx = sorted(top_idx)
    return " ".join(sentences[i] for i in top_idx)
