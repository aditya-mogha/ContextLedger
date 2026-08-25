import re

import numpy as np


def split_sentences(text: str) -> list[str]:
    """Split text on sentence boundaries."""
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    return [s.strip() for s in sentences if s.strip()]

def recursive_chunk(text: str, chunk_words: int = 90, overlap_words: int = 15) -> list[str]:
    """Word-level sliding window chunker (~500 tokens with 50 token overlap)."""
    words = text.split()
    chunks, start = [], 0
    while start < len(words):
        end = min(start + chunk_words, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start = end - overlap_words
    return chunks

def semantic_chunk(text: str, embed_model, drop_threshold: float = 0.25) -> list[str]:
    """Split text into semantically coherent chunks using embedding similarity."""
    sentences = split_sentences(text)
    if len(sentences) <= 1:
        return [text]
    embs = embed_model.encode(sentences, normalize_embeddings=True)
    chunks, current = [], [sentences[0]]
    for i in range(1, len(sentences)):
        sim = float(np.dot(embs[i - 1], embs[i]))
        if sim < (1 - drop_threshold):
            chunks.append(" ".join(current))
            current = [sentences[i]]
        else:
            current.append(sentences[i])
    if current:
        chunks.append(" ".join(current))
    return chunks
