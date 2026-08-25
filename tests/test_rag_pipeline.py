"""Tests for the RAG pipeline module."""


class TestChunking:
    def test_split_sentences_basic(self):
        from rag_pipeline.chunking import split_sentences
        result = split_sentences("Hello world. How are you? Fine.")
        assert len(result) == 3

    def test_recursive_chunk_produces_chunks(self):
        from rag_pipeline.chunking import recursive_chunk
        text = " ".join(["word"] * 200)
        chunks = recursive_chunk(text, chunk_words=90, overlap_words=15)
        assert len(chunks) >= 2

    def test_recursive_chunk_short_text(self):
        from rag_pipeline.chunking import recursive_chunk
        chunks = recursive_chunk("Short text.")
        assert len(chunks) == 1


class TestCorpus:
    def test_corpus_has_docs(self):
        from rag_pipeline.corpus import CORPUS_DOCS
        assert len(CORPUS_DOCS) == 7
        assert all("id" in doc and "text" in doc for doc in CORPUS_DOCS)

    def test_golden_set_has_entries(self):
        from rag_pipeline.corpus import GOLDEN_SET
        assert len(GOLDEN_SET) == 20
        assert all("question" in item and "reference" in item for item in GOLDEN_SET)
