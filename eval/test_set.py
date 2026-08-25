"""Evaluation test set: 12 queries with ground truth for scoring."""

EVAL_QUERIES = [
    # Single-fact retrieval (4 queries)
    {
        "query": "What replaced recurrence in the Transformer architecture?",
        "ground_truth": "Self-attention replaced recurrence in the Transformer architecture.",
        "category": "single_fact",
    },
    {
        "query": "What does RAGAS faithfulness measure?",
        "ground_truth": "Faithfulness measures whether the generated answer's claims are actually supported by the retrieved context, catching hallucination even in fluent answers.",
        "category": "single_fact",
    },
    {
        "query": "What does LoRA freeze during fine-tuning?",
        "ground_truth": "LoRA freezes the base model's weights and injects small trainable low-rank matrices into attention and MLP projection layers.",
        "category": "single_fact",
    },
    {
        "query": "Why is llama.cpp a realistic choice for local inference?",
        "ground_truth": "llama.cpp is a GGUF-native, CPU-friendly engine that runs on almost any hardware, including CPU-only machines and low-VRAM consumer GPUs.",
        "category": "single_fact",
    },
    # Multi-hop reasoning (4 queries)
    {
        "query": "What is the retrieve-wide, rerank-narrow pattern and why can't cross-encoders score the entire corpus?",
        "ground_truth": "A cheap retriever pulls a wide candidate set first, and a more expensive cross-encoder reranker scores each query-chunk pair jointly on that narrower set. Cross-encoders model interactions between the query and candidate jointly, which is accurate but too expensive to scale to scoring an entire corpus per query.",
        "category": "multi_hop",
    },
    {
        "query": "How does hybrid search work and why is BM25 combined with dense retrieval?",
        "ground_truth": "Hybrid search combines dense retrieval with sparse BM25 retrieval using Reciprocal Rank Fusion. BM25 is strong at exact term matching but has no notion of synonymy or paraphrase, which dense retrieval can cover.",
        "category": "multi_hop",
    },
    {
        "query": "What does QLoRA add on top of LoRA and why does it matter for consumer GPUs?",
        "ground_truth": "QLoRA additionally quantizes the frozen base model to 4-bit precision, typically NF4, reducing memory requirements enough to fine-tune large models on a single consumer GPU.",
        "category": "multi_hop",
    },
    {
        "query": "What is Q4_K_M and how does the KV-cache affect quantized model memory?",
        "ground_truth": "Q4_K_M is a GGUF K-quant format that cuts model size roughly 4x versus FP16. The KV-cache is a separate memory cost that grows independently of the quantized weight size, so it can offset the memory savings.",
        "category": "multi_hop",
    },
    # Synthesis/comparison (4 queries)
    {
        "query": "What is the difference between context precision and context recall in RAGAS?",
        "ground_truth": "Context precision measures how much of the retrieved context is actually relevant, while context recall measures whether all needed information was retrieved.",
        "category": "synthesis",
    },
    {
        "query": "Compare vLLM and llama.cpp for different inference scenarios.",
        "ground_truth": "vLLM uses PagedAttention for high-throughput datacenter GPU serving. llama.cpp is CPU-friendly for local inference on constrained hardware.",
        "category": "synthesis",
    },
    {
        "query": "What is the difference between GGUF K-quants and bitsandbytes quantization?",
        "ground_truth": "GGUF K-quant formats like Q4_K_M are designed for llama.cpp, while bitsandbytes performs on-the-fly quantization inside the Hugging Face transformers library.",
        "category": "synthesis",
    },
    {
        "query": "How do dense retrieval and BM25 complement each other in hybrid search?",
        "ground_truth": "Dense retrieval is strong at semantic similarity but can miss exact terminology. BM25 is strong at exact term matching but has no notion of synonymy or paraphrase. RRF combines their ranked lists.",
        "category": "synthesis",
    },
]
