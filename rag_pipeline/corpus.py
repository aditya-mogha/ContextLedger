"""Corpus and evaluation data from Week 4 RAG pipeline."""

CORPUS_DOCS = [
    {"id": "doc_transformers", "text": (
        "The Transformer architecture, introduced in \"Attention Is All You Need\" (Vaswani et al., 2017), "
        "replaced recurrence with self-attention. Each token attends to every other token in the sequence, "
        "producing a weighted combination of value vectors based on query-key similarity. Multi-head attention "
        "runs several attention functions in parallel, letting the model capture different types of relationships "
        "-- syntactic, semantic, and long-range dependencies -- simultaneously. Positional encoding is required "
        "because self-attention itself has no notion of token order; the original paper used sinusoidal encodings, "
        "while later models such as the Llama family adopted Rotary Position Embeddings (RoPE) for better length "
        "generalisation."
    )},
    {"id": "doc_quantization", "text": (
        "Quantization reduces the numerical precision of model weights to shrink memory footprint and speed up "
        "inference. FP16 halves memory versus FP32 with negligible quality loss. INT8 and INT4 quantization go "
        "further: GGUF's K-quant formats (Q4_K_M, Q5_K_M, Q8_0) are designed for llama.cpp and mix precision "
        "across tensor types, while bitsandbytes performs on-the-fly quantization inside the Hugging Face "
        "transformers library. Q4_K_M is a common sweet spot, cutting model size roughly 4x versus FP16 with a "
        "small, generally acceptable quality hit. Quantization error compounds with aggressive context lengths "
        "because the KV-cache is a separate memory cost that grows independently of the quantized weight size."
    )},
    {"id": "doc_ragas_metrics", "text": (
        "RAGAS evaluates RAG pipelines along four core metrics. Faithfulness measures whether the generated "
        "answer's claims are actually supported by the retrieved context, catching hallucination even when the "
        "answer sounds fluent. Answer relevancy measures whether the answer actually addresses the question asked, "
        "independent of factual grounding. Context precision measures how much of the retrieved context is "
        "actually relevant to answering the question -- a noisy context window with irrelevant chunks lowers this "
        "score even if the right chunk is present. Context recall measures whether all the information needed to "
        "answer the question was actually retrieved -- it requires a reference answer and checks whether the "
        "retrieved context covers it."
    )},
    {"id": "doc_hybrid_search", "text": (
        "Hybrid search combines dense (embedding-based) retrieval with sparse (keyword-based) retrieval such as "
        "BM25. Dense retrieval is strong at semantic similarity but can miss exact terminology, rare product "
        "names, or numeric identifiers that don't embed distinctively. BM25 is strong at exact term matching but "
        "has no notion of synonymy or paraphrase. Reciprocal Rank Fusion (RRF) combines ranked lists from both "
        "methods without needing to calibrate their raw scores against each other: each document's fused score is "
        "the sum of 1 / (k + rank) across every list it appears in, where k is a small constant (commonly 60) that "
        "dampens the influence of very low ranks."
    )},
    {"id": "doc_reranking", "text": (
        "Reranking is a second retrieval stage that trades speed for accuracy. A cheap retriever (dense, sparse, "
        "or hybrid) first pulls a wide candidate set -- for example the top 20 chunks -- and a more expensive "
        "cross-encoder model then scores each query-chunk pair jointly, rather than comparing independently "
        "computed embeddings. Cross-encoders are substantially more accurate at judging true relevance because "
        "they can model interactions between the query and the candidate directly, but they don't scale to "
        "scoring an entire corpus per query -- hence the retrieve-wide, rerank-narrow pattern. BGE-reranker and "
        "similar cross-encoder models are commonly used for this second stage."
    )},
    {"id": "doc_lora_qlora", "text": (
        "LoRA (Low-Rank Adaptation) freezes the base model's weights and injects small trainable low-rank matrices "
        "into attention and MLP projection layers, cutting the number of trainable parameters by orders of "
        "magnitude compared to full fine-tuning. QLoRA extends this by additionally quantizing the frozen base "
        "model to 4-bit precision (typically NF4), which reduces memory requirements enough to fine-tune "
        "multi-billion-parameter models on a single consumer GPU such as a free-tier Colab T4. The adapters "
        "themselves are trained in higher precision and merged back into the base model, or kept separate and "
        "loaded on demand, at inference time."
    )},
    {"id": "doc_vllm_llamacpp", "text": (
        "vLLM and llama.cpp are both fast inference engines but optimise for different scenarios. vLLM uses "
        "PagedAttention to manage the KV-cache like virtual memory pages and supports continuous batching, making "
        "it well suited to serving many concurrent requests with high throughput on datacenter GPUs. llama.cpp is "
        "a GGUF-native, CPU-friendly C/C++ engine that runs on almost any hardware, including CPU-only machines "
        "and low-VRAM consumer GPUs, making it the more realistic choice for single-user or local inference on "
        "constrained hardware. Ollama wraps llama.cpp in a server layer for convenience -- model pulls, a REST "
        "API, and a model library -- at a modest throughput cost, commonly reported in the 3-10% range versus "
        "raw llama.cpp on the same hardware."
    )},
]

GOLDEN_SET = [
    {"question": "What replaced recurrence in the Transformer architecture?",
     "reference": "Self-attention replaced recurrence in the Transformer architecture."},
    {"question": "Why is positional encoding needed in a Transformer?",
     "reference": "Self-attention has no notion of token order, so positional encoding is required to give the model that information."},
    {"question": "What positional encoding method does the Llama family use?",
     "reference": "The Llama family uses Rotary Position Embeddings (RoPE)."},
    {"question": "What does multi-head attention let a model do?",
     "reference": "Multi-head attention lets the model capture different types of relationships in parallel, such as syntactic, semantic, and long-range dependencies."},
    {"question": "What is Q4_K_M and why is it considered a sweet spot?",
     "reference": "Q4_K_M is a GGUF K-quant format that cuts model size roughly 4x versus FP16 with a small, generally acceptable quality hit."},
    {"question": "What is the difference between GGUF K-quants and bitsandbytes quantization?",
     "reference": "GGUF K-quant formats like Q4_K_M are designed for llama.cpp, while bitsandbytes performs on-the-fly quantization inside the Hugging Face transformers library."},
    {"question": "Why does the KV-cache matter for quantized models?",
     "reference": "The KV-cache is a separate memory cost that grows independently of the quantized weight size, so it can offset the memory savings from quantization at longer context lengths."},
    {"question": "What does RAGAS faithfulness measure?",
     "reference": "Faithfulness measures whether the generated answer's claims are actually supported by the retrieved context, catching hallucination even in fluent answers."},
    {"question": "What does RAGAS context recall require to compute?",
     "reference": "Context recall requires a reference answer and checks whether the retrieved context covers all the information needed to answer the question."},
    {"question": "What is the difference between context precision and context recall?",
     "reference": "Context precision measures how much of the retrieved context is actually relevant, while context recall measures whether all needed information was retrieved."},
    {"question": "Why can dense retrieval miss exact terminology?",
     "reference": "Dense retrieval is strong at semantic similarity but can miss exact terminology, rare product names, or numeric identifiers that don't embed distinctively."},
    {"question": "What does Reciprocal Rank Fusion use to combine ranked lists?",
     "reference": "RRF sums 1 / (k + rank) across every ranked list a document appears in, where k is a small damping constant such as 60."},
    {"question": "Why is BM25 combined with dense retrieval instead of used alone?",
     "reference": "BM25 is strong at exact term matching but has no notion of synonymy or paraphrase, which dense retrieval can cover."},
    {"question": "What is the retrieve-wide, rerank-narrow pattern?",
     "reference": "A cheap retriever pulls a wide candidate set first, and a more expensive cross-encoder reranker scores each query-chunk pair jointly on that narrower set."},
    {"question": "Why can't cross-encoders be used to score an entire corpus per query?",
     "reference": "Cross-encoders model interactions between the query and candidate jointly, which is accurate but too expensive to scale to scoring an entire corpus per query."},
    {"question": "What does LoRA freeze during fine-tuning?",
     "reference": "LoRA freezes the base model's weights and injects small trainable low-rank matrices into attention and MLP projection layers."},
    {"question": "What does QLoRA add on top of LoRA?",
     "reference": "QLoRA additionally quantizes the frozen base model to 4-bit precision, typically NF4, reducing memory requirements enough to fine-tune large models on a single consumer GPU."},
    {"question": "What is vLLM's PagedAttention designed for?",
     "reference": "PagedAttention manages the KV-cache like virtual memory pages and supports continuous batching, suited to serving many concurrent requests with high throughput."},
    {"question": "Why is llama.cpp a realistic choice for local inference?",
     "reference": "llama.cpp is a GGUF-native, CPU-friendly engine that runs on almost any hardware, including CPU-only machines and low-VRAM consumer GPUs."},
    {"question": "How much slower is Ollama than raw llama.cpp on the same hardware?",
     "reference": "Ollama is commonly reported to run roughly 3-10% slower than raw llama.cpp on the same hardware due to its server layer."},
]
