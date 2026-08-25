"""Evaluation harness comparing RAG-only baseline vs full agent pipeline."""

import json
import logging
import time

import numpy as np


def score_answer(answer: str, ground_truth: str, contexts: list[str]) -> dict:
    """Score an answer using embedding-based metrics (Week 4's fallback scorer).
    
    Returns dict with faithfulness, answer_relevancy, context_precision, context_recall.
    """
    from rag_pipeline.indexing import get_embed_model
    embed_model = get_embed_model()
    
    a_emb = embed_model.encode([answer], normalize_embeddings=True)[0]
    gt_emb = embed_model.encode([ground_truth], normalize_embeddings=True)[0]
    
    if contexts:
        ctx_embs = embed_model.encode(contexts, normalize_embeddings=True)
    else:
        ctx_embs = np.zeros((1, a_emb.shape[0]))
    
    # Placeholder query embedding (use ground truth as proxy)
    q_emb = gt_emb
    
    return {
        "faithfulness": float(np.max(ctx_embs @ a_emb)),
        "answer_relevancy": float(a_emb @ q_emb),
        "context_precision": float(np.mean(ctx_embs @ gt_emb)),
        "context_recall": float(np.max(ctx_embs @ gt_emb)),
    }


def run_evaluation() -> dict:
    """Run full evaluation: RAG-only vs Agent pipeline on all test queries."""
    from agent.graph import run_agent
    from eval.baselines import run_rag_only
    from eval.test_set import EVAL_QUERIES
    
    results = []
    
    print(f"\nRunning evaluation on {len(EVAL_QUERIES)} queries...")
    print("=" * 80)
    
    for i, item in enumerate(EVAL_QUERIES):
        query = item["query"]
        ground_truth = item["ground_truth"]
        category = item["category"]
        
        print(f"\n[{i+1}/{len(EVAL_QUERIES)}] {query[:70]}...")
        
        # RAG-only baseline
        print("  Running RAG-only...")
        rag_result = run_rag_only(query)
        rag_scores = score_answer(rag_result["answer"], ground_truth, rag_result["contexts"])
        
        # Agent pipeline
        print("  Running Agent pipeline...")
        agent_start = time.time()
        agent_result = run_agent(query)
        agent_latency = (time.time() - agent_start) * 1000
        
        agent_contexts = [c["text"] for c in agent_result.get("retrieved_chunks", [])]
        agent_answer = agent_result.get("final_answer", "")
        agent_scores = score_answer(agent_answer, ground_truth, agent_contexts)
        
        result = {
            "query": query,
            "category": category,
            "rag_only": {
                "answer": rag_result["answer"],
                "scores": rag_scores,
                "latency_ms": rag_result["latency_ms"],
            },
            "agent": {
                "answer": agent_answer,
                "scores": agent_scores,
                "latency_ms": agent_latency,
                "revision_count": agent_result.get("revision_count", 0),
            },
        }
        results.append(result)
        
        # Print brief comparison
        print(f"  RAG: faith={rag_scores['faithfulness']:.2f} rel={rag_scores['answer_relevancy']:.2f} | "
              f"Agent: faith={agent_scores['faithfulness']:.2f} rel={agent_scores['answer_relevancy']:.2f}")
    
    # Compute aggregates
    summary = _compute_summary(results)
    
    return {"results": results, "summary": summary}


def _compute_summary(results: list[dict]) -> dict:
    """Compute aggregate metrics."""
    metrics = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
    
    rag_scores = {m: [] for m in metrics}
    agent_scores = {m: [] for m in metrics}
    rag_latencies = []
    agent_latencies = []
    
    for r in results:
        for m in metrics:
            rag_scores[m].append(r["rag_only"]["scores"][m])
            agent_scores[m].append(r["agent"]["scores"][m])
        rag_latencies.append(r["rag_only"]["latency_ms"])
        agent_latencies.append(r["agent"]["latency_ms"])
    
    return {
        "rag_only": {
            **{m: float(np.mean(rag_scores[m])) for m in metrics},
            "avg_latency_ms": float(np.mean(rag_latencies)),
        },
        "agent": {
            **{m: float(np.mean(agent_scores[m])) for m in metrics},
            "avg_latency_ms": float(np.mean(agent_latencies)),
        },
    }


def print_comparison_table(evaluation: dict) -> str:
    """Print and return a formatted comparison table."""
    summary = evaluation["summary"]
    
    header = f"{'Metric':<25} {'RAG-Only':>10} {'Agent':>10} {'Delta':>10}"
    sep = "-" * 57
    
    lines = ["\n" + "=" * 57, "EVALUATION RESULTS: RAG-Only vs Agent Pipeline", "=" * 57, "", header, sep]
    
    metrics = [
        ("Faithfulness", "faithfulness"),
        ("Answer Relevancy", "answer_relevancy"),
        ("Context Precision", "context_precision"),
        ("Context Recall", "context_recall"),
        ("Avg Latency (ms)", "avg_latency_ms"),
    ]
    
    for label, key in metrics:
        rag_val = summary["rag_only"][key]
        agent_val = summary["agent"][key]
        delta = agent_val - rag_val
        sign = "+" if delta >= 0 else ""
        lines.append(f"{label:<25} {rag_val:>10.2f} {agent_val:>10.2f} {sign}{delta:>9.2f}")
    
    lines.append(sep)
    lines.append(f"Queries evaluated: {len(evaluation['results'])}")
    lines.append("")
    
    table = "\n".join(lines)
    print(table)
    return table


def main():
    """CLI entry point."""
    logging.basicConfig(level=logging.INFO, format="%(name)s — %(message)s")
    
    evaluation = run_evaluation()
    table = print_comparison_table(evaluation)
    
    # Save results
    output = {
        "summary": evaluation["summary"],
        "table": table,
        "queries": [
            {
                "query": r["query"],
                "category": r["category"],
                "rag_only_scores": r["rag_only"]["scores"],
                "agent_scores": r["agent"]["scores"],
            }
            for r in evaluation["results"]
        ],
    }
    
    with open("eval_results.json", "w") as f:
        json.dump(output, f, indent=2)
    print("Results saved to eval_results.json")


if __name__ == "__main__":
    main()
