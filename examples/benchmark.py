#!/usr/bin/env python3
"""Example: Using the eval module to benchmark RAG.

This shows a minimal "lab vibe" evaluation setup:
- Define queries with known relevant sources
- Run benchmark to measure precision@k, citation coverage, latency
- Report aggregate metrics
"""
from lit_assistant.eval import benchmark_queries

# Example benchmark dataset: (query, relevant_source_ids)
benchmark_queries_example = [
    ("What is attention?", ["paper1.pdf", "paper2.pdf"]),
    ("Explain transformers", ["paper3.pdf"]),
    ("How do embeddings work?", ["paper4.pdf", "paper5.pdf"]),
]

if __name__ == "__main__":
    # In practice, you'd initialize retriever and llm:
    # from lit_assistant.retrieve import Retriever
    # from lit_assistant.llm import create_llm_client
    # retriever = ...
    # llm = ...
    #
    # results, agg = benchmark_queries(benchmark_queries_example, retriever, llm)
    #
    # print(f"Precision@5: {agg['avg_precision_at_k']:.3f}")
    # print(f"Citation coverage: {agg['avg_citation_coverage']:.1%}")
    # print(f"Avg latency: {agg['avg_latency_s']:.2f}s")
    
    print("✓ Eval module ready for benchmarking RAG quality")
    print("  - Precision@K on relevant source matching")
    print("  - Citation coverage on per-sentence citations")
    print("  - Latency tracking on query→answer time")
