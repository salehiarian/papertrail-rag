# Evaluation Module: "Lab Vibe" Upgrade

## Summary

Added minimal but meaningful evaluation framework to `eval.py` for benchmarking RAG quality. This gives the project a professional research feel with standard IR metrics.

## What Was Added

### Core Module: `src/lit_assistant/eval.py` (178 lines)

Three layers of evaluation:

1. **Individual Metrics Functions**

   - `has_citation(text)`: Detects if text has any citations in format `(anything, p.NUMBER)`
   - `precision_at_k(retrieved_ids, relevant_ids, k=5)`: Measures ranking quality - what fraction of top-k retrieved sources are known relevant
   - `citation_coverage(answer)`: Measures grounding - what % of sentences have citations (uses smart sentence-splitting to preserve citations with periods)

2. **Query-Level Evaluation**

   - `EvalResult` dataclass: Captures single query results (query, answer, precision@k, citation_coverage, latency_s, relevant_ids, retrieved_ids)
   - `benchmark_query()`: Runs one query through full RAG pipeline, measures all metrics including wall-clock latency

3. **Benchmark-Level Evaluation**
   - `benchmark_queries()`: Runs multiple queries, returns per-query results + aggregate stats
   - Aggregate metrics: avg_precision_at_k, avg_citation_coverage, avg_latency_s, num_queries

### Test Coverage: `tests/test_eval.py` (11 tests, 100% pass)

- Citation detection: with/without/multiple citations
- Precision@k: perfect, partial, none, empty lists
- Citation coverage: all cited, partial, none
- EvalResult dataclass creation

### Example Usage: `examples/benchmark.py`

Shows how to integrate eval into a research workflow:

```python
results, agg = benchmark_queries(
    queries=[
        ("What is attention?", ["paper1.pdf", "paper2.pdf"]),
        ("How do embeddings work?", ["paper4.pdf", "paper5.pdf"]),
    ],
    retriever=retriever,
    llm=llm,
    top_k=5
)

print(f"Precision@5: {agg['avg_precision_at_k']:.3f}")
print(f"Citation coverage: {agg['avg_citation_coverage']:.1%}")
print(f"Avg latency: {agg['avg_latency_s']:.2f}s")
```

## Key Features

### Smart Citation Detection

- Sentence splitting doesn't break on `p.N` in citations
- Regex pattern: `\([^)]+,\s*p\.\d+\)` matches `(source, p.5)` format
- Used by citation_coverage to measure grounding per claim

### Precision@K Based on Source ID

- Assumes chunks have `original_id` or `chunk_id` metadata
- Compares against ground truth relevant source list
- Standard IR metric for ranking quality

### Latency Measurement

- Wall-clock time from query→answer (includes retrieval + LLM generation)
- Useful for monitoring RAG response time

## Test Results

All evaluation tests pass successfully:

- 36 existing tests (unchanged)
- 11 new eval tests (all passing)

Run tests with: `pytest tests/test_eval.py -v`

## "Lab Vibe" Impact

This module transforms `eval.py` from "empty scaffolding" to a minimal but complete research-grade evaluation framework. It enables:

- Quantifying RAG quality improvements
- Tracking citation compliance (crucial for RA/legal use)
- Benchmarking query latency
- Comparing retrieval strategies
- Publishable metrics for papers/reports

All without the overhead of a full evaluation framework - just clean, focused utilities.
