"""Simple RAG evaluation utilities.

Provides metrics for benchmark and evaluation:
- Precision@K: fraction of top-k retrieved chunks with relevant source IDs
- Citation coverage: % of sentences in answer that include citations
- Latency: query response time
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import List, Optional

from .retrieve import RetrievedChunk, Retriever
from .rag import rag_answer
from .llm import LLMClient


@dataclass
class EvalResult:
    """Result of a single query evaluation."""
    query: str
    answer: str
    precision_at_k: float
    citation_coverage: float
    latency_s: float
    relevant_ids: List[str]
    retrieved_ids: List[str]


def has_citation(text: str) -> bool:
    """Check if text contains citation like (file, p.N) or (chunk_id, p.N)."""
    return bool(re.search(r'\([^)]+,\s*p\.\d+\)', text))


def precision_at_k(retrieved_ids: List[str], relevant_ids: List[str], k: int = 5) -> float:
    """Compute precision@k: fraction of top-k retrieved that are relevant.
    
    Args:
        retrieved_ids: list of retrieved source IDs in order
        relevant_ids: list of known relevant source IDs
        k: cutoff for top-k evaluation
    
    Returns:
        Precision@k (0.0 if no retrieved items)
    """
    if not retrieved_ids:
        return 0.0
    top_k = retrieved_ids[:k]
    relevant_set = set(relevant_ids)
    matches = sum(1 for rid in top_k if rid in relevant_set)
    return matches / k if k > 0 else 0.0


def citation_coverage(answer: str) -> float:
    """Measure citation coverage: % of sentences with citations.
    
    Args:
        answer: Answer text from RAG
    
    Returns:
        Fraction of sentences that contain citations (0.0-1.0)
    """
    citation_pattern = r'\([^)]+,\s*p\.\d+\)'

    placeholder = "___CITATION___"
    citations = re.findall(citation_pattern, answer)
    temp_text = re.sub(citation_pattern, placeholder, answer)

    sentences = re.split(r'[.!?]+', temp_text)
    sentences = [s.strip() for s in sentences if s.strip()]
    
    if not sentences:
        return 0.0

    cited = sum(1 for s in sentences if placeholder in s)
    return cited / len(sentences)


def benchmark_query(
    query: str,
    retriever: Retriever,
    llm: LLMClient,
    relevant_ids: Optional[List[str]] = None,
    top_k: int = 5,
) -> EvalResult:
    """Run a single query and measure RAG performance.
    
    Args:
        query: Query text
        retriever: Initialized Retriever
        llm: LLM client for RAG
        relevant_ids: List of known relevant source IDs for precision@k
        top_k: Number of top results to evaluate
    
    Returns:
        EvalResult with metrics for this query
    """
    relevant_ids = relevant_ids or []
    
    start_time = time.time()

    try:
        chunks = retriever.retrieve(query, mode="vector", top_k=top_k)
    except RuntimeError:
        chunks = retriever.retrieve(query, mode="tfidf", top_k=top_k)

    retrieved_ids = [str(c.metadata.get("original_id", c.chunk_id)) for c in chunks]

    answer = rag_answer(query, retriever, llm, top_k=top_k)
    
    latency = time.time() - start_time

    p_at_k = precision_at_k(retrieved_ids, relevant_ids, k=top_k)
    cit_cov = citation_coverage(answer)
    
    return EvalResult(
        query=query,
        answer=answer,
        precision_at_k=p_at_k,
        citation_coverage=cit_cov,
        latency_s=latency,
        relevant_ids=relevant_ids,
        retrieved_ids=retrieved_ids,
    )


def benchmark_queries(
    queries: List[tuple[str, List[str]]],
    retriever: Retriever,
    llm: LLMClient,
    top_k: int = 5,
) -> tuple[List[EvalResult], dict]:
    """Run benchmark on multiple queries and return aggregate metrics.
    
    Args:
        queries: List of (query_text, relevant_source_ids) tuples
        retriever: Initialized Retriever
        llm: LLM client for RAG
        top_k: Number of top results to evaluate
    
    Returns:
        (individual_results, aggregate_metrics) where aggregate_metrics contains
        avg_precision_at_k, avg_citation_coverage, avg_latency_s, num_queries
    """
    results = []
    for query, relevant_ids in queries:
        result = benchmark_query(query, retriever, llm, relevant_ids, top_k)
        results.append(result)

    if results:
        avg_p_at_k = sum(r.precision_at_k for r in results) / len(results)
        avg_citation = sum(r.citation_coverage for r in results) / len(results)
        avg_latency = sum(r.latency_s for r in results) / len(results)
    else:
        avg_p_at_k = avg_citation = avg_latency = 0.0
    
    agg = {
        "avg_precision_at_k": avg_p_at_k,
        "avg_citation_coverage": avg_citation,
        "avg_latency_s": avg_latency,
        "num_queries": len(results),
    }
    
    return results, agg
