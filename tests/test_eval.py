"""Tests for eval module."""
import pytest

from lit_assistant.eval import (
    has_citation,
    precision_at_k,
    citation_coverage,
    EvalResult,
)


def test_has_citation_with_citation():
    """Test detection of citations."""
    text = "This is about something (paper1.pdf, p.5) and another claim."
    assert has_citation(text)


def test_has_citation_without_citation():
    """Test detection of missing citations."""
    text = "This is about something without citation."
    assert not has_citation(text)


def test_has_citation_multiple():
    """Test text with multiple citations."""
    text = "First claim (chunk1, p.1) and second (file2.txt, p.3)."
    assert has_citation(text)


def test_precision_at_k_perfect():
    """Test precision@k when all top-k are relevant."""
    retrieved = ["a", "b", "c"]
    relevant = ["a", "b", "c", "d"]
    assert precision_at_k(retrieved, relevant, k=3) == 1.0


def test_precision_at_k_partial():
    """Test precision@k with partial matches."""
    retrieved = ["a", "x", "b", "y"]
    relevant = ["a", "b", "c"]
    assert precision_at_k(retrieved, relevant, k=4) == 0.5


def test_precision_at_k_none():
    """Test precision@k when no items match."""
    retrieved = ["x", "y", "z"]
    relevant = ["a", "b"]
    assert precision_at_k(retrieved, relevant, k=3) == 0.0


def test_precision_at_k_empty():
    """Test precision@k with empty retrieved."""
    assert precision_at_k([], ["a"], k=5) == 0.0


def test_citation_coverage_all_cited():
    """Test citation coverage when all sentences cited."""
    text = "First point (paper1, p.1). Second point (paper2, p.2)."
    cov = citation_coverage(text)
    assert cov == 1.0


def test_citation_coverage_partial():
    """Test citation coverage with partial citations."""
    text = "First point (chunk1, p.1). Second point without it. Third (chunk3, p.3)."
    cov = citation_coverage(text)
    assert cov == pytest.approx(2.0 / 3.0, abs=0.01)


def test_citation_coverage_none():
    """Test citation coverage with no citations."""
    text = "First point. Second point. Third point."
    cov = citation_coverage(text)
    assert cov == 0.0


def test_eval_result_creation():
    """Test EvalResult dataclass."""
    result = EvalResult(
        query="test?",
        answer="answer",
        precision_at_k=0.5,
        citation_coverage=0.8,
        latency_s=0.25,
        relevant_ids=["a"],
        retrieved_ids=["a", "b"],
    )
    assert result.precision_at_k == 0.5
    assert result.citation_coverage == 0.8
    assert result.latency_s == 0.25
