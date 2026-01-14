from __future__ import annotations

import os
import re
from typing import List

from .retrieve import RetrievedChunk, Retriever
from .llm import LLMClient
from .config import (
    RAG_SYSTEM_PROMPT,
    RAG_PROMPT_TEMPLATE,
    ANSWER_WITH_CITATION_TEMPLATE,
    UNKNOWN_PAGE,
)


def _has_citations(text: str) -> bool:
    """Check if text contains citation patterns like (chunk_id, p.N) or (FILE, p.N)."""

    citation_pattern = r'\([^)]+,\s*p\.\d+\)'
    return bool(re.search(citation_pattern, text))


def _file_and_page(c: RetrievedChunk) -> tuple[str, str]:
    original_id = str(c.metadata.get("original_id") or "")
    file_name = os.path.basename(original_id) or os.path.basename(c.chunk_id) or "unknown"
    
    page_start = c.metadata.get("page_start")
    if isinstance(page_start, int) and page_start >= 0:
        return file_name, f"p.{page_start + 1}"
    return file_name, UNKNOWN_PAGE


def _format_retrieved_chunks(chunks: List[RetrievedChunk]) -> str:
    out = []
    for c in chunks:
        file_name, page = _file_and_page(c)
        out.append(f"[{c.chunk_id}] ({file_name}, {page})\n{c.text.strip()}\n")
    return "\n---\n".join(out)


def _ensure_answer_suffix(answer: str, chunks: List[RetrievedChunk]) -> str:
    a = (answer or "").strip()
    if not a:
        return a
    
    
    if not _has_citations(a):
        print("WARNING: LLM answer lacks per-claim citations. Adding fallback citation.")
        file_name, page = _file_and_page(chunks[0])
        return ANSWER_WITH_CITATION_TEMPLATE.format(answer=a.rstrip("."), file=file_name, page=page)
    
    return a


def rag_answer_with_chunks(query: str, chunks: List[RetrievedChunk], llm: LLMClient) -> str:
    """Ask LLM to produce a grounded answer using pre-retrieved chunks.
    
    Use this when you've already retrieved evidence (e.g., via an agent)
    and want to generate an answer using those specific chunks without re-retrieval.
    """
    if not chunks:
        return "(no retrieved chunks)"
    
    context = _format_retrieved_chunks(chunks)
    prompt = RAG_PROMPT_TEMPLATE.format(context=context, query=query)
    resp = llm.generate(prompt, system=RAG_SYSTEM_PROMPT)
    return _ensure_answer_suffix(resp, chunks)


def rag_answer(query: str, retriever: Retriever, llm: LLMClient, top_k: int = 5) -> str:
    """Retrieve top-k chunks (vector) and ask LLM to produce a grounded answer.

    The returned string should include explicit chunk-id citations like
    [paper.pdf__chunk12]. The LLM is instructed to only use the supplied
    chunks and not invent facts.
    """
    try:
        chunks = retriever.retrieve(query, mode="vector", top_k=top_k)
    except RuntimeError:
        chunks = retriever.retrieve(query, mode="tfidf", top_k=top_k)
    
    return rag_answer_with_chunks(query, chunks, llm)


def baseline_extractive_summary(query: str, retriever: Retriever, top_k: int = 5) -> str:
    """Non-LLM extractive baseline: return the top-k TF-IDF chunks as a concat

    Include simple per-chunk header with chunk id and score.
    """
    chunks = retriever.retrieve(query, mode="tfidf", top_k=top_k)
    if not chunks:
        return "(no matches)"

    lines = [f"TF-IDF top {len(chunks)} matches for: {query}\n"]
    for c in chunks:
        file_name, page = _file_and_page(c)
        snippet = (c.text or "").strip().replace("\n", " ")
        if len(snippet) > 220:
            snippet = snippet[:220].rstrip() + "..."
        lines.append(f"- {file_name}, {page} score={c.score:.4f}: {snippet}")
    return "\n".join(lines)
