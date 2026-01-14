"""Query operations for RAG, baseline, and agent modes."""
from __future__ import annotations

import argparse
import os
from typing import List

from .retrieve import Retriever
from .rag import rag_answer, rag_answer_with_chunks, baseline_extractive_summary
from .llm import create_llm_client, LLMConfig
from .agent import SimpleAgent
from .build import ensure_retriever


def _format_source_line(chunk) -> str:
    """Format a retrieved chunk as a source line with file, page, and score."""
    original_id = str(getattr(chunk, "metadata", {}).get("original_id") or "")
    file_name = os.path.basename(original_id) or "unknown"

    page_start = getattr(chunk, "metadata", {}).get("page_start")
    page = f"p.{page_start + 1}" if isinstance(page_start, int) and page_start >= 0 else "p.?"

    score = getattr(chunk, "score", None)
    try:
        score_s = f"{float(score):.4f}" if score is not None else "?"
    except Exception:
        score_s = "?"

    return f"- {file_name}, {page} (score={score_s})."


def cmd_query(args: argparse.Namespace) -> None:
    """Run a query against built indices in baseline, RAG, or agent mode."""
    retriever = ensure_retriever(args)

    if args.mode == "baseline":
        out = baseline_extractive_summary(args.query, retriever, top_k=args.k)
        print(out)
        return

    if args.mode == "rag":
        _cmd_query_rag(args, retriever)
        return

    if args.mode == "agent":
        _cmd_query_agent(args, retriever)
        return


def _cmd_query_rag(args: argparse.Namespace, retriever: Retriever) -> None:
    """Execute RAG query mode."""
    try:
        cfg = LLMConfig()
        if getattr(args, "llm_model", None):
            cfg.model = args.llm_model
        if getattr(args, "llm_timeout", None):
            cfg.timeout_s = float(args.llm_timeout)
        llm = create_llm_client(cfg, backend=getattr(args, "llm_backend", None))
    except Exception as e:
        print("Failed to initialize LLM client:", e)
        out = baseline_extractive_summary(args.query, retriever, top_k=args.k)
        print(out)
        return
    
    try:
        out = rag_answer(args.query, retriever, llm, top_k=args.k)
        print(out)
    except Exception as e:
        msg = str(e)
        if "insufficient_quota" in msg or "429" in msg:
            print("LLM request failed (quota/429). Falling back to TF-IDF baseline.")
        else:
            print("LLM request failed. Falling back to TF-IDF baseline:", e)
        out = baseline_extractive_summary(args.query, retriever, top_k=args.k)
        print(out)


def _cmd_query_agent(args: argparse.Namespace, retriever: Retriever) -> None:
    """Execute agent query mode with multi-step retrieval."""
    if getattr(retriever, "vector_retriever", None) is None:
        if not getattr(args, "embed_model", None):
            print("Agent mode needs vector retrieval, but no vector index is available.")
            print("Fix: re-run with --embed-model, e.g.:")
            print(
                "  PYTHONPATH=src python -m lit_assistant query --dir data/papers --embed-model "
                "sentence-transformers/all-MiniLM-L6-v2 --mode agent --k 2 \"...\""
            )
            return
        retriever = ensure_retriever(args, rebuild=True)

    agent = SimpleAgent(retriever)
    require_multi = args.require_multi
    result = agent.run(args.query, top_k=args.k, require_multi_paper=require_multi)
    evidence = result["evidence"]

    if getattr(args, "show_evidence", False):
        print("Agent note:", result.get("note"))
        print("Evidence chunks:")
        for c in evidence[: args.k]:
            print(f"[{c.chunk_id}] score={c.score:.4f} paper={c.metadata.get('original_id')}")
            print((c.text or "").strip()[:400])
            print("---")
    else:
        print("Sources:")
        for c in evidence[: args.k]:
            print(_format_source_line(c))
    
    try:
        cfg = LLMConfig()
        if getattr(args, "llm_model", None):
            cfg.model = args.llm_model
        if getattr(args, "llm_timeout", None):
            cfg.timeout_s = float(args.llm_timeout)
        llm = create_llm_client(cfg, backend=getattr(args, "llm_backend", None))
    except Exception as e:
        print("LLM client not available, finishing with evidence only.")
        return
    
    resp = rag_answer_with_chunks(args.query, evidence[: args.k], llm)
    print("\nFinal Answer:\n")
    print(resp)
