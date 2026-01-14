"""Command-line interface for lit-assistant.

Dispatches to specialized command handlers (build, query, doctor) which are
implemented in separate modules (build.py, query.py, health.py).
"""
from __future__ import annotations

import argparse
from typing import List

from .build import cmd_build
from .query import cmd_query
from .health import run_all_checks
from .config import (
    DEFAULT_PAPERS_DIR,
    DEFAULT_OPENAI_MODEL,
    DEFAULT_OLLAMA_MODEL,
)


def cmd_doctor(_args: argparse.Namespace) -> int:
    """Run local environment checks (delegates to health module)."""
    return run_all_checks()


def main(argv: List[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="lit-review-assistant CLI")
    sub = p.add_subparsers(dest="cmd")

    b = sub.add_parser("build", help="Ingest PDFs and build indices")
    b.add_argument("--dir", default=DEFAULT_PAPERS_DIR)
    b.add_argument("--embed-model", default=None, help="sentence-transformers model name or omit to skip vector index")
    b.add_argument("--store", default=None, help="optional path to save vector store")

    q = sub.add_parser("query", help="Run a query against built indices")
    q.add_argument("--dir", default=DEFAULT_PAPERS_DIR, help="papers directory (used to auto-build indices if needed)")
    q.add_argument("--embed-model", default=None, help="sentence-transformers model name or omit to skip vector index")
    q.add_argument("--store", default=None, help="optional path to save vector store")
    q.add_argument("--mode", choices=["baseline", "rag", "agent"], default="rag")
    q.add_argument(
        "--llm-backend",
        choices=["openai", "ollama"],
        default="openai",
        help="LLM backend for rag/agent modes (openai requires OPENAI_API_KEY; ollama uses local server)",
    )
    q.add_argument(
        "--llm-model",
        default=None,
        help=f"Model name for the selected backend (e.g. {DEFAULT_OPENAI_MODEL} or {DEFAULT_OLLAMA_MODEL})",
    )
    q.add_argument(
        "--llm-timeout",
        default=None,
        help="LLM request timeout in seconds (use a higher value for Ollama on CPU)",
    )
    q.add_argument("--k", type=int, default=5)
    q.add_argument(
        "--show-evidence",
        action="store_true",
        help="agent: print retrieved chunk text (default: show a short sources list)",
    )
    q.add_argument("--require-multi", action="store_true", dest="require_multi", help="agent: require evidence from >=2 papers")
    q.add_argument("query", nargs="+", help="Query text")

    d = sub.add_parser("doctor", help="Check environment and dependencies")

    args = p.parse_args(argv)
    if args.cmd == "build":
        cmd_build(args)
    elif args.cmd == "query":
        args.query = " ".join(args.query)
        cmd_query(args)
    elif args.cmd == "doctor":
        raise SystemExit(cmd_doctor(args))
    else:
        p.print_help()


if __name__ == "__main__":
    main()
