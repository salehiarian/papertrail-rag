"""Demo: ingest PDFs, split into chunks, embed, index, and query.

Usage:
    python scripts/demo_index.py [directory]

Defaults to `data/papers` and uses a simple char-count embedder for demo.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from lit_assistant import ingest, index


def simple_char_embedder(texts: Sequence[str]):
    VOC = list("abcdefghijklmnopqrstuvwxyz0123456789 ")

    def vec_for(t: str):
        t = (t or "").lower()
        L = max(len(t), 1)
        return [t.count(c) / L for c in VOC]

    return [vec_for(t) for t in texts]


def main(argv: Sequence[str] | None = None):
    p = argparse.ArgumentParser()
    p.add_argument("directory", nargs="?", default="data/papers")
    p.add_argument("--chunk_size", type=int, default=500)
    p.add_argument("--chunk_overlap", type=int, default=50)
    p.add_argument("--top_k", type=int, default=3)
    args = p.parse_args(argv)

    dir_path = Path(args.directory)
    print("Demo ingest -> split -> index -> query")
    print("Directory:", dir_path)

    try:
        docs = ingest.load_and_parse_pdfs(str(dir_path))
    except FileNotFoundError:
        print("No directory found:", dir_path)
        return

    if not docs:
        print("No PDF files found in:", dir_path)
        return

    print(f"Loaded {len(docs)} documents")
    chunks = ingest.split_documents(docs, chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap)
    print(f"Split into {len(chunks)} chunks")

    embed_fn = simple_char_embedder
    store = index.index_documents(chunks, embed_fn=embed_fn)

    # prompt user for a query (simple demo)
    q = input("Query> ")
    if not q:
        print("No query provided, exiting")
        return

    results = index.query_index(q, embed_fn=embed_fn, store=store, top_k=args.top_k)
    print(f"Top {len(results)} results:")
    for it, score in results:
        print(f"- id={it.id} score={score:.4f} original={it.metadata.get('original_id')}")
        print(it.text[:300].replace('\n', ' '))
        print()


# Expose `main(argv)` for programmatic invocation; no module-level
# `if __name__ == '__main__'` guard so this demo can be launched from
# the central package entrypoint.
