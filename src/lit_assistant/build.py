"""Index building operations."""
from __future__ import annotations

import argparse
import os

from .ingest import load_and_parse_pdfs, split_documents
from .index import get_default_embed_fn, index_documents, InMemoryVectorStore
from .retrieve import init_retriever, Retriever
from .config import CHUNK_SIZE, CHUNK_OVERLAP


def build_indices(papers_dir: str, embed_model: str | None = None, store_path: str | None = None) -> Retriever:
    """Build and initialize TF-IDF and optional vector indices.
    
    Args:
        papers_dir: Directory containing PDF files
        embed_model: Optional sentence-transformers model name for vector embeddings
        store_path: Optional path to save/load the vector store
    
    Returns:
        Initialized Retriever with both TF-IDF and optional vector indices
    """
    docs = load_and_parse_pdfs(papers_dir)
    chunks = split_documents(docs, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)

    embed_fn = None
    store = None
    if embed_model is not None:
        try:
            embed_fn = get_default_embed_fn(embed_model)

            if store_path and os.path.exists(store_path):
                print(f"Loading vector store from {store_path}")
                store = InMemoryVectorStore.load(store_path)
            else:
                print("Building vector embeddings...")
                store = index_documents(chunks, embed_fn)
                if store_path:
                    print(f"Saving vector store to {store_path}")
                    store.save(store_path)
        except Exception as e:
            print("Warning: failed to initialize embedder, continuing without vector index:", e)
            embed_fn = None
            store = None

    init_retriever(chunks, embed_fn=embed_fn, store=store)
    from .retrieve import _DEFAULT_RETRIEVER
    return _DEFAULT_RETRIEVER



def ensure_retriever(args: argparse.Namespace, *, rebuild: bool = False) -> Retriever:
    """Return an initialized Retriever, building indices if needed.

    `query` runs in a fresh process, so the module-level default retriever may
    not exist yet. This helper centralizes the logic for (re)building indices
    and returning the active retriever.
    """
    from .retrieve import _DEFAULT_RETRIEVER

    if rebuild or _DEFAULT_RETRIEVER is None:
        return build_indices(args.dir, embed_model=args.embed_model, store_path=args.store)
    return _DEFAULT_RETRIEVER


def cmd_build(args: argparse.Namespace) -> None:
    """Build indices from papers directory."""
    retriever = ensure_retriever(args, rebuild=True)
    print(f"Built retriever with {len(retriever.docs)} chunks.")
