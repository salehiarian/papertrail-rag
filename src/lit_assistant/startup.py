from __future__ import annotations

import os
from typing import Optional, Tuple

from .config import (
    DEFAULT_PAPERS_DIR,
    ENV_EMBED_MODEL,
    ENV_VECTOR_STORE_PATH,
    ENV_PAPERS_DIR,
    ENV_OPENAI_API_KEY,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)

from .ingest import load_and_parse_pdfs, split_documents, Document
from .index import get_default_embed_fn, InMemoryVectorStore, index_documents
from .retrieve import init_retriever, Retriever
from .llm import create_llm_client, LLMConfig, LLMClient


def initialize_app(
    papers_dir: Optional[str] = None,
    embed_model: Optional[str] = None,
    store_path: Optional[str] = None,
    llm_cfg: Optional[LLMConfig] = None,
    api_key: Optional[str] = None,
) -> Tuple[Retriever, Optional[LLMClient]]:
    """Initialize the app components and return (retriever, llm_client).

    - Builds TF-IDF (always) and optional vector index when `embed_model` is
      provided (or when `get_default_embed_fn` succeeds).
    - Calls `init_retriever(...)` which sets the module-level default used by
      convenience helpers.
        - Attempts to initialize an LLM client when configuration is available:
            - OpenAI: requires `OPENAI_API_KEY` (or pass `api_key`)
            - Ollama: local model via `LIT_LLM_BACKEND=ollama`

            Returns None if the LLM client cannot be created.

    This mirrors the CLI's `build_indices` behavior but exposes an importable
    initializer other programs (and tests) can call.
    """
    papers_dir = papers_dir or os.environ.get(ENV_PAPERS_DIR, DEFAULT_PAPERS_DIR)

    docs = load_and_parse_pdfs(papers_dir)
    chunks = split_documents(docs, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)

    embed_fn = None
    store = None
    if embed_model is None:
        embed_model = os.environ.get(ENV_EMBED_MODEL)

    if embed_model is not None:
        try:
            embed_fn = get_default_embed_fn(embed_model)
            store = index_documents(chunks, embed_fn)
            if store_path is None:
                store_path = os.environ.get(ENV_VECTOR_STORE_PATH)
            if store_path:
                try:
                    store.save(store_path)
                except Exception:
                    # don't fail startup just for optional save
                    pass
        except Exception:
            embed_fn = None
            store = None

    # initialize module-level default retriever
    init_retriever(chunks, embed_fn=embed_fn, store=store)
    from .retrieve import _DEFAULT_RETRIEVER

    llm_client: Optional[LLMClient] = None
    try:
        cfg = llm_cfg or LLMConfig()
        llm_client = create_llm_client(cfg, api_key=api_key)
    except Exception:
        llm_client = None

    return _DEFAULT_RETRIEVER, llm_client
