# Lit Assistant

Lightweight utilities for ingesting PDFs, building TF-IDF and optional vector indices, and answering queries via RAG.

## Quickstart (CLI)

This project supports Python 3.10–3.13 (recommended: 3.12).

- Create venv: `python3.12 -m venv .venv`
- Activate: `source .venv/bin/activate`
- Upgrade pip: `python -m pip install -U pip`

Install (choose one):

- Baseline (TF‑IDF only): `python -m pip install -e ".[dev]"`
- With OpenAI RAG support: `python -m pip install -e ".[dev,llm]"` (requires `OPENAI_API_KEY`)
- With local Ollama RAG support: `python -m pip install -e ".[dev]"` (no API key needed)
- With vector embeddings (optional): `python -m pip install -e ".[dev,embed]"` (see note below)

Run:

- Doctor (sanity checks): `python -m lit_assistant doctor`
- Build indices: `python -m lit_assistant build --dir data/papers`
- (Optional) Build with embeddings: `python -m lit_assistant build --dir data/papers --embed-model sentence-transformers/all-MiniLM-L6-v2`
- Query (RAG; falls back to baseline if LLM unavailable/quota): `python -m lit_assistant query --mode rag --k 5 "your question"`
- Query (RAG with Ollama): `python -m lit_assistant query --mode rag --llm-backend ollama --llm-model llama3.2 --k 5 "your question"`
- Query (baseline only): `python -m lit_assistant query --mode baseline --k 5 "your question"`

Note: `sentence-transformers` pulls in `torch`, which may not have wheels for all Python versions yet. If you encounter installation issues:

- Try Python 3.12 for the most reliable experience, or
- Install without the `embed` extra and run TF-IDF-only (baseline mode).

If you ever see an error like `cannot import name 'NDArray' from 'numpy._typing'`, your NumPy install is likely corrupted in the venv. Fix it with:

- `python -m pip install --force-reinstall --no-cache-dir "numpy<2"`

## Programmatic Startup

Use `initialize_app()` to build indices and optionally initialize an LLM client.

```python
from lit_assistant.startup import initialize_app
from lit_assistant.rag import rag_answer

retriever, llm = initialize_app(
    papers_dir="data/papers",
    embed_model="sentence-transformers/all-MiniLM-L6-v2",
)

if llm:
    print(rag_answer("What does paper X conclude?", retriever, llm, top_k=5))
```

## Configuration

Environment variables used by startup:

- `LIT_PAPERS_DIR`: default papers directory (falls back to `data/papers`).
- `LIT_EMBED_MODEL`: default sentence-transformers model name for embeddings.
- `LIT_VECTOR_STORE_PATH`: optional path to save the vector store.
- `OPENAI_API_KEY`: API key used by `initialize_app()` to create the LLM client.
- `LIT_LLM_BACKEND`: set to `ollama` to use a local model via Ollama (default: `openai`).
- `LIT_OLLAMA_HOST`: Ollama server URL (default: `http://localhost:11434`).
- `LIT_OLLAMA_MODEL`: Ollama model name (default: `llama3.2`).
- `LIT_OLLAMA_TIMEOUT_S`: Ollama request timeout seconds (default: `180`).

Key defaults:

- Ollama: host=`http://localhost:11434`, model=`llama3.2`, timeout_s=`180`
- TF‑IDF: stop_words=`english`, ngram_range=`(1, 2)`, max_features=`50000`
- Chunking: chunk_size=`1200`, chunk_overlap=`200`
- LLM defaults (OpenAI): model=`gpt-4o-mini`, temperature=`0.2`, max_output_tokens=`600`, timeout_s=`30`

Notes:

- `initialize_app()` passes the API key directly to the client; no need to set other client-specific env vars.
- If embeddings or the OpenAI client cannot be initialized, startup proceeds gracefully (vector index and/or LLM may be unavailable).

## Tests & CI

- Run locally: `pytest -q`
- CI: GitHub Actions workflow at `.github/workflows/tests.yml` runs the test suite on push/PR across Python 3.10–3.13.

## Package Entry

- `python -m lit_assistant` dispatches to the CLI in `lit_assistant.cli`.
