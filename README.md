# PaperTrail — Cited PDF Research Q&A (TF-IDF + Embeddings + RAG)

Lightweight utilities for ingesting PDFs, building TF-IDF and optional vector indices, and answering queries via RAG.

## Quickstart (CLI)

Works on **Python 3.10–3.13** (best experience: **3.12**).

### 1) Set up a virtual environment

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
```

### 2) Install (pick what you need)

```bash
# TF-IDF baseline only
python -m pip install -e ".[dev]"

# OpenAI RAG (requires OPENAI_API_KEY)
python -m pip install -e ".[dev,llm]"

# Vector embeddings (optional; installs sentence-transformers/torch)
python -m pip install -e ".[dev,embed]"
```

### 3) Run

```bash
python -m lit_assistant doctor
python -m lit_assistant build --dir data/papers

# Build with embeddings (optional)
python -m lit_assistant build --dir data/papers --embed-model sentence-transformers/all-MiniLM-L6-v2

# Ask a question (RAG; falls back to baseline if LLM isn’t available)
python -m lit_assistant query --mode rag --k 5 "your question"

# Baseline only
python -m lit_assistant query --mode baseline --k 5 "your question"

# Use Ollama instead of OpenAI
python -m lit_assistant query --mode rag --llm-backend ollama --llm-model llama3.2 --k 5 "your question"
```

### Notes

- `sentence-transformers` pulls in **torch**—if install issues pop up, use **Python 3.12** or skip `.[dev,embed]` and run TF-IDF baseline only.
- If you see `cannot import name 'NDArray' from 'numpy._typing'`, reinstall NumPy:

```bash
python -m pip install --force-reinstall --no-cache-dir "numpy<2"
```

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

You can configure the app via environment variables (optional):

- `LIT_PAPERS_DIR` — papers folder (default: `data/papers`)
- `LIT_EMBED_MODEL` — sentence-transformers model for vector search (optional)
- `LIT_VECTOR_STORE_PATH` — path to save/load the vector store (optional)
- `OPENAI_API_KEY` — required for OpenAI RAG mode
- `LIT_LLM_BACKEND` — `openai` (default) or `ollama`
- `LIT_OLLAMA_HOST`, `LIT_OLLAMA_MODEL`, `LIT_OLLAMA_TIMEOUT_S` — Ollama settings (defaults: `http://localhost:11434`, `llama3.2`, `180s`)

Key defaults: chunking `1200/200`, TF-IDF uses English stopwords + (1,2)-grams, OpenAI defaults to `gpt-4o-mini`.

## Tests & CI

- Run tests locally: `pytest -q`
- CI runs on push/PR via GitHub Actions (see `.github/workflows/tests.yml`).
