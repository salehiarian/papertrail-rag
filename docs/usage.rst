Usage & Startup
===============

Programmatic Startup
--------------------

Use ``initialize_app()`` to build indices and optionally initialize an LLM client.

.. code-block:: python

   from lit_assistant.startup import initialize_app
   from lit_assistant.rag import rag_answer

   retriever, llm = initialize_app(
       papers_dir="data/papers",
       embed_model="sentence-transformers/all-MiniLM-L6-v2",  # optional
   )

   if llm:
       print(rag_answer("What does paper X conclude?", retriever, llm, top_k=5))

Configuration
-------------

Environment variables used by startup:

* ``LIT_PAPERS_DIR``: Default papers directory (falls back to ``data/papers``).
* ``LIT_EMBED_MODEL``: Default sentence-transformers model name for embeddings.
* ``LIT_VECTOR_STORE_PATH``: Optional path to save the vector store.
* ``OPENAI_API_KEY``: API key used to create the LLM client.
* ``LIT_LLM_BACKEND``: LLM backend (``openai`` or ``ollama``).
* ``LIT_OLLAMA_HOST``: Ollama server URL (default: ``http://localhost:11434``).
* ``LIT_OLLAMA_MODEL``: Ollama model name (default: ``llama3.2``).
* ``LIT_OLLAMA_TIMEOUT_S``: Ollama request timeout seconds (default: ``180``).

Key defaults
~~~~~~~~~~~~

* Ollama: host=``http://localhost:11434``, model=``llama3.2``, timeout_s=``180``
* TF-IDF: stop_words=``english``, ngram_range=``(1, 2)``, max_features=``50000``

CLI
---

Run the CLI via the package entrypoint:

.. code-block:: bash

   python -m lit_assistant build --dir data/papers --embed-model sentence-transformers/all-MiniLM-L6-v2
   python -m lit_assistant query --mode rag --k 5 "your question"

    # RAG using a local model via Ollama
    python -m lit_assistant query --mode rag --llm-backend ollama --llm-model llama3.2 --llm-timeout 300 --k 5 "your question"
