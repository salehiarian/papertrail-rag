from __future__ import annotations

import os

DEFAULT_PAPERS_DIR = os.path.join(os.getcwd(), "data/papers")

ENV_EMBED_MODEL = "LIT_EMBED_MODEL"
ENV_VECTOR_STORE_PATH = "LIT_VECTOR_STORE_PATH"
ENV_PAPERS_DIR = "LIT_PAPERS_DIR"
ENV_OPENAI_API_KEY = "OPENAI_API_KEY"
ENV_AI_API_KEY = "AI_API_KEY"

ENV_LLM_BACKEND = "LIT_LLM_BACKEND"  # openai|ollama
ENV_OLLAMA_HOST = "LIT_OLLAMA_HOST"  # e.g. http://localhost:11434
ENV_OLLAMA_MODEL = "LIT_OLLAMA_MODEL"  # e.g. llama3.2
ENV_OLLAMA_TIMEOUT_S = "LIT_OLLAMA_TIMEOUT_S"

DEFAULT_LLM_BACKEND = "openai"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_LLM_TEMPERATURE = 0.2
DEFAULT_LLM_MAX_OUTPUT_TOKENS = 600
DEFAULT_OPENAI_TIMEOUT_S = 30.0

DEFAULT_OLLAMA_HOST = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "llama3.2"
DEFAULT_OLLAMA_TIMEOUT_S = 180.0

DEFAULT_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200

TFIDF_STOP_WORDS = "english"
TFIDF_NGRAM_RANGE = (1, 2)
TFIDF_MAX_FEATURES = 50000

RAG_SYSTEM_PROMPT = (
	"You are a helpful assistant that answers questions using ONLY the provided"
	" evidence chunks. Do NOT invent facts not present in the chunks."
	" If the answer is not in the chunks, say so."
	"\n\nCITATIONS: Every claim must be cited. Use (chunk_id, p.N) or (FILE, p.N) format"
	" immediately after each sentence or claim. For example: 'The study found X (paper.pdf__chunk5, p.3).'"
	" Include chunk IDs for precise grounding."
)
RAG_PROMPT_TEMPLATE = (
	"CONTEXT:\n{context}\n\nQUESTION: {query}\n\n"
	"INSTRUCTIONS:\n"
	"- Provide a concise answer.\n"
	"- CITE EVERY CLAIM with (chunk_id, p.N) or (FILE, p.N) immediately after it.\n"
	"- Use chunk IDs from the context [chunk_id] markers.\n"
	"- Do not cite facts not in the chunks."
)

ANSWER_WITH_CITATION_TEMPLATE = "{answer} ({file}, {page})."

UNKNOWN_PAGE = "p.?"
