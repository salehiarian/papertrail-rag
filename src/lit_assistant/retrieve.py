"""Retrieval helpers: TF-IDF and vector (semantic) retrieval.

Expose a simple, consistent output type `RetrievedChunk` and a
`Retriever` class that supports `mode="tfidf"` and `mode="vector"`.

Usage:
  r = Retriever(docs, embed_fn=..., store=...)  # build indexes
  results = r.retrieve("query text", mode="tfidf", top_k=5)

Also provide `init_retriever(...)` and `retrieve(...)` convenience
wrappers that use a module-level default retriever.
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

from .ingest import Document
from .index import InMemoryVectorStore, IndexedItem, index_documents
from .config import TFIDF_STOP_WORDS, TFIDF_NGRAM_RANGE, TFIDF_MAX_FEATURES

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
except Exception:  # pragma: no cover - helpful error message at runtime
    TfidfVectorizer = None  # type: ignore


@dataclass
class RetrievedChunk:
    chunk_id: str
    score: float
    text: str
    metadata: Dict[str, object]
    retriever: str  # "tfidf" or "vector"


class TFIDFRetriever:
    def __init__(self, docs: Sequence[Document]):
        if TfidfVectorizer is None:
            raise RuntimeError("scikit-learn is required for TF-IDF retrieval. Install with `pip install scikit-learn`.")

        self.chunks: List[Document] = list(docs)
        texts = [getattr(d, "text", "") for d in self.chunks]
        self.vectorizer = TfidfVectorizer(stop_words=TFIDF_STOP_WORDS, ngram_range=TFIDF_NGRAM_RANGE, max_features=TFIDF_MAX_FEATURES)
        try:
            self.doc_matrix = self.vectorizer.fit_transform(texts)
        except ValueError as e:
            if "empty vocabulary" in str(e):
                try:
                    self.vectorizer = TfidfVectorizer(stop_words=None, ngram_range=TFIDF_NGRAM_RANGE, max_features=TFIDF_MAX_FEATURES)
                    self.doc_matrix = self.vectorizer.fit_transform(texts)
                except Exception:
                    self.doc_matrix = np.zeros((len(texts), 1))

                    class _DummyVec:
                        def transform(self, _texts):
                            return np.zeros((len(_texts), 1))

                    self.vectorizer = _DummyVec()
            else:
                raise
        for d in self.chunks:
            d.metadata.setdefault("original_id", d.id)

    def query(self, query: str, top_k: int = 5) -> List[RetrievedChunk]:
        q = self.vectorizer.transform([query])
        result = self.doc_matrix @ q.T
        if hasattr(result, "toarray"):
            scores = result.toarray().ravel()
        else:
            scores = result.ravel()
        if len(scores) == 0:
            return []

        idx = np.argsort(scores)[-top_k:][::-1]
        out: List[RetrievedChunk] = []
        for i in idx:
            if scores[i] <= 0:
                continue
            d = self.chunks[i]
            out.append(RetrievedChunk(chunk_id=d.id, score=float(scores[i]), text=d.text or "", metadata=d.metadata, retriever="tfidf"))
        return out


class VectorRetriever:
    def __init__(self, store: InMemoryVectorStore, embed_fn: Callable[[Sequence[str]], List[List[float]]]):
        self.store = store
        self.embed_fn = embed_fn

    def query(self, query: str, top_k: int = 5) -> List[RetrievedChunk]:
        qvec = self.embed_fn([query])[0]
        results = self.store.search(qvec, top_k=top_k)
        out: List[RetrievedChunk] = []

        for item, score in results:
            out.append(RetrievedChunk(chunk_id=item.id, score=float(score), text=item.text or "", metadata=item.metadata or {}, retriever="vector"))
        return out


class Retriever:
    """High-level retriever holding both TF-IDF and vector indices.

    Build with a list of `Document` objects. Provide an `embed_fn` and/or
    `store` to enable vector retrieval; TF-IDF is always available (if
    scikit-learn is installed).
    """

    def __init__(self, docs: Sequence[Document], embed_fn: Optional[Callable[[Sequence[str]], List[List[float]]]] = None, store: Optional[InMemoryVectorStore] = None):
        self.docs = list(docs)
        self.tfidf = TFIDFRetriever(self.docs)

        self.embed_fn = embed_fn
        if store is not None:
            self.store = store
        elif embed_fn is not None:
            self.store = InMemoryVectorStore()
            index_documents(self.docs, embed_fn, store=self.store)
        else:
            self.store = None

        self.vector_retriever = VectorRetriever(self.store, self.embed_fn) if (self.store is not None and self.embed_fn is not None) else None

    def retrieve(self, query: str, mode: str = "tfidf", top_k: int = 5) -> List[RetrievedChunk]:
        if mode == "tfidf":
            return self.tfidf.query(query, top_k=top_k)
        
        if mode == "vector":
            if self.vector_retriever is None:
                raise RuntimeError("Vector retriever not initialized: provide `embed_fn` and/or `store` when constructing Retriever.")
            return self.vector_retriever.query(query, top_k=top_k)
        raise ValueError(f"Unknown mode: {mode}")


_DEFAULT_RETRIEVER: Optional[Retriever] = None


def init_retriever(docs: Sequence[Document], embed_fn: Optional[Callable[[Sequence[str]], List[List[float]]]] = None, store: Optional[InMemoryVectorStore] = None) -> None:
    """Initialize the module-level default retriever used by `retrieve()`.

    Call this once at application startup with your chunks, and optionally
    an `embed_fn` and/or `store` for vector retrieval.
    """
    global _DEFAULT_RETRIEVER
    _DEFAULT_RETRIEVER = Retriever(docs, embed_fn=embed_fn, store=store)


def retrieve(query: str, mode: str = "tfidf", top_k: int = 5) -> List[RetrievedChunk]:
    """Convenience wrapper using the default retriever.

    Raises RuntimeError if `init_retriever()` has not been called.
    """
    if _DEFAULT_RETRIEVER is None:
        raise RuntimeError("Default retriever not initialized. Call init_retriever(docs, ...) first.")
    return _DEFAULT_RETRIEVER.retrieve(query, mode=mode, top_k=top_k)
