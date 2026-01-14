"""Simple indexing utilities: embed document chunks and store vectors.

This module provides a lightweight, dependency-light in-memory vector
store and helpers to embed `Document` objects produced by
`lit_assistant.ingest` and perform nearest-neighbor search using cosine
similarity.

Design choices:
- Embedding function is pluggable: pass any callable `embed_fn(texts) -> List[List[float]]`.
- If `sentence_transformers` is installed, a convenience `get_default_embed_fn`
  will return a ready-to-use embedder.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import json

try:
    from sentence_transformers import SentenceTransformer  # type: ignore
except Exception:  # pragma: no cover - optional import
    SentenceTransformer = None  # type: ignore

Vector = Sequence[float]

from .config import DEFAULT_EMBED_MODEL


def _dot(a: Vector, b: Vector) -> float:
    if len(a) != len(b):
        raise ValueError(f"Vector length mismatch: {len(a)} != {len(b)}")
    return sum(x * y for x, y in zip(a, b))


def _norm(a: Vector) -> float:
    return sqrt(sum(x * x for x in a))



def _ensure_normalized(v: Sequence[float], tol: float = 1e-6) -> List[float]:
    """Return a list representing a unit vector.

    If `v` is already (approximately) unit length, return it as a list
    without re-normalizing. This avoids redundant work when upstream
    embedders already return normalized vectors.
    """
    vec = list(v)
    n = _norm(vec)
    if n == 0:
        return [0.0 for _ in vec]
    if abs(n - 1.0) <= tol:
        return vec
    return [x / n for x in vec]


@dataclass
class IndexedItem:
    id: str
    vector: List[float]
    metadata: Dict[str, Any]
    text: str


class InMemoryVectorStore:
    """Very small in-memory vector store for demonstration and testing.

    - Use `add()` / `add_batch()` to insert items.
    - Use `search()` to retrieve top-k items by cosine similarity.
    """

    def __init__(self) -> None:
        self._items: List[IndexedItem] = []

    def add(self, id: str, vector: Sequence[float], metadata: Optional[Dict[str, Any]] = None, text: str = "") -> None:
        vec = _ensure_normalized(vector)
        self._items.append(IndexedItem(id=id, vector=vec, metadata=metadata or {}, text=text))

    def add_batch(self, items: Sequence[IndexedItem]) -> None:
        """
        Normalize each vector by delegating to `add()` to avoid
        inserting non-normalized vectors which would break similarity
        calculations.
        """
        for it in items:
            self.add(it.id, it.vector, metadata=it.metadata, text=it.text)

    def all_items(self) -> List[IndexedItem]:
        return list(self._items)
    
    
    def search(self, query_vector: Sequence[float], top_k: int = 5):
        normalized_query_vector = _ensure_normalized(query_vector)
        scores = [(item, _dot(normalized_query_vector, item.vector)) for item in self._items]  # dot == cosine now
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]


    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            for it in self._items:
                f.write(json.dumps({
                    "id": it.id,
                    "vector": it.vector,
                    "metadata": it.metadata,
                    "text": it.text,
                }) + "\n")

    @classmethod
    def load(cls, path: str) -> "InMemoryVectorStore":
        store = cls()
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                store.add(obj["id"], obj["vector"], obj.get("metadata"), obj.get("text", ""))
        return store




def get_default_embed_fn(model_name: str = DEFAULT_EMBED_MODEL) -> Callable[[Sequence[str]], List[List[float]]]:
    """Return a sentence-transformers embedding function if available.

    The returned function accepts a sequence of texts and returns a list
    of vectors. Raises RuntimeError if `sentence_transformers` is not
    installed.
    """
    if SentenceTransformer is None:
        raise RuntimeError("sentence_transformers is not installed. Install with `pip install sentence-transformers` or provide your own embed_fn.")

    model = SentenceTransformer(model_name)


    def embed_fn(texts: Sequence[str]) -> List[List[float]]:
        vecs = model.encode(
            list(texts),
            convert_to_numpy=True,
            normalize_embeddings=True,   # <-- big win
        )
        return [list(v) for v in vecs]

    return embed_fn


def embed_documents(doc_texts: Sequence[str], embed_fn: Callable[[Sequence[str]], List[List[float]]]) -> List[List[float]]:
    """Embed a sequence of document texts using `embed_fn`.

    This tiny wrapper keeps the higher-level code clear and testable.
    """
    return embed_fn(doc_texts)


def index_documents(docs: Sequence[Any], embed_fn: Callable[[Sequence[str]], List[List[float]]], store: Optional[InMemoryVectorStore] = None, id_fn: Optional[Callable[[Any, int], str]] = None) -> InMemoryVectorStore:
    """Embed and index a sequence of objects that have a `.text` attribute.

    - `docs`: sequence of objects with `.text`, `.id` (optional)
    - `embed_fn`: callable that maps list[str] -> list[list[float]]
    - `store`: optional store to insert into (new one created if None)
    - `id_fn`: optional function (doc, idx) -> id string
    """
    if store is None:
        store = InMemoryVectorStore()

    texts = [getattr(d, "text", "") for d in docs]
    vectors = embed_documents(texts, embed_fn)

    for i, (d, vec) in enumerate(zip(docs, vectors)):
        if id_fn:
            id_ = id_fn(d, i)
        else:
            id_ = getattr(d, "id", f"doc_{i}")
        store.add(id_, vec, metadata=getattr(d, "metadata", {}), text=getattr(d, "text", ""))

    return store


def query_index(query: str, embed_fn: Callable[[Sequence[str]], List[List[float]]], store: InMemoryVectorStore, top_k: int = 5) -> List[Tuple[IndexedItem, float]]:
    """Embed `query` and return top-k matching indexed items with scores."""
    qvec = embed_documents([query], embed_fn)[0]
    return store.search(qvec, top_k=top_k)
