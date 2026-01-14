import json
import math
from pathlib import Path

import pytest

from lit_assistant import index


def approx_norm(v, tol=1e-6):
    return abs(math.sqrt(sum(x * x for x in v)) - 1.0) <= tol


def test_dot_length_mismatch():
    with pytest.raises(ValueError):
        index._dot([1, 2], [1])


def test_ensure_normalized_and_norm_behavior():
    # zero vector stays zero
    z = index._ensure_normalized([0.0, 0.0])
    assert z == [0.0, 0.0]

    # non-unit vector is normalized
    v = index._ensure_normalized([2.0, 0.0])
    assert approx_norm(v)

    # already-unit vector returned as list roughly equal
    u = [1.0, 0.0]
    out = index._ensure_normalized(u)
    assert out == u


def test_add_and_search_ordering():
    store = index.InMemoryVectorStore()
    store.add("a", [1.0, 0.0], metadata={"k": 1}, text="A")
    store.add("b", [0.0, 1.0], metadata={"k": 2}, text="B")

    res = store.search([1.0, 0.0], top_k=2)
    assert res[0][0].id == "a"
    assert res[1][0].id == "b"


def test_add_batch_normalizes():
    item = index.IndexedItem(id="x", vector=[3.0, 0.0], metadata={}, text="x")
    store = index.InMemoryVectorStore()
    store.add_batch([item])
    stored = store.all_items()[0]
    assert approx_norm(stored.vector)


def test_save_and_load(tmp_path: Path):
    store = index.InMemoryVectorStore()
    store.add("p", [3.0, 4.0], metadata={"a": 1}, text="p")
    out = tmp_path / "store.jsonl"
    store.save(str(out))

    loaded = index.InMemoryVectorStore.load(str(out))
    items = loaded.all_items()
    assert len(items) == 1
    assert items[0].id == "p"
    # vector should be normalized
    assert approx_norm(items[0].vector)


def test_index_documents_and_query_index():
    class D:
        def __init__(self, text, id=None):
            self.text = text
            self.id = id
            self.metadata = {}

    docs = [D("one", id="doc1"), D("two", id="doc2")]

    def embed_fn(texts):
        out = []
        for t in texts:
            if t == "one":
                out.append([1.0, 0.0])
            else:
                out.append([0.0, 1.0])
        return out

    store = index.index_documents(docs, embed_fn)
    # query_index should return the item whose vector aligns with the query
    results = index.query_index("one", embed_fn, store, top_k=1)
    assert results[0][0].id == "doc1"


def test_get_default_embed_fn_raises_when_missing(monkeypatch):
    monkeypatch.setattr(index, "SentenceTransformer", None)
    with pytest.raises(RuntimeError):
        index.get_default_embed_fn()
