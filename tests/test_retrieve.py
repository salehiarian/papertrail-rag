from pathlib import Path

import pytest

from lit_assistant import retrieve, ingest


def test_tfidf_basic_ranking():
    docs = [
        ingest.Document(id="d1", path="/tmp/d1", text="apple apple banana", metadata={}),
        ingest.Document(id="d2", path="/tmp/d2", text="banana orange", metadata={}),
        ingest.Document(id="d3", path="/tmp/d3", text="apple orange", metadata={}),
    ]

    r = retrieve.Retriever(docs)
    res = r.retrieve("apple", mode="tfidf", top_k=2)
    assert len(res) <= 2
    # doc(s) containing 'apple' should appear and d1 has higher TF
    ids = [c.chunk_id for c in res]
    assert "d1" in ids


def test_tfidf_skips_nonpositive():
    docs = [ingest.Document(id="d1", path="/tmp/d1", text="apple", metadata={})]
    r = retrieve.Retriever(docs)
    # query with unknown token should produce zero scores and result []
    res = r.retrieve("qzxqzx", mode="tfidf", top_k=5)
    assert res == []


def test_vector_retriever_basic_and_builds_store():
    docs = [
        ingest.Document(id="a", path="/tmp/a", text="a", metadata={}),
        ingest.Document(id="b", path="/tmp/b", text="b", metadata={}),
        ingest.Document(id="c", path="/tmp/c", text="c", metadata={}),
    ]

    def embed_fn(texts):
        out = []
        for t in texts:
            if t == "a":
                out.append([1.0, 0.0])
            elif t == "b":
                out.append([0.0, 1.0])
            else:
                out.append([0.6, 0.8])
        return out

    r = retrieve.Retriever(docs, embed_fn=embed_fn)
    res = r.retrieve("a", mode="vector", top_k=1)
    assert len(res) == 1
    assert res[0].chunk_id == "a"


def test_vector_mode_not_initialized_raises():
    docs = [ingest.Document(id="d", path="/tmp/d", text="x", metadata={})]
    r = retrieve.Retriever(docs)
    with pytest.raises(RuntimeError):
        r.retrieve("x", mode="vector", top_k=1)


def test_module_level_init_and_retrieve_and_cleanup():
    docs = [ingest.Document(id="a", path="/tmp/a", text="a", metadata={})]

    def embed_fn(texts):
        return [[1.0, 0.0] for _ in texts]

    retrieve.init_retriever(docs, embed_fn=embed_fn)
    try:
        res = retrieve.retrieve("a", mode="vector", top_k=1)
        assert len(res) == 1
        assert res[0].chunk_id == "a"
    finally:
        # cleanup global state so other tests aren't affected
        retrieve._DEFAULT_RETRIEVER = None


def test_tfidf_original_id_metadata_present():
    docs = [ingest.Document(id="doc1", path="/tmp/doc1", text="foo", metadata={})]
    r = retrieve.Retriever(docs)
    # TF-IDF retriever ensures original_id is set
    for d in r.tfidf.chunks:
        assert "original_id" in d.metadata
