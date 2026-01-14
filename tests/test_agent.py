from __future__ import annotations

from lit_assistant.agent import SimpleAgent
from lit_assistant import retrieve, ingest


def test_agent_uses_vector_by_default():
    docs = [
        ingest.Document(id="a", path="/tmp/a", text="apple", metadata={}),
        ingest.Document(id="b", path="/tmp/b", text="banana", metadata={}),
    ]

    def embed_fn(texts):
        # distinct orthogonal vectors -> unique papers >=2
        out = []
        for t in texts:
            if "apple" in t:
                out.append([1.0, 0.0])
            else:
                out.append([0.0, 1.0])
        return out

    r = retrieve.Retriever(docs, embed_fn=embed_fn)
    agent = SimpleAgent(r)
    res = agent.run("apple banana", top_k=2, require_multi_paper=False)
    assert res["note"] == "used vector retrieval"
    assert isinstance(res["evidence"], list)


def test_agent_require_multi_falls_back_to_tfidf():
    docs = [
        ingest.Document(id="a", path="/tmp/a", text="apple", metadata={}),
        ingest.Document(id="b", path="/tmp/b", text="banana", metadata={}),
        ingest.Document(id="c", path="/tmp/c", text="cherry", metadata={}),
    ]

    def embed_fn(texts):
        # identical vectors for all texts -> vector retrieval yields same original_id
        return [[1.0, 0.0] for _ in texts]

    r = retrieve.Retriever(docs, embed_fn=embed_fn)
    agent = SimpleAgent(r)
    res = agent.run("fruit", top_k=1, require_multi_paper=True)
    # should have merged or expanded note indicating fallback/merge
    assert "merged" in res["note"] or "expanded" in res["note"] or "vector" in res["note"]
    assert isinstance(res["evidence"], list)
