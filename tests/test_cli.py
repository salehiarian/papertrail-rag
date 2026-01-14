from __future__ import annotations

import os

from lit_assistant import cli, build, query
from lit_assistant import retrieve, ingest


def test_build_indices_initializes_retriever(monkeypatch, tmp_path):
    # stub out PDF loading and splitting
    docs = [ingest.Document(id="d1", path="/tmp/d1", text="x", metadata={})]
    chunks = docs

    monkeypatch.setattr(build, "load_and_parse_pdfs", lambda p: docs)
    monkeypatch.setattr(build, "split_documents", lambda ds, chunk_size, chunk_overlap: chunks)

    # call build_indices without embed_model to avoid embedding
    retriever = build.build_indices(str(tmp_path))
    assert retriever is not None
    assert len(retriever.docs) == len(chunks)


def test_cmd_query_auto_builds_when_default_missing(monkeypatch, tmp_path, capsys):
    # Ensure no default retriever exists
    retrieve._DEFAULT_RETRIEVER = None

    docs = [ingest.Document(id="d1", path="/tmp/d1", text="apple", metadata={})]
    monkeypatch.setattr(build, "load_and_parse_pdfs", lambda p: docs)
    monkeypatch.setattr(build, "split_documents", lambda ds, chunk_size, chunk_overlap: docs)

    args = type(
        "Args",
        (),
        {
            "dir": str(tmp_path),
            "embed_model": None,
            "store": None,
            "mode": "baseline",
            "k": 2,
            "require_multi": False,
            "query": "apple",
        },
    )()

    query.cmd_query(args)
    out = capsys.readouterr().out
    assert "Default retriever not initialized" not in out
    assert "TF-IDF" in out


def test_cmd_query_rag_quota_falls_back_to_baseline(monkeypatch, tmp_path, capsys):
    retrieve._DEFAULT_RETRIEVER = None

    docs = [ingest.Document(id="d1", path="/tmp/d1", text="apple apple", metadata={})]
    monkeypatch.setattr(build, "load_and_parse_pdfs", lambda p: docs)
    monkeypatch.setattr(build, "split_documents", lambda ds, chunk_size, chunk_overlap: docs)

    class _FakeLLM:
        def generate(self, prompt: str, *, system=None):
            raise RuntimeError("Error code: 429 - {'error': {'code': 'insufficient_quota'}}")

    monkeypatch.setattr(query, "create_llm_client", lambda *_a, **_k: _FakeLLM())

    args = type(
        "Args",
        (),
        {
            "dir": str(tmp_path),
            "embed_model": None,
            "store": None,
            "mode": "rag",
            "llm_backend": "openai",
            "llm_model": None,
            "k": 2,
            "require_multi": False,
            "query": "apple",
        },
    )()

    query.cmd_query(args)
    out = capsys.readouterr().out
    assert "Falling back" in out
    assert "TF-IDF" in out


def test_doctor_ok(capsys):
    args = type("Args", (), {})()
    code = cli.cmd_doctor(args)
    out = capsys.readouterr().out
    assert code == 0
    assert "pip check" in out
    assert "NumPy ok" in out


def test_doctor_numpy_failure_prints_fix(monkeypatch, capsys):
    import lit_assistant.health as health
    monkeypatch.setattr(health, "check_numpy_typing", lambda: (False, "NumPy typing import failed: boom"))

    args = type("Args", (), {})()
    code = cli.cmd_doctor(args)
    out = capsys.readouterr().out
    assert code == 1
    assert "--force-reinstall" in out
    assert "numpy<2" in out


def test_cmd_query_agent_requires_vector_index(monkeypatch, tmp_path, capsys):
    # Ensure no default retriever exists
    retrieve._DEFAULT_RETRIEVER = None

    # stub out PDF loading and splitting
    docs = [ingest.Document(id="d1", path="/tmp/d1", text="apple", metadata={})]
    monkeypatch.setattr(build, "load_and_parse_pdfs", lambda p: docs)
    monkeypatch.setattr(build, "split_documents", lambda ds, chunk_size, chunk_overlap: docs)

    args = type(
        "Args",
        (),
        {
            "dir": str(tmp_path),
            "embed_model": None,
            "store": None,
            "mode": "agent",
            "llm_backend": "ollama",
            "llm_model": "llama3.2",
            "llm_timeout": 1,
            "k": 2,
            "require_multi": False,
            "query": "apple",
        },
    )()

    query.cmd_query(args)
    out = capsys.readouterr().out
    assert "Agent mode needs vector retrieval" in out


def test_cmd_query_agent_sources_format(monkeypatch, tmp_path, capsys):
    # Provide an already-initialized retriever so cmd_query doesn't rebuild.
    class _FakeRetriever:
        vector_retriever = object()

    monkeypatch.setattr(build, "ensure_retriever", lambda *_a, **_k: _FakeRetriever())

    class _Chunk:
        def __init__(self, original_id: str, page_start: int, score: float):
            self.metadata = {"original_id": original_id, "page_start": page_start}
            self.score = score
            self.text = "x"
            self.chunk_id = "cid"

    evidence = [
        _Chunk("paperA.pdf", 0, 0.9),
        _Chunk("subdir/paperB.pdf", 2, 0.123456),
    ]

    class _FakeAgent:
        def __init__(self, _r):
            pass

        def run(self, _q, top_k=5, require_multi_paper=False):
            return {"evidence": evidence, "note": "x"}

    monkeypatch.setattr(query, "SimpleAgent", _FakeAgent)
    monkeypatch.setattr(query, "create_llm_client", lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("no llm")))

    args = type(
        "Args",
        (),
        {
            "dir": str(tmp_path),
            "embed_model": None,
            "store": None,
            "mode": "agent",
            "llm_backend": "ollama",
            "llm_model": "llama3.2",
            "llm_timeout": 1,
            "k": 2,
            "require_multi": False,
            "show_evidence": False,
            "query": "q",
        },
    )()

    query.cmd_query(args)
