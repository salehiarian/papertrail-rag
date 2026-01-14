from __future__ import annotations

from lit_assistant import rag
from lit_assistant.retrieve import RetrievedChunk


class DummyRetriever:
    def __init__(self, chunks):
        self._chunks = chunks

    def retrieve(self, query, mode="vector", top_k=5):
        return self._chunks


class DummyRetrieverVectorMissing:
    def __init__(self, tfidf_chunks):
        self._tfidf_chunks = tfidf_chunks

    def retrieve(self, query, mode="vector", top_k=5):
        if mode == "vector":
            raise RuntimeError("Vector retriever not initialized")
        return self._tfidf_chunks


class DummyLLM:
    def __init__(self):
        self.last_prompt = None
        self.last_system = None

    def generate(self, prompt: str, *, system=None):
        self.last_prompt = prompt
        self.last_system = system
        return "DUMMY_ANSWER"


def test_format_retrieved_chunks():
    chunks = [RetrievedChunk(chunk_id="c1", score=1.0, text=" hello ", metadata={}, retriever="tfidf")]
    out = rag._format_retrieved_chunks(chunks)
    assert "[c1]" in out
    assert "hello" in out


def test_rag_answer_no_chunks():
    dr = DummyRetriever([])
    llm = DummyLLM()
    assert rag.rag_answer("q", dr, llm) == "(no retrieved chunks)"


def test_rag_answer_calls_llm():
    chunks = [RetrievedChunk(chunk_id="c1", score=1.0, text="content", metadata={}, retriever="vector")]
    dr = DummyRetriever(chunks)
    llm = DummyLLM()
    resp = rag.rag_answer("what?", dr, llm, top_k=1)
    assert "DUMMY_ANSWER" in resp
    assert "(" in resp and ")" in resp
    assert "CONTEXT:" in llm.last_prompt
    assert "QUESTION: what?" in llm.last_prompt


def test_rag_answer_falls_back_to_tfidf_when_vector_unavailable():
    chunks = [RetrievedChunk(chunk_id="t1", score=0.5, text="tfidf content", metadata={}, retriever="tfidf")]
    dr = DummyRetrieverVectorMissing(chunks)
    llm = DummyLLM()
    resp = rag.rag_answer("q", dr, llm, top_k=1)
    assert "DUMMY_ANSWER" in resp
    assert "(" in resp and ")" in resp
    assert "[t1]" in llm.last_prompt
