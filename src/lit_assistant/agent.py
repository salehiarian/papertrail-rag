from __future__ import annotations

from typing import List, Dict

from .retrieve import Retriever, RetrievedChunk


class SimpleAgent:
    """Lightweight agent that plans retrieval steps and enforces simple rules.

    Tools exposed to the agent:
    - retrieve_tfidf(query, k)
    - retrieve_vector(query, k)

    The agent returns a dict with `answer` and `evidence` (list of RetrievedChunk).
    """

    def __init__(self, retriever: Retriever):
        self.retriever = retriever

    def retrieve_tfidf(self, query: str, k: int = 5) -> List[RetrievedChunk]:
        return self.retriever.retrieve(query, mode="tfidf", top_k=k)

    def retrieve_vector(self, query: str, k: int = 5) -> List[RetrievedChunk]:
        return self.retriever.retrieve(query, mode="vector", top_k=k)

    def _unique_papers(self, chunks: List[RetrievedChunk]) -> int:
        return len({c.metadata.get("original_id") for c in chunks})

    def run(self, query: str, top_k: int = 5, require_multi_paper: bool = False) -> Dict[str, object]:
        """Plan: do a vector retrieval, if require_multi_paper ensure evidence from >=2 papers.

        If insufficient, expand search (increase k) and/or fall back to TF-IDF to gather more
        evidence. Returns {'query': used_query, 'evidence': [...], 'note': str}
        """
        used_query = query
        k = top_k
        chunks = self.retrieve_vector(used_query, k=k)

        note = "used vector retrieval"
        if require_multi_paper:
            uniq = self._unique_papers(chunks)
            if uniq < 2:
                k2 = min(50, k * 4)
                more = self.retrieve_vector(used_query, k=k2)
                chunks = more
                uniq = self._unique_papers(chunks)
                note = f"expanded vector retrieval to k={k2} (unique papers={uniq})"

            if uniq < 2:
                tf = self.retrieve_tfidf(used_query, k=50)
                combined = {c.chunk_id: c for c in (chunks + tf)}
                chunks = sorted(combined.values(), key=lambda c: c.score, reverse=True)[:k2]
                note = f"merged vector+tfidf results (unique papers={self._unique_papers(chunks)})"

        return {"query": used_query, "evidence": chunks, "note": note}
