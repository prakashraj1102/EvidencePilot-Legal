from __future__ import annotations

import pytest

from evidencepilot.legal_retrieval import LegalRetrievalService


class FakeRetriever:
    def __init__(self, rows):
        self.rows = rows
        self.calls = []
        self.closed = False

    def retrieve(self, query, candidate_k=20):
        self.calls.append((query, candidate_k))
        return self.rows[:candidate_k]

    def close(self):
        self.closed = True


class FakeReranker:
    def __init__(self):
        self.calls = []
        self.closed = False

    def rerank(self, query, candidates, candidate_k=20):
        self.calls.append((query, len(candidates), candidate_k))
        return sorted(candidates, key=lambda row: row["score"], reverse=True)

    def close(self):
        self.closed = True


def candidate(chunk_id, score, **metadata):
    return {
        "chunk_id": chunk_id,
        "score": score,
        "text": f"Passage {chunk_id}",
        **metadata,
    }


def test_search_runs_hybrid_then_reranking_and_keeps_quality_metadata():
    flagged_quality = {
        "status": "flagged",
        "search_warning": "Short chunk retained.",
        "policy_id": "legal-quality",
        "policy_version": "1.0.0",
    }
    retriever = FakeRetriever([
        candidate("c1", 0.2),
        candidate("c2", 0.9, automatic_review={"quality_assessment": flagged_quality}),
    ])
    reranker = FakeReranker()
    service = LegalRetrievalService(
        "/tmp/project", "matter_123", retriever=retriever, reranker=reranker
    )

    result = service.search("payment date", candidate_k=10, top_k=1)

    assert result["workspace_id"] == "matter_123"
    assert result["hybrid_candidate_count"] == 2
    assert result["results"][0]["chunk_id"] == "c2"
    assert result["results"][0]["automatic_review"]["quality_assessment"]["status"] == "flagged"
    assert retriever.calls == [("payment date", 10)]
    assert reranker.calls == [("payment date", 2, 2)]


@pytest.mark.parametrize("query", ["", "   ", None])
def test_search_rejects_empty_query(query):
    service = LegalRetrievalService(
        "/tmp/project", "matter_123",
        retriever=FakeRetriever([]), reranker=FakeReranker()
    )
    with pytest.raises(ValueError, match="question"):
        service.search(query)


@pytest.mark.parametrize(
    "candidate_k,top_k",
    [(0, 1), (5, 0), (4, 5)],
)
def test_search_rejects_invalid_limits(candidate_k, top_k):
    service = LegalRetrievalService(
        "/tmp/project", "matter_123",
        retriever=FakeRetriever([]), reranker=FakeReranker()
    )
    with pytest.raises(ValueError):
        service.search("test", candidate_k=candidate_k, top_k=top_k)


def test_close_releases_both_components_once():
    retriever = FakeRetriever([])
    reranker = FakeReranker()
    service = LegalRetrievalService(
        "/tmp/project", "matter_123", retriever=retriever, reranker=reranker
    )

    service.close()
    service.close()

    assert retriever.closed and reranker.closed
    with pytest.raises(RuntimeError, match="closed"):
        service.search("test")
