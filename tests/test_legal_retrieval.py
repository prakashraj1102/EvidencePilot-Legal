from __future__ import annotations

import pytest

from evidencepilot.legal_retrieval import (
    LegalRetrievalService,
    LegalRetrievalServiceManager,
    _chronology_subqueries,
)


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


class QueryAwareFakeRetriever(FakeRetriever):
    def __init__(self, hybrid_rows, focused_rows):
        super().__init__(hybrid_rows)
        self.focused_rows = focused_rows

    def retrieve(self, query, candidate_k=20):
        self.calls.append((query, candidate_k))
        rows = self.focused_rows.get(query, self.rows)
        return rows[:candidate_k]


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


def test_chronology_search_preserves_top_two_candidates_per_event():
    query = (
        "Put these recorded events in chronological order: "
        "agreement, amendment, final payment, handover, and late-charge waiver."
    )
    subqueries = _chronology_subqueries(query)
    assert len(subqueries) == 5

    hybrid_rows = [
        candidate(f"global-{index}", 100 - index)
        for index in range(20)
    ]
    focused_rows = {}
    expected_reserved = set()

    for index, subquery in enumerate(subqueries):
        first_id = f"event-{index}-first"
        second_id = f"event-{index}-second"
        expected_reserved.update({first_id, second_id})
        focused_rows[subquery] = [
            candidate(first_id, 10 - index),
            candidate(second_id, -10 - index),
            candidate(f"event-{index}-third", -20 - index),
        ]

    retriever = QueryAwareFakeRetriever(hybrid_rows, focused_rows)
    service = LegalRetrievalService(
        "/tmp/project", "matter_123",
        retriever=retriever, reranker=FakeReranker()
    )

    result = service.search(query, candidate_k=20, top_k=5)
    selected_ids = {item["chunk_id"] for item in result["results"]}

    assert expected_reserved.issubset(selected_ids)
    assert len(result["results"]) == 12
    assert len(result["chronology_candidate_groups"]) == 5
    assert set(result["chronology_reserved_chunk_ids"]) == expected_reserved
    assert "evidence preservation" in result["retrieval"]

    service.close()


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



class FakeManagedService:
    def __init__(self, project_root, workspace_id):
        self.workspace_id = workspace_id
        self._closed = False

    def close(self):
        self._closed = True


def make_retrieval_manager(monkeypatch, tmp_path):
    signatures = {}
    created = []

    def fake_signature(project_root, workspace_id):
        return signatures.get(workspace_id, "initial")

    def fake_service(project_root, workspace_id):
        service = FakeManagedService(project_root, workspace_id)
        created.append(service)
        return service

    monkeypatch.setattr(
        "evidencepilot.legal_retrieval.library_index_signature", fake_signature
    )
    monkeypatch.setattr(
        "evidencepilot.legal_retrieval.LegalRetrievalService", fake_service
    )
    return LegalRetrievalServiceManager(tmp_path), signatures, created


def test_manager_reuses_one_service_and_closes_it_when_matter_changes(monkeypatch, tmp_path):
    manager, _, created = make_retrieval_manager(monkeypatch, tmp_path)

    with manager.use("matter_a") as first:
        assert first.workspace_id == "matter_a"
    with manager.use("matter_a") as reused:
        assert reused is first

    with manager.use("matter_b") as second:
        assert second.workspace_id == "matter_b"

    assert first._closed
    assert len(created) == 2
    manager.close()
    assert second._closed


def test_manager_closes_retrieval_before_indexing_and_rebuilds_afterward(monkeypatch, tmp_path):
    manager, _, created = make_retrieval_manager(monkeypatch, tmp_path)

    with manager.use("matter_a") as first:
        pass

    with manager.indexing():
        assert first._closed

    with manager.use("matter_a") as refreshed:
        assert refreshed is not first
    assert len(created) == 2
    manager.close()


def test_manager_invalidates_retrieval_when_index_signature_changes(monkeypatch, tmp_path):
    manager, signatures, created = make_retrieval_manager(monkeypatch, tmp_path)

    with manager.use("matter_a") as first:
        pass

    signatures["matter_a"] = "updated-index-signature"
    with manager.use("matter_a") as refreshed:
        assert refreshed is not first
        assert refreshed.workspace_id == "matter_a"

    assert first._closed
    assert len(created) == 2
    manager.close()


def test_search_reserves_exact_requested_table_field_candidate():
    prose = [
        candidate(f"prose-{index}", 100 - index)
        for index in range(7)
    ]
    seller_table = candidate(
        "seller-table",
        1,
        structure_type="table",
        text=(
            "Section: 1. Parties and Property\n"
            "Field: Seller\n"
            "Value: Ms. Kavya Sharma\n\n"
            "Field: Seller address\n"
            "Value: 12 Lotus Lane\n"
        ),
    )
    retriever = FakeRetriever(prose + [seller_table])
    service = LegalRetrievalService(
        "/tmp/project", "matter_123",
        retriever=retriever, reranker=FakeReranker(),
    )

    result = service.search(
        "Who is identified as the seller in the sale agreement?",
        candidate_k=8,
        top_k=5,
    )

    assert result["results"][0]["chunk_id"] == "seller-table"
    assert len(result["results"]) == 5
    assert result["field_match_label"] == "Seller"
    assert result["field_match_reserved_chunk_ids"] == ["seller-table"]
    assert "exact table-field evidence preservation" in result["retrieval"]

    service.close()


def test_search_prefers_most_specific_requested_table_field():
    seller_table = candidate(
        "seller-table",
        1,
        structure_type="table",
        text=(
            "Field: Seller\n"
            "Value: Ms. Kavya Sharma\n"
            "Field: Seller address\n"
            "Value: 12 Lotus Lane\n"
        ),
    )
    retriever = FakeRetriever([
        candidate("prose", 10),
        seller_table,
    ])
    service = LegalRetrievalService(
        "/tmp/project", "matter_123",
        retriever=retriever, reranker=FakeReranker(),
    )

    result = service.search(
        "What is the seller's address?",
        candidate_k=2,
        top_k=1,
    )

    assert result["results"][0]["chunk_id"] == "seller-table"
    assert result["field_match_label"] == "Seller address"

    service.close()


def test_search_does_not_match_seller_question_to_seller_address_only():
    seller_address_table = candidate(
        "seller-address-table",
        1,
        structure_type="table",
        text=(
            "Field: Seller address\n"
            "Value: 12 Lotus Lane\n"
        ),
    )
    prose = candidate("prose", 10)
    retriever = FakeRetriever([prose, seller_address_table])
    service = LegalRetrievalService(
        "/tmp/project", "matter_123",
        retriever=retriever, reranker=FakeReranker(),
    )

    result = service.search(
        "Who is the seller?",
        candidate_k=2,
        top_k=2,
    )

    assert result["results"][0]["chunk_id"] == "prose"
    assert result["field_match_label"] is None
    assert result["field_match_reserved_chunk_ids"] == []

    service.close()
