from __future__ import annotations

import json

import pytest

from evidencepilot.legal_retrieval import LegalRetrievalService, LegalRetrievalServiceManager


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



def test_retrieval_rejects_and_closes_corpus_from_an_old_quality_policy():
    from evidencepilot.legal_chunk_quality import POLICY_ID, POLICY_VERSION

    stale_retriever = FakeRetriever([])
    stale_retriever.corpus_records = [{
        "document_id": "doc_old",
        "source_filename": "old_policy.pdf",
        "automatic_review": {
            "quality_assessment": {
                "policy_id": POLICY_ID,
                "policy_version": "1.0.0",
            }
        },
    }]
    service = LegalRetrievalService("/tmp/project", "matter_123")
    service.retriever = stale_retriever
    service._owns_retriever = True

    with pytest.raises(RuntimeError, match="older or missing quality-policy"):
        service._validate_quality_policy(stale_retriever)

    assert stale_retriever.closed
    assert service.retriever is None
    service.close()


def test_retrieval_rejects_current_policy_chunk_not_eligible_for_indexing():
    from evidencepilot.legal_chunk_quality import POLICY_ID, POLICY_VERSION

    invalid_retriever = FakeRetriever([])
    invalid_retriever.corpus_records = [{
        "document_id": "doc_invalid",
        "source_filename": "held_chunk.pdf",
        "automatic_review": {
            "quality_assessment": {
                "policy_id": POLICY_ID,
                "policy_version": POLICY_VERSION,
                "human_review_required": True,
                "effective_indexing_eligible": False,
                "human_override": None,
            }
        },
    }]
    service = LegalRetrievalService("/tmp/project", "matter_123")
    service.retriever = invalid_retriever
    service._owns_retriever = True

    with pytest.raises(RuntimeError, match="not eligible under its recorded quality decision"):
        service._validate_quality_policy(invalid_retriever)

    assert invalid_retriever.closed
    assert service.retriever is None
    service.close()


def test_retrieval_accepts_corpus_from_current_quality_policy(tmp_path):
    from evidencepilot.legal_chunk_quality import POLICY_ID, POLICY_VERSION
    from evidencepilot.legal_indexing import LegalDocumentIndexingService

    manifest = {
        "schema_version": "1.1",
        "quality_run_id": "quality_001",
        "workspace_id": "matter_123",
        "document_id": "doc_current",
        "preparation_run_id": "prep_001",
        "source_sha256": "a" * 64,
        "policy_id": POLICY_ID,
        "policy_version": POLICY_VERSION,
        "created_at_utc": "2026-12-23T00:00:00+00:00",
        "status": "completed",
    }
    run_dir = (
        tmp_path / "data" / "workspaces" / "matter_123" / "quality_assessments"
        / "doc_current" / "prep_001" / "quality_001"
    )
    run_dir.mkdir(parents=True)
    (run_dir / "assessment_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (run_dir / "human_overrides.jsonl").write_text("", encoding="utf-8")

    current_retriever = FakeRetriever([])
    current_retriever.corpus_records = [{
        "document_id": "doc_current",
        "source_filename": "current_policy.pdf",
        "source_sha256": "a" * 64,
        "automatic_review": {
            "policy_id": LegalDocumentIndexingService._policy_id(manifest, []),
            "quality_assessment": {
                "quality_run_id": "quality_001",
                "preparation_run_id": "prep_001",
                "policy_id": POLICY_ID,
                "policy_version": POLICY_VERSION,
                "human_review_required": False,
                "effective_indexing_eligible": True,
                "human_override": None,
            }
        },
    }]
    service = LegalRetrievalService(tmp_path, "matter_123")
    service.retriever = current_retriever
    service._owns_retriever = True

    service._validate_quality_policy(current_retriever)

    assert service.retriever is current_retriever
    assert not current_retriever.closed
    service.close()


def test_retrieval_rejects_index_after_a_new_quality_assessment(tmp_path):
    from evidencepilot.legal_chunk_quality import POLICY_ID, POLICY_VERSION
    from evidencepilot.legal_indexing import LegalDocumentIndexingService

    workspace_root = (
        tmp_path / "data" / "workspaces" / "matter_123" / "quality_assessments"
        / "doc_current" / "prep_001"
    )
    manifests = []
    for run_id, created_at in (
        ("quality_001", "2026-12-23T00:00:00+00:00"),
        ("quality_002", "2026-12-23T00:01:00+00:00"),
    ):
        run_dir = workspace_root / run_id
        run_dir.mkdir(parents=True)
        manifest = {
            "schema_version": "1.1",
            "quality_run_id": run_id,
            "workspace_id": "matter_123",
            "document_id": "doc_current",
            "preparation_run_id": "prep_001",
            "source_sha256": "a" * 64,
            "policy_id": POLICY_ID,
            "policy_version": POLICY_VERSION,
            "created_at_utc": created_at,
            "status": "completed",
        }
        (run_dir / "assessment_manifest.json").write_text(
            json.dumps(manifest), encoding="utf-8"
        )
        (run_dir / "human_overrides.jsonl").write_text("", encoding="utf-8")
        manifests.append(manifest)

    old_manifest = manifests[0]
    retriever = FakeRetriever([])
    retriever.corpus_records = [{
        "document_id": "doc_current",
        "source_filename": "current_policy.pdf",
        "source_sha256": "a" * 64,
        "automatic_review": {
            "policy_id": LegalDocumentIndexingService._policy_id(old_manifest, []),
            "quality_assessment": {
                "quality_run_id": "quality_001",
                "preparation_run_id": "prep_001",
                "policy_id": POLICY_ID,
                "policy_version": POLICY_VERSION,
                "human_review_required": False,
                "effective_indexing_eligible": True,
                "human_override": None,
            }
        },
    }]
    service = LegalRetrievalService(tmp_path, "matter_123")
    service.retriever = retriever
    service._owns_retriever = True

    with pytest.raises(RuntimeError, match="a newer quality assessment exists"):
        service._validate_quality_policy(retriever)

    assert retriever.closed
    assert service.retriever is None
    service.close()


def test_retrieval_rejects_chunk_override_that_differs_from_review_history(tmp_path):
    from evidencepilot.legal_chunk_quality import POLICY_ID, POLICY_VERSION
    from evidencepilot.legal_indexing import LegalDocumentIndexingService

    manifest = {
        "schema_version": "1.1",
        "quality_run_id": "quality_001",
        "workspace_id": "matter_123",
        "document_id": "doc_current",
        "preparation_run_id": "prep_001",
        "source_sha256": "a" * 64,
        "policy_id": POLICY_ID,
        "policy_version": POLICY_VERSION,
        "created_at_utc": "2026-12-23T00:00:00+00:00",
        "status": "completed",
    }
    run_dir = (
        tmp_path / "data" / "workspaces" / "matter_123" / "quality_assessments"
        / "doc_current" / "prep_001" / "quality_001"
    )
    run_dir.mkdir(parents=True)
    (run_dir / "assessment_manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    override = {
        "event_id": "override-current",
        "workspace_id": "matter_123",
        "quality_run_id": "quality_001",
        "chunk_id": "chunk-1",
        "decision": "keep_searchable",
        "notes": "Checked against the original PDF page.",
    }
    (run_dir / "human_overrides.jsonl").write_text(
        json.dumps(override) + "\\n", encoding="utf-8"
    )

    retriever = FakeRetriever([])
    retriever.corpus_records = [{
        "chunk_id": "chunk-1",
        "document_id": "doc_current",
        "source_filename": "current_policy.pdf",
        "source_sha256": "a" * 64,
        "automatic_review": {
            "policy_id": LegalDocumentIndexingService._policy_id(manifest, [override]),
            "quality_assessment": {
                "quality_run_id": "quality_001",
                "preparation_run_id": "prep_001",
                "policy_id": POLICY_ID,
                "policy_version": POLICY_VERSION,
                "human_review_required": True,
                "effective_indexing_eligible": True,
                "human_override": {
                    "event_id": "override-stale",
                    "decision": "keep_searchable",
                },
            },
        },
    }]
    service = LegalRetrievalService(tmp_path, "matter_123")
    service.retriever = retriever
    service._owns_retriever = True

    with pytest.raises(RuntimeError, match="reviewer decision differs from the latest review event"):
        service._validate_quality_policy(retriever)

    assert retriever.closed
    assert service.retriever is None
    service.close()


def test_retrieval_rejects_index_when_reviewer_decision_changes(tmp_path):
    from evidencepilot.legal_chunk_quality import POLICY_ID, POLICY_VERSION
    from evidencepilot.legal_indexing import LegalDocumentIndexingService

    manifest = {
        "schema_version": "1.1",
        "quality_run_id": "quality_001",
        "workspace_id": "matter_123",
        "document_id": "doc_current",
        "preparation_run_id": "prep_001",
        "source_sha256": "a" * 64,
        "policy_id": POLICY_ID,
        "policy_version": POLICY_VERSION,
        "created_at_utc": "2026-12-23T00:00:00+00:00",
        "status": "completed",
    }
    run_dir = (
        tmp_path / "data" / "workspaces" / "matter_123" / "quality_assessments"
        / "doc_current" / "prep_001" / "quality_001"
    )
    run_dir.mkdir(parents=True)
    (run_dir / "assessment_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    overrides_path = run_dir / "human_overrides.jsonl"
    overrides_path.write_text("", encoding="utf-8")

    retriever = FakeRetriever([])
    retriever.corpus_records = [{
        "document_id": "doc_current",
        "source_filename": "current_policy.pdf",
        "source_sha256": "a" * 64,
        "automatic_review": {
            "policy_id": LegalDocumentIndexingService._policy_id(manifest, []),
            "quality_assessment": {
                "quality_run_id": "quality_001",
                "preparation_run_id": "prep_001",
                "policy_id": POLICY_ID,
                "policy_version": POLICY_VERSION,
                "human_review_required": False,
                "effective_indexing_eligible": True,
                "human_override": None,
            }
        },
    }]
    overrides_path.write_text(
        json.dumps({
            "event_id": "override-1",
            "workspace_id": "matter_123",
            "quality_run_id": "quality_001",
            "chunk_id": "chunk-1",
            "decision": "quarantine",
            "notes": "Reviewer rejected the extracted text.",
        }) + "\n",
        encoding="utf-8",
    )

    service = LegalRetrievalService(tmp_path, "matter_123")
    service.retriever = retriever
    service._owns_retriever = True

    with pytest.raises(RuntimeError, match="reviewer decisions changed since indexing"):
        service._validate_quality_policy(retriever)

    assert retriever.closed
    assert service.retriever is None
    service.close()
