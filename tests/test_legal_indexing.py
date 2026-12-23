from __future__ import annotations

from contextlib import closing

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from evidencepilot.legal_indexing import LegalDocumentIndexingService, LegalIndexingError


class FakeQualityService:
    def __init__(self, root: Path, workspace_id: str = "matter_1"):
        self.workspace_id = workspace_id
        self.review_service = FakeReviewService(root, workspace_id)
        self.overrides = [
            {
                "event_id": "override-3", "chunk_id": "flagged_searchable",
                "decision": "keep_searchable", "notes": "Source page inspected.",
                "reviewer": "reviewer_1", "decided_at_utc": "2026-12-17T00:00:00Z",
            },
            {
                "event_id": "override-4", "chunk_id": "flagged_quarantine",
                "decision": "quarantine", "notes": "This fragment is not useful.",
                "reviewer": "reviewer_1", "decided_at_utc": "2026-12-17T00:01:00Z",
            },
        ]
        self.items = [
            make_item("clean", "auto_cleared", True),
            make_item("flagged_searchable", "flagged", True, self.overrides[0]),
            make_item("flagged_pending", "flagged", False),
            make_item("policy_quarantine", "quarantined", False),
            make_item("flagged_quarantine", "flagged", False, self.overrides[1]),
        ]
        pending = self.items[2]["assessment"]
        pending["extraction_verification"] = {
            "backend": "PyMuPDF",
            "severity": "blocking_review",
            "flags": ["docling_text_missing_vs_native_pdf_text"],
        }
        self.manifest = {
            "quality_run_id": "quality_001", "workspace_id": workspace_id,
            "document_id": "doc_001", "source_sha256": "a" * 64,
            "preparation_run_id": "prep_001", "policy_id": "evidencepilot_legal_chunk_quality",
            "policy_version": "1.2.0", "status": "completed",
            "chunk_count": len(self.items),
        }

    def get_assessment_bundle(self, quality_run_id: str):
        if quality_run_id != self.manifest["quality_run_id"]:
            raise KeyError(quality_run_id)
        return {
            "manifest": self.manifest,
            "items": self.items,
            "overrides": list(self.overrides),
            "counts": {"auto_cleared": 1, "flagged": 3, "quarantined": 1},
        }


def make_item(chunk_id: str, status: str, eligible: bool, override=None):
    reasons = ([{"code": "no_readable_content", "message": "No readable content."}]
               if status == "quarantined" else [])
    flags = ([{"code": "short_chunk", "message": "Short chunk."}]
             if status == "flagged" else [])
    return {
        "chunk": {
            "chunk_id": chunk_id, "text": f"Content for {chunk_id}",
            "document_id": "doc_001", "source_sha256": "a" * 64,
        },
        "assessment": {
            "chunk_id": chunk_id, "quality_run_id": "quality_001",
            "status": status, "flags": flags, "quarantine_reasons": reasons,
            "search_warning": "Quality warning: short chunk." if flags else None,
            "indexing_eligible_by_default": status == "auto_cleared",
        },
        "human_override": override,
        "effective_indexing_eligible": eligible,
        "source_page_excerpt": f"Original source excerpt for {chunk_id}",
    }


class FakeReviewService:
    def __init__(self, root: Path, workspace_id: str):
        self.workspace_id = workspace_id
        self.root = root
        self.workspace_root = root / "data" / "workspaces" / workspace_id
        self.reviews_root = self.workspace_root / "reviews"
        self.reviews_root.mkdir(parents=True, exist_ok=True)
        self.items = [
            {"chunk": {"chunk_id": chunk_id}, "current_decision": "pending", "current_review": None}
            for chunk_id in ("clean", "flagged_searchable", "flagged_pending", "policy_quarantine", "flagged_quarantine")
        ]
        self.events = []
        self.snapshots = []
        self.finalize_calls = []

    def get_review_bundle(self, preparation_run_id: str):
        return {
            "preparation": {"preparation_run_id": preparation_run_id,
                            "document_id": "doc_001", "source_sha256": "a" * 64},
            "document": {"document_id": "doc_001", "source_sha256": "a" * 64},
            "items": self.items,
            "preparation_quarantined": [],
        }

    def list_snapshots(self, preparation_run_id: str):
        return list(self.snapshots)

    def record_decision(self, preparation_run_id, chunk_id, decision, *, reason_code=None,
                        notes="", reviewer="local_user"):
        item = next(row for row in self.items if row["chunk"]["chunk_id"] == chunk_id)
        event = {
            "chunk_id": chunk_id, "decision": decision, "reason_code": reason_code,
            "notes": notes, "reviewer": reviewer, "decision_id": f"decision-{len(self.events)+1}",
            "decided_at_utc": "2026-12-17T00:00:01Z",
        }
        item["current_decision"] = decision
        item["current_review"] = event
        self.events.append(event)
        return self.get_review_bundle(preparation_run_id)

    def record_decisions_bulk(self, preparation_run_id, decisions, *, reviewer="local_user"):
        for row in decisions:
            self.record_decision(
                preparation_run_id, row["chunk_id"], row["decision"],
                reason_code=row.get("reason_code"), notes=row.get("notes", ""),
                reviewer=reviewer,
            )
        return self.get_review_bundle(preparation_run_id)

    def finalize_review(self, preparation_run_id, *, review_mode, policy_id,
                        decision_metadata_by_chunk_id):
        self.finalize_calls.append({
            "review_mode": review_mode, "policy_id": policy_id,
            "metadata": decision_metadata_by_chunk_id,
        })
        review_id = f"review_{len(self.finalize_calls)}"
        output = self.reviews_root / "doc_001" / review_id
        output.mkdir(parents=True)
        (output / "review_manifest.json").write_text(json.dumps({
            "workspace_id": self.workspace_id,
            "automatic_review_policy_id": policy_id,
        }), encoding="utf-8")
        self.snapshots.insert(0, {
            "review_run_id": review_id, "status": "completed",
            "output_relpath": output.relative_to(self.root).as_posix(),
        })
        return {"review_run_id": review_id, "output_relpath": str(output)}


class FakeIndexer:
    class Registry:
        def _get_document(self, document_id):
            return {"document_id": document_id, "status": "validated"}

        def update_status(self, document_id, status, *, details=None):
            return {"document_id": document_id, "status": status, "details": details}

    def __init__(self, root: Path):
        self.calls = []
        self.index_runs = []
        self.indexes_root = root / "data" / "workspaces" / "matter_1" / "indexes"
        self.registry = self.Registry()

    def index_document(self, document_id, *, review_run_id, apply, batch_size):
        self.calls.append((document_id, review_run_id, apply, batch_size))
        return {"status": "dry_run" if not apply else "indexed", "approved_chunk_count": 2}

    def list_index_runs(self, document_id=None):
        return list(self.index_runs)


class FakeExclusionQdrant:
    def __init__(self, points):
        self.points = list(points)
        self.closed = False

    def collection_exists(self, collection_name):
        return True

    def delete(self, collection_name, points_selector, wait=True):
        remove_ids = set(points_selector.points)
        self.points = [point for point in self.points if point.id not in remove_ids]

    def close(self):
        self.closed = True


class FakeExclusionIndexer(FakeIndexer):
    def __init__(self, root: Path, points):
        super().__init__(root)
        self.qdrant_path = root / "data" / "qdrant_test"
        self.qdrant_path.mkdir(parents=True, exist_ok=True)
        self.client = FakeExclusionQdrant(points)

    def _load_qdrant(self):
        models = SimpleNamespace(
            PointIdsList=lambda points: SimpleNamespace(points=points)
        )
        return self.client, models

    def _scroll_document_points(self, client):
        return list(client.points)


class LegalIndexingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.quality = FakeQualityService(self.root)
        self.indexer = FakeIndexer(self.root)
        self.service = LegalDocumentIndexingService(
            self.root, "matter_1", quality_service=self.quality,
            review_service=self.quality.review_service, indexer=self.indexer,
        )

    def tearDown(self):
        self.temp.cleanup()

    def test_bridge_approves_clean_and_explicitly_kept_flagged_chunks(self):
        result = self.service.prepare_review_snapshot("doc_001", "quality_001")
        decisions = {event["chunk_id"]: event for event in self.quality.review_service.events}
        self.assertEqual(result["eligible_chunk_count"], 2)
        self.assertEqual(result["quarantined_chunk_count"], 3)
        self.assertEqual(decisions["clean"]["decision"], "approved")
        self.assertEqual(decisions["flagged_searchable"]["decision"], "approved")
        self.assertEqual(decisions["flagged_pending"]["decision"], "quarantined")
        self.assertEqual(decisions["flagged_pending"]["reason_code"], "other")
        self.assertIn("pending explicit human review", decisions["flagged_pending"]["notes"])
        self.assertEqual(decisions["policy_quarantine"]["decision"], "quarantined")
        self.assertEqual(decisions["flagged_quarantine"]["decision"], "quarantined")
        self.assertEqual(decisions["flagged_quarantine"]["reason_code"], "other")
        self.assertEqual(self.quality.review_service.finalize_calls[0]["review_mode"], "automatic")
        metadata = self.quality.review_service.finalize_calls[0]["metadata"]
        self.assertEqual(metadata["flagged_searchable"]["quality_assessment"]["status"], "flagged")
        self.assertFalse(metadata["flagged_pending"]["quality_assessment"]["effective_indexing_eligible"])
        self.assertEqual(
            metadata["flagged_pending"]["quality_assessment"]["extraction_verification"]["severity"],
            "blocking_review",
        )

    def test_same_quality_state_reuses_automatic_review_snapshot(self):
        first = self.service.prepare_review_snapshot("doc_001", "quality_001")
        second = self.service.prepare_review_snapshot("doc_001", "quality_001")
        self.assertEqual(first["review_run_id"], second["review_run_id"])
        self.assertFalse(first["reused"])
        self.assertTrue(second["reused"])
        self.assertEqual(len(self.quality.review_service.finalize_calls), 1)

    def test_new_human_override_state_creates_new_snapshot(self):
        first = self.service.prepare_review_snapshot("doc_001", "quality_001")
        self.quality.overrides.append({
            "event_id": "override-5", "chunk_id": "flagged_quarantine",
            "decision": "keep_searchable", "notes": "Keep after inspection.",
            "reviewer": "reviewer_1", "decided_at_utc": "2026-12-17T00:01:00Z",
        })
        target = next(item for item in self.quality.items if item["chunk"]["chunk_id"] == "flagged_quarantine")
        target["human_override"] = self.quality.overrides[-1]
        target["effective_indexing_eligible"] = True
        second = self.service.prepare_review_snapshot("doc_001", "quality_001")
        self.assertNotEqual(first["review_run_id"], second["review_run_id"])
        self.assertEqual(second["eligible_chunk_count"], 3)

    def test_index_document_delegates_to_existing_indexer(self):
        result = self.service.index_document("doc_001", "quality_001", apply=False, batch_size=8)
        self.assertEqual(result["status"], "dry_run")
        self.assertEqual(self.indexer.calls[0][0], "doc_001")
        self.assertEqual(self.indexer.calls[0][2:], (False, 8))

    def test_failed_newer_attempt_requires_recovery_instead_of_reporting_old_index_current(self):
        self.indexer.index_runs = [
            {
                "index_run_id": "index_failed",
                "document_id": "doc_001",
                "qdrant_collection": self.service.collection_name,
                "status": "failed",
                "started_at_utc": "2026-12-23T10:02:00+00:00",
                "error_type": "RuntimeError",
                "error_message": "Injected partial upsert failure.",
            },
            {
                "index_run_id": "index_completed",
                "document_id": "doc_001",
                "qdrant_collection": self.service.collection_name,
                "status": "completed",
                "started_at_utc": "2026-12-23T10:00:00+00:00",
            },
        ]

        status = self.service.get_indexing_status("doc_001", "quality_001")

        self.assertEqual(status["state"], "recovery_required")
        self.assertEqual(status["latest_attempt"]["status"], "failed")
        self.assertEqual(status["latest_run"]["index_run_id"], "index_completed")

    def test_interrupted_running_attempt_without_completed_index_requires_recovery(self):
        self.indexer.index_runs = [{
            "index_run_id": "index_interrupted",
            "document_id": "doc_001",
            "qdrant_collection": self.service.collection_name,
            "status": "running",
            "started_at_utc": "2026-12-23T10:02:00+00:00",
        }]

        status = self.service.get_indexing_status("doc_001", "quality_001")

        self.assertEqual(status["state"], "recovery_required")
        self.assertEqual(status["latest_attempt"]["status"], "running")
        self.assertIsNone(status["latest_run"])

    def test_newer_successful_exclusion_marker_resolves_an_older_failed_attempt(self):
        self.indexer.index_runs = [
            {
                "index_run_id": "index_failed",
                "document_id": "doc_001",
                "qdrant_collection": self.service.collection_name,
                "status": "failed",
                "started_at_utc": "2026-12-23T10:02:00+00:00",
                "error_type": "RuntimeError",
                "error_message": "Injected partial upsert failure.",
            },
            {
                "index_run_id": "index_completed",
                "document_id": "doc_001",
                "qdrant_collection": self.service.collection_name,
                "status": "completed",
                "started_at_utc": "2026-12-23T10:00:00+00:00",
            },
        ]
        marker_dir = self.indexer.indexes_root / "doc_001"
        marker_dir.mkdir(parents=True, exist_ok=True)
        policy_id = self.service._policy_id(self.quality.manifest, self.quality.overrides)
        (marker_dir / "index_exclusion.json").write_text(json.dumps({
            "workspace_id": "matter_1",
            "document_id": "doc_001",
            "source_sha256": "a" * 64,
            "automatic_review_policy_id": policy_id,
            "created_at_utc": "2026-12-23T10:03:00+00:00",
        }), encoding="utf-8")

        status = self.service.get_indexing_status("doc_001", "quality_001")

        self.assertEqual(status["state"], "excluded")
        self.assertEqual(status["exclusion"]["created_at_utc"], "2026-12-23T10:03:00+00:00")

    def test_unindexed_document_reports_not_indexed(self):
        status = self.service.get_indexing_status("doc_001", "quality_001")
        self.assertEqual(status["state"], "not_indexed")

    def test_zero_eligible_chunks_create_auditable_exclusion_marker(self):
        for item in self.quality.items:
            item["effective_indexing_eligible"] = False
        result = self.service.index_document("doc_001", "quality_001", apply=True)
        self.assertEqual(result["status"], "PASS_EXCLUDED_ZERO_ELIGIBLE_CHUNKS")
        marker = self.indexer.indexes_root / "doc_001" / "index_exclusion.json"
        self.assertTrue(marker.is_file())
        stored = json.loads(marker.read_text(encoding="utf-8"))
        self.assertEqual(stored["workspace_id"], "matter_1")
        self.assertEqual(stored["quality_run_id"], "quality_001")
        self.assertEqual(result["stale_points_removed"], 0)

    def test_zero_eligible_exclusion_cleans_partial_points_after_failed_first_index(self):
        partial = SimpleNamespace(
            id="partial-point",
            payload={
                "workspace_id": "matter_1",
                "document_id": "doc_001",
                "chunk_id": "chunk_clean",
            },
        )
        self.indexer = FakeExclusionIndexer(self.root, [partial])
        self.service.indexer = self.indexer
        self.indexer.index_runs = [{
            "index_run_id": "index_failed_first_attempt",
            "document_id": "doc_001",
            "qdrant_collection": self.service.collection_name,
            "status": "failed",
            "started_at_utc": "2026-12-23T10:02:00+00:00",
            "error_type": "RuntimeError",
            "error_message": "Injected partial upsert failure before any run completed.",
        }]
        for item in self.quality.items:
            item["effective_indexing_eligible"] = False

        result = self.service.index_document("doc_001", "quality_001", apply=True)

        self.assertEqual(result["status"], "PASS_EXCLUDED_ZERO_ELIGIBLE_CHUNKS")
        self.assertEqual(result["stale_points_removed"], 1)
        self.assertEqual(self.indexer.client.points, [])
        self.assertTrue(self.indexer.client.closed)
        marker = self.indexer.indexes_root / "doc_001" / "index_exclusion.json"
        self.assertTrue(marker.is_file())
        self.assertEqual(
            self.service.get_indexing_status("doc_001", "quality_001")["state"],
            "excluded",
        )


    def test_zero_eligible_exclusion_cleans_partial_points_with_real_local_qdrant(self):
        from qdrant_client import QdrantClient, models

        class RealQdrantExclusionIndexer(FakeIndexer):
            def __init__(self, root):
                super().__init__(root)
                self.qdrant_path = root / "data" / "qdrant_real_exclusion"
                self.qdrant_path.mkdir(parents=True, exist_ok=True)

            def _load_qdrant(self):
                return QdrantClient(path=str(self.qdrant_path)), models

            def _scroll_document_points(self, client):
                points = []
                offset = None
                while True:
                    batch, offset = client.scroll(
                        collection_name=self.collection_name,
                        limit=256,
                        offset=offset,
                        with_payload=True,
                        with_vectors=False,
                    )
                    points.extend(batch)
                    if offset is None:
                        return points

        indexer = RealQdrantExclusionIndexer(self.root)
        collection = self.service.collection_name
        indexer.collection_name = collection
        self.indexer = indexer
        self.service.indexer = indexer

        partial_id = "11111111-1111-4111-8111-111111111111"

        # Seed a real partial point from a failed first indexing attempt.
        with closing(QdrantClient(path=str(indexer.qdrant_path))) as client:
            client.create_collection(
                collection_name=collection,
                vectors_config=models.VectorParams(
                    size=4,
                    distance=models.Distance.COSINE,
                ),
            )
            client.upsert(
                collection_name=collection,
                points=[
                    models.PointStruct(
                        id=partial_id,
                        vector=[1.0, 0.0, 0.0, 0.0],
                        payload={
                            "workspace_id": "matter_1",
                            "document_id": "doc_001",
                            "chunk_id": "partial_chunk",
                        },
                    ),
                    models.PointStruct(
                        id="22222222-2222-4222-8222-222222222222",
                        vector=[0.0, 1.0, 0.0, 0.0],
                        payload={
                            "workspace_id": "matter_1",
                            "document_id": "another_document",
                            "chunk_id": "preserve_other_document",
                        },
                    ),
                    models.PointStruct(
                        id="33333333-3333-4333-8333-333333333333",
                        vector=[0.0, 0.0, 1.0, 0.0],
                        payload={
                            "workspace_id": "another_matter",
                            "document_id": "doc_001",
                            "chunk_id": "preserve_other_matter",
                        },
                    ),
                ],
                wait=True,
            )

        indexer.index_runs = [{
            "index_run_id": "failed_first_attempt",
            "document_id": "doc_001",
            "qdrant_collection": collection,
            "status": "failed",
            "started_at_utc": "2026-12-23T10:02:00+00:00",
            "error_type": "RuntimeError",
            "error_message": "Partial Qdrant write before first completion.",
        }]

        # The current assessment makes every chunk ineligible.
        for item in self.quality.items:
            item["effective_indexing_eligible"] = False

        result = self.service.index_document(
            "doc_001", "quality_001", apply=True
        )

        self.assertEqual(
            result["status"], "PASS_EXCLUDED_ZERO_ELIGIBLE_CHUNKS"
        )
        self.assertEqual(result["stale_points_removed"], 1)

        # Reopen the actual database and verify that no document points remain.
        with closing(QdrantClient(path=str(indexer.qdrant_path))) as observer:
            remaining, _ = observer.scroll(
                collection_name=collection,
                limit=10,
                with_payload=True,
                with_vectors=False,
            )
            remaining_payloads = {
                (
                    point.payload["workspace_id"],
                    point.payload["document_id"],
                    point.payload["chunk_id"],
                )
                for point in remaining
            }
            self.assertEqual(remaining_payloads, {
                ("matter_1", "another_document", "preserve_other_document"),
                ("another_matter", "doc_001", "preserve_other_matter"),
            })
            self.assertEqual(observer.count(collection, exact=True).count, 2)

        marker = indexer.indexes_root / "doc_001" / "index_exclusion.json"
        self.assertTrue(marker.is_file())

        status = self.service.get_indexing_status("doc_001", "quality_001")
        self.assertEqual(status["state"], "excluded")

    def test_new_human_override_invalidates_zero_eligible_exclusion_state(self):
        for item in self.quality.items:
            item["effective_indexing_eligible"] = False
        self.service.index_document("doc_001", "quality_001", apply=True)
        marker = self.indexer.indexes_root / "doc_001" / "index_exclusion.json"
        stored = json.loads(marker.read_text(encoding="utf-8"))

        self.quality.overrides.append({
            "event_id": "override-6", "chunk_id": "flagged_quarantine",
            "decision": "keep_searchable", "notes": "Retain after checking source context.",
            "reviewer": "reviewer_1", "decided_at_utc": "2026-12-17T00:02:00Z",
        })
        target = next(item for item in self.quality.items if item["chunk"]["chunk_id"] == "flagged_quarantine")
        target["human_override"] = self.quality.overrides[-1]
        target["effective_indexing_eligible"] = True
        status = self.service.get_indexing_status("doc_001", "quality_001")
        self.assertNotEqual(stored["automatic_review_policy_id"], self.service._policy_id(
            self.quality.manifest, self.quality.overrides
        ))
        self.assertEqual(status["state"], "not_indexed")

    def test_rejects_quality_assessment_from_another_workspace(self):
        self.quality.manifest["workspace_id"] = "another_matter"
        with self.assertRaises(LegalIndexingError):
            self.service.prepare_review_snapshot("doc_001", "quality_001")


if __name__ == "__main__":
    unittest.main()
