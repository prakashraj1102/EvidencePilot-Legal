from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from evidencepilot.legal_chunk_quality import LegalChunkQualityService, QualityAssessmentError


class FakeReviewService:
    def __init__(self, root: Path, workspace_id: str, items: list[dict]):
        self.workspace_root = root / "data" / "workspaces" / workspace_id
        self.workspace_root.mkdir(parents=True, exist_ok=True)
        self.items = items

    def get_review_bundle(self, preparation_run_id: str) -> dict:
        return {
            "preparation": {
                "preparation_run_id": preparation_run_id,
                "document_id": "doc_001",
                "source_sha256": "a" * 64,
            },
            "document": {
                "document_id": "doc_001",
                "source_sha256": "a" * 64,
                "original_filename": "sample.pdf",
            },
            "items": self.items,
            "preparation_quarantined": [],
        }


def item(chunk_id: str, text: str, tokens: int, **extra) -> dict:
    chunk = {
        "chunk_id": chunk_id,
        "document_id": "doc_001",
        "source_sha256": "a" * 64,
        "text": text,
        "token_count_exact": tokens,
        "page_start": 1,
        "page_end": 1,
        **extra,
    }
    return {"chunk": chunk, "source_page_excerpt": f"Source context for {chunk_id}"}


class LegalChunkQualityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.items = [
            item("chunk_ok", "The agreement was signed by both parties on 12 January 2026.", 24),
            item("chunk_short", "Sale amount: INR 48,50,000", 8, short_chunk_warning=True),
            item("chunk_corrupt", "The agreed amount is INR 50,000 � pending.", 24),
            item("chunk_ocr", "The tenant shall pay monthly rent of INR 18,000.", 22, ocr_used=True, ocr_confidence=0.62),
            item("chunk_bad", " | --- || _____ ", 3),
        ]
        fake_review = FakeReviewService(self.root, "matter_test", self.items)
        self.service = LegalChunkQualityService(
            self.root, "matter_test", review_service=fake_review
        )

    def tearDown(self):
        self.temp.cleanup()

    def test_classifies_auto_cleared_flagged_and_quarantined(self):
        manifest = self.service.assess_preparation("prep_001")
        self.assertEqual(manifest["counts"], {
            "auto_cleared": 1, "flagged": 3, "quarantined": 1
        })
        self.assertEqual(manifest["policy_version"], "1.2.0")

    def test_flagged_chunks_are_held_out_by_default_with_warning(self):
        manifest = self.service.assess_preparation("prep_001")
        bundle = self.service.get_assessment_bundle(manifest["quality_run_id"])
        indexable = self.service.get_indexable_chunks(manifest["quality_run_id"])
        self.assertEqual(len(indexable), 1)
        self.assertEqual({row["chunk_id"] for row in indexable}, {"chunk_ok"})
        flagged = next(row for row in bundle["items"] if row["chunk"]["chunk_id"] == "chunk_short")
        self.assertEqual(flagged["assessment"]["status"], "flagged")
        self.assertFalse(flagged["effective_indexing_eligible"])
        self.assertIn("Quality warning:", flagged["assessment"]["search_warning"])
        self.assertFalse(bundle["manifest"]["flagged_chunks_searchable_by_default"])
        self.assertEqual(bundle["manifest"]["human_review_scope"], "flagged_chunks_only")
        run_dir, _ = self.service._run(manifest["quality_run_id"])
        review_required = (run_dir / manifest["outputs"]["review_required"]).read_text(encoding="utf-8")
        quarantined = (run_dir / manifest["outputs"]["quarantined"]).read_text(encoding="utf-8")
        self.assertIn('"chunk_id": "chunk_short"', review_required)
        self.assertNotIn('"chunk_id": "chunk_short"', quarantined)
        self.assertIn('"chunk_id": "chunk_bad"', quarantined)

    def test_reads_legacy_quality_snapshot_and_creates_new_policy_run(self):
        old_manifest = self.service.assess_preparation("prep_001")
        run_dir, stored_manifest = self.service._run(old_manifest["quality_run_id"])
        outputs = stored_manifest["outputs"]

        def read_jsonl(name):
            return [
                json.loads(line)
                for line in (run_dir / name).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]

        assessments = read_jsonl(outputs["assessments"])
        indexable = read_jsonl(outputs["indexable"])
        review_required = read_jsonl(outputs["review_required"])
        flagged_ids = {
            row["chunk_id"] for row in assessments if row["status"] == "flagged"
        }
        for row in assessments:
            if row["chunk_id"] in flagged_ids:
                row["indexing_eligible_by_default"] = True
        for row in review_required:
            row["quality_assessment"]["indexing_eligible_by_default"] = True
        indexable.extend(review_required)

        def write_jsonl(name, rows):
            (run_dir / name).write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                encoding="utf-8",
            )

        write_jsonl(outputs["assessments"], assessments)
        write_jsonl(outputs["indexable"], indexable)
        (run_dir / outputs["review_required"]).unlink()
        stored_manifest["policy_version"] = "1.0.0"
        stored_manifest["flagged_chunks_searchable_by_default"] = True
        stored_manifest["outputs"].pop("review_required")
        (run_dir / "assessment_manifest.json").write_text(
            json.dumps(stored_manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        legacy_bundle = self.service.get_assessment_bundle(old_manifest["quality_run_id"])
        self.assertTrue(all(
            row["effective_indexing_eligible"]
            for row in legacy_bundle["items"]
            if row["assessment"]["status"] == "flagged"
        ))

        current_manifest = self.service.assess_preparation("prep_001")
        self.assertNotEqual(current_manifest["quality_run_id"], old_manifest["quality_run_id"])
        self.assertEqual(current_manifest["policy_version"], "1.2.0")
        self.assertEqual(current_manifest["previous_quality_run_id"], old_manifest["quality_run_id"])
        current_bundle = self.service.get_assessment_bundle(current_manifest["quality_run_id"])
        self.assertTrue(all(
            not row["effective_indexing_eligible"]
            for row in current_bundle["items"]
            if row["assessment"]["status"] == "flagged"
        ))

    def test_blocking_page_verification_requires_human_review(self):
        self.items[0]["extraction_verification"] = {
            "backend": "PyMuPDF",
            "severity": "blocking_review",
            "flags": ["docling_text_missing_vs_native_pdf_text"],
        }
        manifest = self.service.assess_preparation("prep_001")
        bundle = self.service.get_assessment_bundle(manifest["quality_run_id"])
        chunk = next(row for row in bundle["items"] if row["chunk"]["chunk_id"] == "chunk_ok")

        self.assertEqual(chunk["assessment"]["status"], "flagged")
        self.assertFalse(chunk["effective_indexing_eligible"])
        self.assertIn(
            "extraction_blocking_review",
            {row["code"] for row in chunk["assessment"]["flags"]},
        )
        self.assertEqual(
            chunk["assessment"]["extraction_verification"]["severity"],
            "blocking_review",
        )

    def test_reviewer_can_keep_blocked_extraction_chunk_searchable_with_warning(self):
        self.items[0]["extraction_verification"] = {
            "backend": "PyMuPDF",
            "severity": "blocking_review",
            "flags": ["layout_element_page_provenance_mismatch"],
        }
        manifest = self.service.assess_preparation("prep_001")
        run_id = manifest["quality_run_id"]
        self.service.record_human_decision(run_id, "chunk_ok", "keep_searchable")

        bundle = self.service.get_assessment_bundle(run_id)
        chunk = next(row for row in bundle["items"] if row["chunk"]["chunk_id"] == "chunk_ok")
        self.assertEqual(chunk["assessment"]["status"], "flagged")
        self.assertTrue(chunk["effective_indexing_eligible"])
        self.assertIn("blocking issue on this page", chunk["assessment"]["search_warning"])
        self.assertIn(
            "chunk_ok",
            {row["chunk_id"] for row in self.service.get_indexable_chunks(run_id)},
        )

    def test_visual_review_page_adds_warning_without_blocking_clean_chunk(self):
        self.items[0]["extraction_verification"] = {
            "backend": "PyMuPDF",
            "severity": "visual_review",
            "flags": ["low_docling_token_recall"],
        }
        manifest = self.service.assess_preparation("prep_001")
        bundle = self.service.get_assessment_bundle(manifest["quality_run_id"])
        chunk = next(row for row in bundle["items"] if row["chunk"]["chunk_id"] == "chunk_ok")

        self.assertEqual(chunk["assessment"]["status"], "auto_cleared")
        self.assertTrue(chunk["effective_indexing_eligible"])
        self.assertTrue(chunk["assessment"]["extraction_warnings"])
        self.assertIn("visual inspection", chunk["assessment"]["search_warning"])

    def test_no_threshold_alert_does_not_add_a_warning_or_block(self):
        self.items[0]["extraction_verification"] = {
            "backend": "PyMuPDF",
            "severity": "no_threshold_alert",
            "flags": [],
        }
        manifest = self.service.assess_preparation("prep_001")
        bundle = self.service.get_assessment_bundle(manifest["quality_run_id"])
        chunk = next(row for row in bundle["items"] if row["chunk"]["chunk_id"] == "chunk_ok")

        self.assertEqual(chunk["assessment"]["status"], "auto_cleared")
        self.assertTrue(chunk["effective_indexing_eligible"])
        self.assertIsNone(chunk["assessment"]["search_warning"])

    def test_unknown_page_verification_severity_requires_human_review(self):
        self.items[0]["extraction_verification"] = {
            "backend": "PyMuPDF",
            "severity": "unexpected_value",
            "flags": [],
        }
        manifest = self.service.assess_preparation("prep_001")
        bundle = self.service.get_assessment_bundle(manifest["quality_run_id"])
        chunk = next(row for row in bundle["items"] if row["chunk"]["chunk_id"] == "chunk_ok")

        self.assertEqual(chunk["assessment"]["status"], "flagged")
        self.assertFalse(chunk["effective_indexing_eligible"])
        self.assertIn(
            "extraction_verification_unknown",
            {row["code"] for row in chunk["assessment"]["flags"]},
        )

    def test_quarantined_chunks_are_excluded(self):
        manifest = self.service.assess_preparation("prep_001")
        indexable = self.service.get_indexable_chunks(manifest["quality_run_id"])
        self.assertNotIn("chunk_bad", {row["chunk_id"] for row in indexable})

    def test_human_quarantine_is_append_only_and_removes_flagged_chunk_from_indexable(self):
        manifest = self.service.assess_preparation("prep_001")
        run_id = manifest["quality_run_id"]
        self.service.record_human_decision(run_id, "chunk_short", "quarantine", notes="Inspect source page.")
        self.service.record_human_decision(run_id, "chunk_short", "keep_searchable", notes="Second review.")
        bundle = self.service.get_assessment_bundle(run_id)
        decision = [row for row in bundle["overrides"] if row["chunk_id"] == "chunk_short"][-1]
        self.assertEqual(len(bundle["overrides"]), 2)
        self.assertEqual(decision["decision"], "keep_searchable")
        self.assertIn("chunk_short", {row["chunk_id"] for row in self.service.get_indexable_chunks(run_id)})

    def test_human_quarantine_excludes_flagged_chunk(self):
        manifest = self.service.assess_preparation("prep_001")
        run_id = manifest["quality_run_id"]
        self.service.record_human_decision(run_id, "chunk_short", "quarantine")
        self.assertNotIn(
            "chunk_short",
            {row["chunk_id"] for row in self.service.get_indexable_chunks(run_id)},
        )

    def test_human_review_is_limited_to_flagged_chunks(self):
        manifest = self.service.assess_preparation("prep_001")
        with self.assertRaises(ValueError):
            self.service.record_human_decision(manifest["quality_run_id"], "chunk_ok", "quarantine")
        with self.assertRaises(ValueError):
            self.service.record_human_decision(manifest["quality_run_id"], "chunk_bad", "keep_searchable")

    def test_assessment_is_idempotent_for_same_policy(self):
        first = self.service.assess_preparation("prep_001")
        second = self.service.assess_preparation("prep_001")
        self.assertEqual(first["quality_run_id"], second["quality_run_id"])

    def test_reevaluation_creates_a_new_immutable_snapshot(self):
        first = self.service.assess_preparation("prep_001")
        second = self.service.assess_preparation("prep_001", reevaluate=True)
        self.assertNotEqual(first["quality_run_id"], second["quality_run_id"])
        runs = self.service.list_assessments("doc_001", "prep_001")
        self.assertEqual(len(runs), 2)
        old = self.service.get_assessment_bundle(first["quality_run_id"])
        self.assertEqual(len(old["assessments"]), 5)
        self.assertEqual(second["previous_quality_run_id"], first["quality_run_id"])

    def test_manifest_workspace_mismatch_is_rejected(self):
        manifest = self.service.assess_preparation("prep_001")
        run_dir, _ = self.service._run(manifest["quality_run_id"])
        path = run_dir / "assessment_manifest.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data["workspace_id"] = "other_workspace"
        path.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaises(QualityAssessmentError):
            self.service.get_assessment_bundle(manifest["quality_run_id"])

    def test_invalid_run_id_is_rejected(self):
        with self.assertRaises(KeyError):
            self.service._run("../../outside")


if __name__ == "__main__":
    unittest.main()
