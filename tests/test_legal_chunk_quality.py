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

    def test_short_chunks_are_searchable_but_integrity_and_ocr_flags_require_review(self):
        manifest = self.service.assess_preparation("prep_001")
        bundle = self.service.get_assessment_bundle(manifest["quality_run_id"])
        indexable = self.service.get_indexable_chunks(manifest["quality_run_id"])
        indexed_ids = {row["chunk_id"] for row in indexable}
        items = {row["chunk"]["chunk_id"]: row for row in bundle["items"]}

        self.assertEqual(indexed_ids, {"chunk_ok", "chunk_short"})
        short = next(row for row in indexable if row["chunk_id"] == "chunk_short")
        self.assertEqual(short["quality_assessment"]["status"], "flagged")
        self.assertIn("Quality warning:", short["quality_assessment"]["search_warning"])
        self.assertFalse(items["chunk_short"]["assessment"]["human_review_required"])
        self.assertTrue(items["chunk_corrupt"]["assessment"]["human_review_required"])
        self.assertTrue(items["chunk_ocr"]["assessment"]["human_review_required"])
        self.assertFalse(items["chunk_corrupt"]["effective_indexing_eligible"])
        self.assertFalse(items["chunk_ocr"]["effective_indexing_eligible"])
        self.assertEqual(bundle["manifest"]["review_required_chunk_count"], 2)
        self.assertEqual(
            bundle["manifest"]["flag_policy"]["short_chunk"],
            "indexable_with_warning",
        )

    def test_high_risk_flag_becomes_eligible_only_after_reviewer_keeps_it(self):
        manifest = self.service.assess_preparation("prep_001")
        run_id = manifest["quality_run_id"]
        before = self.service.get_assessment_bundle(run_id)
        corrupt = next(row for row in before["items"] if row["chunk"]["chunk_id"] == "chunk_corrupt")
        self.assertFalse(corrupt["effective_indexing_eligible"])

        after = self.service.record_human_decision(
            run_id, "chunk_corrupt", "keep_searchable",
            notes="Compared against the original source page.",
        )
        reviewed = next(row for row in after["items"] if row["chunk"]["chunk_id"] == "chunk_corrupt")
        self.assertTrue(reviewed["effective_indexing_eligible"])
        self.assertIn(
            "chunk_corrupt",
            {row["chunk_id"] for row in self.service.get_indexable_chunks(run_id)},
        )

    def test_high_risk_chunk_cannot_be_kept_without_a_reviewer_note(self):
        manifest = self.service.assess_preparation("prep_001")
        with self.assertRaisesRegex(ValueError, "Add a reviewer note"):
            self.service.record_human_decision(
                manifest["quality_run_id"], "chunk_corrupt", "keep_searchable"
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

    def test_reads_legacy_quality_snapshot_without_review_required_output(self):
        manifest = self.service.assess_preparation("prep_001")
        run_dir, _ = self.service._run(manifest["quality_run_id"])

        def read_jsonl(name):
            path = run_dir / name
            return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

        def write_jsonl(name, rows):
            path = run_dir / name
            path.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                encoding="utf-8",
            )

        assessments = read_jsonl("chunk_assessments.jsonl")
        by_id = {row["chunk_id"]: row for row in assessments}
        indexable = read_jsonl("indexable_chunks.jsonl")
        review_required = read_jsonl("review_required_chunks.jsonl")
        quarantined = read_jsonl("quarantined_chunks.jsonl")

        for assessment in assessments:
            assessment.pop("human_review_required", None)
            assessment["policy_version"] = "1.0.0"
        for chunk in review_required:
            assessment = by_id[chunk["chunk_id"]]
            assessment["indexing_eligible_by_default"] = True
        for chunk in indexable + review_required + quarantined:
            chunk["quality_assessment"] = by_id[chunk["chunk_id"]]

        write_jsonl("chunk_assessments.jsonl", assessments)
        write_jsonl("indexable_chunks.jsonl", indexable + review_required)
        (run_dir / "review_required_chunks.jsonl").unlink()

        manifest_path = run_dir / "assessment_manifest.json"
        legacy_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        legacy_manifest["schema_version"] = "1.0"
        legacy_manifest["policy_version"] = "1.0.0"
        legacy_manifest["outputs"].pop("review_required")
        manifest_path.write_text(
            json.dumps(legacy_manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        bundle = self.service.get_assessment_bundle(manifest["quality_run_id"])
        self.assertEqual(len(bundle["items"]), 5)
        self.assertTrue(
            all(
                item["effective_indexing_eligible"]
                for item in bundle["items"]
                if item["assessment"]["status"] == "flagged"
            )
        )

    def test_manifest_rejects_assessment_policy_version_mismatch(self):
        manifest = self.service.assess_preparation("prep_001")
        run_dir, _ = self.service._run(manifest["quality_run_id"])
        path = run_dir / "assessment_manifest.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data["policy_version"] = "1.0.0"
        path.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaisesRegex(QualityAssessmentError, "policy metadata differs"):
            self.service.get_assessment_bundle(manifest["quality_run_id"])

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
