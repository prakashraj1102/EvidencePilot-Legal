from __future__ import annotations

import sys
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from evidencepilot.legal_indexing_ui import render_legal_indexing


class FakeContainer:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def metric(self, *args, **kwargs):
        pass


class FakeStreamlit:
    def __init__(self):
        self.errors = []
        self.warnings = []
        self.captions = []
        self.buttons = []
        self.expanders = []

    def divider(self, *args, **kwargs):
        pass

    def subheader(self, *args, **kwargs):
        pass

    def caption(self, message, *args, **kwargs):
        self.captions.append(str(message))

    def columns(self, count):
        return [FakeContainer() for _ in range(count)]

    def metric(self, *args, **kwargs):
        pass

    def success(self, *args, **kwargs):
        pass

    def warning(self, message, *args, **kwargs):
        self.warnings.append(str(message))

    def error(self, message, *args, **kwargs):
        self.errors.append(str(message))

    def info(self, *args, **kwargs):
        pass

    def button(self, label, *args, **kwargs):
        self.buttons.append(str(label))
        return False

    def expander(self, label, *args, **kwargs):
        self.expanders.append(str(label))
        return FakeContainer()


class FakeQualityService:
    def assess_preparation(self, preparation_run_id):
        return {
            "quality_run_id": "quality_001",
            "policy_id": "test_policy",
            "policy_version": "1.0",
        }

    def get_assessment_bundle(self, quality_run_id):
        return {
            "items": [{
                "effective_indexing_eligible": True,
                "assessment": {"status": "auto_cleared"},
            }]
        }


class FakeIndexingService:
    def get_indexing_status(self, document_id, quality_run_id):
        return {
            "state": "recovery_required",
            "latest_attempt": {
                "index_run_id": "index_failed",
                "status": "failed",
                "started_at_utc": "2026-12-23T10:02:00+00:00",
                "error_message": "Injected partial upsert failure.",
            },
        }

    def list_index_runs(self, document_id):
        return [{
            "index_run_id": "index_failed",
            "status": "failed",
            "started_at_utc": "2026-12-23T10:02:00+00:00",
            "error_type": "RuntimeError",
            "error_message": "Injected partial upsert failure.",
        }]


class LegalIndexingUITests(unittest.TestCase):
    def test_failed_index_run_shows_recovery_warning_and_retry_action(self):
        st = FakeStreamlit()
        render_legal_indexing(
            st,
            {"matter_id": "matter_1", "status": "open"},
            "doc_001",
            {"preparation_run_id": "prep_001"},
            FakeQualityService(),
            FakeIndexingService(),
        )

        self.assertTrue(any("Qdrant may contain a partial update" in item for item in st.errors))
        self.assertIn("Retry indexing and reconcile search state", st.buttons)
        self.assertIn("Unresolved indexing attempt", st.expanders)
        self.assertTrue(any("Injected partial upsert failure" in item for item in st.captions))


if __name__ == "__main__":
    unittest.main()
