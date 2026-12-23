from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from evidencepilot.legal_quality_ui import render_quality_assessment


class FakeContainer:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def metric(self, *args, **kwargs):
        pass


class FakeStreamlit:
    def __init__(self):
        self.warnings = []
        self.text_values = []

    def divider(self, *args, **kwargs):
        pass

    def subheader(self, *args, **kwargs):
        pass

    def caption(self, *args, **kwargs):
        pass

    def markdown(self, *args, **kwargs):
        pass

    def success(self, *args, **kwargs):
        pass

    def warning(self, message, *args, **kwargs):
        self.warnings.append(str(message))

    def info(self, *args, **kwargs):
        pass

    def text(self, value, *args, **kwargs):
        self.text_values.append(str(value))

    def columns(self, count):
        return [FakeContainer() for _ in range(count)]

    def button(self, *args, **kwargs):
        return False

    def expander(self, *args, **kwargs):
        return FakeContainer()


class FakeQualityService:
    def __init__(self, project_root: Path, bundle: dict):
        self.project_root = project_root
        self.bundle = bundle

    def assess_preparation(self, preparation_run_id: str):
        return self.bundle["manifest"]

    def get_assessment_bundle(self, quality_run_id: str):
        return self.bundle


class LegalQualityUITests(unittest.TestCase):
    def test_renders_auto_cleared_chunks_and_extraction_advisory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            warning = (
                "Quality warning: Independent PDF cross-check recommends visual inspection."
            )
            item = {
                "chunk": {
                    "chunk_id": "clean-chunk-001",
                    "page_number_physical": 1,
                    "token_count_exact": 24,
                    "text": "The agreement was signed by both parties.",
                },
                "assessment": {
                    "status": "auto_cleared",
                    "flags": [],
                    "extraction_warnings": [
                        "Independent PDF cross-check recommends visual inspection."
                    ],
                    "search_warning": warning,
                },
                "human_override": None,
                "effective_indexing_eligible": True,
                "source_page_excerpt": "Original source page excerpt.",
                "pymupdf_reference_render": None,
            }
            manifest = {
                "preparation_run_id": "prep-ui-001",
                "quality_run_id": "quality-ui-001",
                "policy_id": "evidencepilot_legal_chunk_quality",
                "policy_version": "1.2.0",
                "chunk_count": 1,
                "preparation_stage_quarantined_chunk_count": 0,
            }
            bundle = {
                "manifest": manifest,
                "counts": {"auto_cleared": 1, "flagged": 0, "quarantined": 0},
                "items": [item],
            }
            service = FakeQualityService(root, bundle)
            st = FakeStreamlit()

            render_quality_assessment(
                st, service, {"preparation_run_id": "prep-ui-001"}
            )

            self.assertIn("The agreement was signed by both parties.", st.text_values)
            self.assertIn("Original source page excerpt.", st.text_values)
            self.assertIn(warning, st.warnings)


if __name__ == "__main__":
    unittest.main()
