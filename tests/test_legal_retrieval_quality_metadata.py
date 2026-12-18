from __future__ import annotations

import sys
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from evidencepilot.library_retrieval import LibraryHybridRetriever
from evidencepilot.document_indexing import _point_payload


class LegalRetrievalQualityMetadataTests(unittest.TestCase):

    def test_quality_warning_is_persisted_in_qdrant_payload(self):
        row = {
            "chunk_id": "chunk-1",
            "document_id": "doc-1",
            "text": "A short legal passage.",
            "automatic_review": {
                "decision": "approved",
                "policy_id": "legal-quality-v1",
                "quality_assessment": {
                    "quality_run_id": "quality-1",
                    "status": "flagged",
                    "search_warning": "Short chunk retained; verify context.",
                    "flags": [{"code": "short_chunk", "message": "Short chunk."}],
                },
            },
        }

        payload = _point_payload(row, "matter-1", "review-1")

        self.assertEqual(
            payload["automatic_review"]["quality_assessment"]["status"],
            "flagged",
        )
        self.assertIn(
            "verify context",
            payload["automatic_review"]["quality_assessment"]["search_warning"],
        )

    def test_flagged_quality_warning_is_exposed_by_retriever(self):
        row = {
            "automatic_review": {
                "quality_assessment": {
                    "status": "flagged",
                    "search_warning": "Quality warning: short chunk retained.",
                    "flags": [{"code": "short_chunk", "message": "Short chunk."}],
                    "policy_id": "legal-quality",
                    "policy_version": "1.0.0",
                }
            }
        }

        fields = LibraryHybridRetriever._quality_fields(row)

        self.assertEqual(fields["quality_status"], "flagged")
        self.assertIn("short chunk", fields["quality_warning"])


if __name__ == "__main__":
    unittest.main()
