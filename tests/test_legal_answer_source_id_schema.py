from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from evidencepilot.legal_answer_generation import (
    ANSWER_SCHEMA,
    LocalLegalAnswerGenerator,
    build_answer_schema,
)


class _FakeResponse:
    def __init__(self, value: dict):
        self._data = json.dumps(value).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self):
        return self._data


class _FakeOpener:
    def __init__(self):
        self.chat_payload = None

    def open(self, request, timeout):
        if request.full_url.endswith("/api/tags"):
            return _FakeResponse({"models": [{"name": "phi4-mini:3.8b"}]})
        self.chat_payload = json.loads(request.data.decode("utf-8"))
        return _FakeResponse({
            "message": {"content": json.dumps({
                "claims": [{
                    "text": "The completion date is 20 March 2026.",
                    "source_ids": ["S1"],
                }],
                "insufficient_evidence": False,
                "insufficiency_reason": "",
            })},
            "eval_count": 12,
            "eval_duration": 1_000_000_000,
            "done_reason": "stop",
        })


def _candidate(chunk_id: str, page: int) -> dict:
    return {
        "chunk_id": chunk_id,
        "workspace_id": "matter_test",
        "source_filename": "agreement.pdf",
        "document_id": "document_test",
        "source_sha256": "a" * 64,
        "text": f"The completion date is 20 March 2026. Evidence passage {chunk_id}.",
        "page_start": page,
        "page_end": page,
        "document_title": "Synthetic agreement",
        "section_title": "Completion and handover",
    }


class LegalAnswerSourceIdSchemaTests(unittest.TestCase):
    def test_schema_restricts_source_ids_to_current_evidence(self):
        schema = build_answer_schema({"S3", "S1", "S2"})
        source_id_schema = schema["properties"]["claims"]["items"]["properties"]["source_ids"]["items"]
        self.assertEqual(source_id_schema, {"type": "string", "enum": ["S1", "S2", "S3"]})
        self.assertEqual(
            ANSWER_SCHEMA["properties"]["claims"]["items"]["properties"]["source_ids"]["items"],
            {"type": "string"},
            "The shared base schema must not be mutated between requests.",
        )

    def test_schema_requires_at_least_one_valid_id(self):
        with self.assertRaises(ValueError):
            build_answer_schema(set())
        with self.assertRaises(ValueError):
            build_answer_schema({"S1", "S9x"})

    def test_generator_sends_dynamic_enum_and_explicit_allowed_ids(self):
        opener = _FakeOpener()
        generator = LocalLegalAnswerGenerator(opener=opener)
        result = generator.generate(
            "What is the completion date?",
            [_candidate("chunk_a", 2), _candidate("chunk_b", 3)],
            "matter_test",
            max_sources=2,
        )

        self.assertEqual(result["citation_id_validation"], "PASS")
        self.assertEqual(result["citation_ids_used"], ["S1"])
        schema = opener.chat_payload["format"]
        self.assertEqual(
            schema["properties"]["claims"]["items"]["properties"]["source_ids"]["items"]["enum"],
            ["S1", "S2"],
        )
        prompt = opener.chat_payload["messages"][1]["content"]
        self.assertIn("ONLY valid citation IDs for this answer are: [S1], [S2]", prompt)


if __name__ == "__main__":
    unittest.main()
