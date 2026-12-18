from __future__ import annotations

from evidencepilot.legal_answer_generation import LocalLegalAnswerGenerator


class NoCallOpener:
    def open(self, request, timeout):
        raise AssertionError("An explicit identifier lookup must not call Ollama")


def test_explicit_case_number_is_found_by_document_wide_identifier_lookup():
    workspace_id = "matter-positive-control"
    indexed_corpus = {
        "workspace_id": workspace_id,
        "records": [
            {
                "chunk_id": f"ordinary-{i}",
                "document_id": "doc-1",
                "source_sha256": "a" * 64,
                "source_filename": "Synthetic_Case.pdf",
                "document_title": "Synthetic Case",
                "page_start": i + 1,
                "page_end": i + 1,
                "text": f"Ordinary agreement clause {i}.",
                "workspace_id": workspace_id,
            }
            for i in range(30)
        ] + [
            {
                "chunk_id": "case-number-page-7",
                "document_id": "doc-1",
                "source_sha256": "a" * 64,
                "source_filename": "Synthetic_Case.pdf",
                "document_title": "Synthetic Case",
                "page_start": 7,
                "page_end": 7,
                "text": "Court Case No.: CIV-2026-001",
                "workspace_id": workspace_id,
            }
        ],
        "coverage": {"registered_documents_not_indexed_count": 0},
    }

    answer = LocalLegalAnswerGenerator(opener=NoCallOpener()).generate(
        "What is the court case number?",
        candidates=[],
        workspace_id=workspace_id,
        identifier_corpus=indexed_corpus,
    )

    assert answer["insufficient_evidence"] is False
    assert "CIV-2026-001" in answer["claims"][0]["text"]
    assert answer["citation_id_validation"] == "PASS"
    assert answer["source_register"]["S1"]["chunk_id"] == "case-number-page-7"
    assert answer["source_register"]["S1"]["page_start"] == 7
    assert answer["identifier_lookup"]["chunks_searched"] == 31
