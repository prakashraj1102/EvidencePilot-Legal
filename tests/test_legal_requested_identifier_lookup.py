from __future__ import annotations

from evidencepilot.legal_answer_generation import LocalLegalAnswerGenerator


def make_corpus():
    return {
        "workspace_id": "eval_matter",
        "records": [{
            "chunk_id": "chunk-property-1",
            "workspace_id": "eval_matter",
            "document_id": "doc-1",
            "source_sha256": "a" * 64,
            "source_filename": "sample.pdf",
            "document_title": "Synthetic Agreement",
            "page_start": 1,
            "page_end": 1,
            "text": "| Property reference: | PROP-DEMO-042 |",
            "embedding_text": "Field: Property reference\nValue: PROP-DEMO-042",
        }],
        "coverage": {"indexed_document_count": 1, "registered_documents_not_indexed_count": 0},
    }


def test_requested_existing_identifier_is_returned():
    answer = LocalLegalAnswerGenerator().generate(
        "Does the matter contain property reference PROP-DEMO-042?",
        [], "eval_matter", identifier_corpus=make_corpus(),
    )
    assert answer["insufficient_evidence"] is False
    assert "PROP-DEMO-042" in answer["claims"][0]["text"]
    assert answer["requested_identifier_values"] == ["PROP-DEMO-042"]


def test_requested_nonexistent_identifier_does_not_return_another_value_of_same_type():
    answer = LocalLegalAnswerGenerator().generate(
        "Does the matter contain property reference PROP-DEMO-099?",
        [], "eval_matter", identifier_corpus=make_corpus(),
    )
    assert answer["insufficient_evidence"] is True
    assert answer["claims"] == []
    assert "PROP-DEMO-099" in answer["insufficiency_reason"]
    assert "PROP-DEMO-042" not in answer["insufficiency_reason"]


def test_generic_identifier_question_still_returns_found_values():
    answer = LocalLegalAnswerGenerator().generate(
        "What is the property reference?",
        [], "eval_matter", identifier_corpus=make_corpus(),
    )
    assert answer["insufficient_evidence"] is False
    assert "PROP-DEMO-042" in answer["claims"][0]["text"]
