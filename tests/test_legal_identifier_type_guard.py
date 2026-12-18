from __future__ import annotations

from evidencepilot.legal_answer_generation import (
    LocalLegalAnswerGenerator,
    build_evidence_context,
    extract_labelled_identifiers,
    identify_requested_identifier_type,
)

HASH = "a" * 64


def candidate(text: str, chunk_id: str = "chunk-1", page: int = 1) -> dict:
    return {
        "chunk_id": chunk_id,
        "document_id": "doc-1",
        "source_sha256": HASH,
        "source_filename": "Agreement.pdf",
        "document_title": "Sale Agreement",
        "page_start": page,
        "page_end": page,
        "text": text,
        "workspace_id": "matter-1",
    }


class NoCallOpener:
    """Fail the test if deterministic identifier handling calls Ollama."""

    def __init__(self):
        self.calls = []

    def open(self, request, timeout):
        self.calls.append(request.full_url)
        raise AssertionError("Ollama should not be called for typed identifier verification")


def test_identifier_query_detects_court_case_number_before_other_identifier_types():
    assert identify_requested_identifier_type("What is the court case number?") == "court_case_number"
    assert identify_requested_identifier_type("What is the case no.?") == "court_case_number"
    assert identify_requested_identifier_type("What is the CNR number?") == "court_case_number"
    assert identify_requested_identifier_type("What is the document ID?") == "document_id"
    assert identify_requested_identifier_type("What is the property reference number?") == "property_reference"
    assert identify_requested_identifier_type("Summarise the payment terms") is None


def test_explicitly_labelled_case_number_is_returned_with_its_own_source():
    rows = [candidate("Court Case No.: CIV-2026-001", page=2)]
    sources, _ = build_evidence_context("What is the court case number?", rows, "matter-1")
    matches = extract_labelled_identifiers(sources, "court_case_number")
    assert matches == {"CIV-2026-001": ["S1"]}

    opener = NoCallOpener()
    answer = LocalLegalAnswerGenerator(opener=opener).generate(
        "What is the court case number?", rows, "matter-1"
    )
    assert answer["insufficient_evidence"] is False
    assert answer["claims"] == [{
        "text": "The court case number explicitly identified in the retrieved passages is CIV-2026-001.",
        "source_ids": ["S1"],
    }]
    assert answer["citation_ids_used"] == ["S1"]
    assert answer["answer_generation"] == "deterministic_identifier_check"
    assert answer["identifier_check_scope"] == "retrieved_passages_only"
    assert opener.calls == []


def test_document_id_is_not_substituted_for_missing_court_case_number():
    rows = [candidate("Document ID: DEMO-AGR-2026-001 Execution date: 12 January 2026", page=1)]
    opener = NoCallOpener()
    answer = LocalLegalAnswerGenerator(opener=opener).generate(
        "What is the court case number mentioned in the agreement?", rows, "matter-1"
    )

    assert answer["insufficient_evidence"] is True
    assert answer["claims"] == [{
        "text": (
            "The value DEMO-AGR-2026-001 is labelled as the document ID in the "
            "retrieved evidence; it is not labelled as a court case number."
        ),
        "source_ids": ["S1"],
    }]
    assert "not an exhaustive search" in answer["insufficiency_reason"]
    assert answer["citation_ids_used"] == ["S1"]
    assert answer["source_register"]["S1"]["page_start"] == 1
    assert opener.calls == []


def test_unlabelled_identifier_is_not_accepted_as_a_case_number():
    rows = [candidate("Reference: DEMO-AGR-2026-001")]
    sources, _ = build_evidence_context("What is the court case number?", rows, "matter-1")
    assert extract_labelled_identifiers(sources, "court_case_number") == {}


def test_document_id_query_returns_only_explicit_document_id():
    rows = [candidate("Document ID: DEMO-AGR-2026-001")]
    answer = LocalLegalAnswerGenerator(opener=NoCallOpener()).generate(
        "What is the document ID?", rows, "matter-1"
    )
    assert answer["insufficient_evidence"] is False
    assert "DEMO-AGR-2026-001" in answer["claims"][0]["text"]
    assert answer["identifier_type"] == "document_id"


def test_missing_case_number_does_not_claim_document_wide_absence():
    rows = [candidate("This is an agreement between the parties.")]
    answer = LocalLegalAnswerGenerator(opener=NoCallOpener()).generate(
        "What is the court case number?", rows, "matter-1"
    )
    assert answer["insufficient_evidence"] is True
    assert answer["claims"] == []
    assert "retrieved passages" in answer["insufficiency_reason"]
    assert "not an exhaustive search of the full document" in answer["insufficiency_reason"]
