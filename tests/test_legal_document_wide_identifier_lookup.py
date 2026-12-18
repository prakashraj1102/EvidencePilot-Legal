from __future__ import annotations

import pytest

from evidencepilot.legal_answer_generation import (
    LocalAnswerError,
    LocalLegalAnswerGenerator,
    extract_labelled_identifiers,
)

HASH = "a" * 64
WORKSPACE = "matter-1"


class NoCallOpener:
    def open(self, request, timeout):
        raise AssertionError("Deterministic identifier lookup must not call Ollama")


def indexed_row(
    chunk_id: str,
    text: str,
    *,
    page: int = 1,
    filename: str = "Agreement.pdf",
    document_id: str = "doc-1",
    embedding_text: str | None = None,
    quality: dict | None = None,
) -> dict:
    row = {
        "chunk_id": chunk_id,
        "document_id": document_id,
        "source_sha256": HASH,
        "source_filename": filename,
        "document_title": filename,
        "page_start": page,
        "page_end": page,
        "text": text,
        "workspace_id": WORKSPACE,
    }
    if embedding_text is not None:
        row["embedding_text"] = embedding_text
    if quality is not None:
        row["automatic_review"] = {"quality_assessment": quality}
    return row


def corpus(records: list[dict], *, unindexed: int = 0) -> dict:
    return {
        "workspace_id": WORKSPACE,
        "records": records,
        "coverage": {"registered_documents_not_indexed_count": unindexed},
    }


def test_property_reference_field_context_is_recognised_and_found_outside_top_five():
    top_five = [
        {"chunk_id": f"retrieved-{i}", "text": f"Unrelated clause {i}"}
        for i in range(5)
    ]
    records = [indexed_row(f"chunk-{i}", f"General agreement clause {i}", page=i + 1) for i in range(36)]
    records.append(indexed_row(
        "property-ref-page-1",
        "Original source table with property description",
        embedding_text=(
            "Section: 2. DESCRIPTION OF PROPERTY\n"
            "Field: Property reference\n"
            "Sample description: PROP-DEMO-042"
        ),
        page=1,
    ))

    answer = LocalLegalAnswerGenerator(opener=NoCallOpener()).generate(
        "What is the property reference number?",
        top_five,
        WORKSPACE,
        identifier_corpus=corpus(records),
    )

    assert answer["answer_generation"] == "deterministic_identifier_check"
    assert answer["identifier_check_scope"] == "all_active_eligible_indexed_chunks_in_matter"
    assert answer["identifier_lookup"]["chunks_searched"] == 37
    assert answer["identifier_lookup"]["documents_searched"] == 1
    assert "PROP-DEMO-042" in answer["claims"][0]["text"]
    assert answer["citation_ids_used"] == ["S1"]
    assert answer["source_register"]["S1"]["chunk_id"] == "property-ref-page-1"
    assert answer["source_register"]["S1"]["page_start"] == 1


def test_document_wide_lookup_finds_explicit_case_number_outside_top_five():
    top_five = [indexed_row(f"other-{i}", "No identifier in this passage", page=i + 1) for i in range(5)]
    records = [indexed_row(f"plain-{i}", "General contract clause", page=i + 1) for i in range(25)]
    records.append(indexed_row(
        "case-number-page-4",
        "Court Case No.: CIV-2026-001",
        page=4,
    ))

    answer = LocalLegalAnswerGenerator(opener=NoCallOpener()).generate(
        "What is the court case number?",
        top_five,
        WORKSPACE,
        identifier_corpus=corpus(records),
    )

    assert answer["insufficient_evidence"] is False
    assert "CIV-2026-001" in answer["claims"][0]["text"]
    assert answer["source_register"]["S1"]["chunk_id"] == "case-number-page-4"
    assert answer["source_register"]["S1"]["page_start"] == 4
    assert answer["identifier_lookup"]["chunks_searched"] == 26


def test_missing_case_number_is_distinguished_from_document_id_across_full_index():
    records = [
        indexed_row(
            "document-id-page-1",
            "Document ID: DEMO-AGR-2026-001 Execution date: 12 January 2026",
            page=1,
        ),
        *[indexed_row(f"clause-{i}", f"General clause {i}", page=2 + i) for i in range(40)],
    ]

    answer = LocalLegalAnswerGenerator(opener=NoCallOpener()).generate(
        "What is the court case number mentioned in the agreement?",
        records[:5],
        WORKSPACE,
        identifier_corpus=corpus(records),
    )

    assert answer["insufficient_evidence"] is True
    assert answer["identifier_lookup"]["chunks_searched"] == 41
    assert answer["identifier_lookup"]["documents_searched"] == 1
    assert "DEMO-AGR-2026-001" in answer["claims"][0]["text"]
    assert "not labelled as a court case number" in answer["claims"][0]["text"]
    assert answer["source_register"]["S1"]["chunk_id"] == "document-id-page-1"
    assert "unindexed documents" in answer["insufficiency_reason"].casefold()


def test_quarantined_chunks_are_excluded_from_identifier_scan():
    records = [
        indexed_row(
            "quarantined-case",
            "Court Case No.: CIV-2026-001",
            quality={"status": "quarantined", "effective_indexing_eligible": False},
        ),
        indexed_row("plain", "No case number in this passage."),
    ]
    answer = LocalLegalAnswerGenerator(opener=NoCallOpener()).generate(
        "What is the court case number?",
        records,
        WORKSPACE,
        identifier_corpus=corpus(records),
    )
    assert answer["insufficient_evidence"] is True
    assert answer["identifier_lookup"]["chunks_searched"] == 1


def test_foreign_workspace_chunk_is_rejected():
    records = [
        {**indexed_row("foreign-case", "Court Case No.: CIV-2026-002"), "workspace_id": "another-matter"}
    ]
    with pytest.raises(LocalAnswerError, match="another workspace"):
        LocalLegalAnswerGenerator(opener=NoCallOpener()).generate(
            "What is the court case number?",
            records,
            WORKSPACE,
            identifier_corpus=corpus(records),
        )


def test_unindexed_registered_documents_are_disclosed_in_coverage_note():
    records = [indexed_row("doc-id", "Document ID: DEMO-001")]
    answer = LocalLegalAnswerGenerator(opener=NoCallOpener()).generate(
        "What is the document ID?",
        records,
        WORKSPACE,
        identifier_corpus=corpus(records, unindexed=2),
    )
    assert answer["insufficient_evidence"] is False
    assert "2 registered document(s)" in answer["identifier_lookup"]["coverage_note"]


def test_multiline_property_field_pattern_is_not_confused_with_another_identifier_type():
    source = {
        "source_id": "S1",
        "text": "Field: Property reference\nSample description: PROP-DEMO-042",
    }
    assert extract_labelled_identifiers([source], "property_reference") == {
        "PROP-DEMO-042": ["S1"]
    }
    assert extract_labelled_identifiers([source], "court_case_number") == {}
