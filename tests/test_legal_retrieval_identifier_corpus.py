from __future__ import annotations

from types import SimpleNamespace

import pytest

from evidencepilot.legal_retrieval import LegalRetrievalService


class FakeRegistry:
    def __init__(self, documents):
        self.documents = documents

    def list_documents(self, limit=5000):
        assert limit == 5000
        return self.documents


def test_identifier_corpus_uses_active_workspace_records_and_reports_unindexed_documents():
    rows = [
        {"chunk_id": "c1", "document_id": "doc-1", "text": "Document ID: A-001"},
        {"chunk_id": "c2", "document_id": "doc-1", "text": "Property reference: P-001"},
        {"chunk_id": "c3", "document_id": "doc-2", "text": "General clause"},
    ]
    service = object.__new__(LegalRetrievalService)
    service.workspace_id = "matter-1"
    service._closed = False
    service.retriever = SimpleNamespace(
        corpus_records=rows,
        registry=FakeRegistry([
            {"document_id": "doc-1"},
            {"document_id": "doc-2"},
            {"document_id": "doc-3"},
        ]),
    )

    result = service.indexed_corpus_for_identifier_lookup()

    assert result["workspace_id"] == "matter-1"
    assert result["records"] == rows
    assert result["coverage"] == {
        "indexed_document_count": 2,
        "registered_documents_not_indexed_count": 1,
    }


def test_identifier_corpus_rejects_closed_retrieval_service():
    service = object.__new__(LegalRetrievalService)
    service.workspace_id = "matter-1"
    service._closed = True
    with pytest.raises(RuntimeError, match="closed"):
        service.indexed_corpus_for_identifier_lookup()
