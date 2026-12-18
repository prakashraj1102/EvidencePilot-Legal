from __future__ import annotations

import json
from pathlib import Path

import pytest

import evidencepilot.legal_document_processing as processing_module
from evidencepilot.legal_document_processing import LegalDocumentProcessingService


class FakeExtraction:
    def __init__(self, project_root, workspace_id, parser_backend):
        self.workspace_id = workspace_id
        self.parser_backend = parser_backend
        self.extractions_root = Path(project_root) / "data" / "workspaces" / workspace_id / "extractions"
        self.calls = []

    def extract_document(self, document_id, *, force=False):
        self.calls.append((document_id, force))
        return {
            "already_extracted": False,
            "run": {
                "extraction_run_id": "extract_test",
                "status": "completed_with_warnings",
                "pages_flagged_for_review": [2],
            },
        }

    def list_extractions(self, document_id):
        return []


class FakePreparation:
    def __init__(
        self,
        project_root,
        workspace_id,
        *,
        chunking_strategy="legacy_v1",
    ):
        self.workspace_id = workspace_id
        self.chunking_strategy = chunking_strategy
        self.preparations_root = Path(project_root) / "data" / "workspaces" / workspace_id / "preparations"
        self.calls = []

    def prepare_document(self, document_id, *, extraction_run_id, force=False):
        self.calls.append((document_id, extraction_run_id, force))
        return {
            "already_prepared": False,
            "run": {
                "preparation_run_id": "prepare_test",
                "status": "completed_with_warnings",
                "input_chunk_count": 4,
                "indexable_chunk_count": 3,
                "quarantined_chunk_count": 1,
            },
            "report": {"warnings": ["One chunk requires review."]},
        }

    def list_preparations(self, document_id):
        return []


def test_processing_uses_the_matter_workspace_and_runs_extract_then_prepare(monkeypatch, tmp_path):
    created = {}

    def make_extraction(*args, **kwargs):
        created["extraction"] = FakeExtraction(*args, **kwargs)
        return created["extraction"]

    def make_preparation(*args, **kwargs):
        created["preparation"] = FakePreparation(*args, **kwargs)
        return created["preparation"]

    monkeypatch.setattr(processing_module, "DocumentExtractionService", make_extraction)
    monkeypatch.setattr(processing_module, "DocumentPreparationService", make_preparation)

    service = LegalDocumentProcessingService(tmp_path, "legal_matter_123")
    result = service.process_document("doc_abc")

    assert created["extraction"].workspace_id == "legal_matter_123"
    assert created["extraction"].parser_backend == "docling"
    assert created["extraction"].calls == [("doc_abc", False)]
    assert created["preparation"].calls == [("doc_abc", "extract_test", False)]
    assert created["preparation"].chunking_strategy == "legal_structure_aware_v1"
    assert result["preparation"]["indexable_chunk_count"] == 3
    assert result["pages_flagged_for_review"] == [2]
    assert result["warnings"] == ["One chunk requires review."]


def test_extraction_error_stops_before_preparation(monkeypatch, tmp_path):
    class BrokenExtraction(FakeExtraction):
        def extract_document(self, document_id, *, force=False):
            raise RuntimeError("extraction failed")

    created = {}
    monkeypatch.setattr(processing_module, "DocumentExtractionService", BrokenExtraction)
    monkeypatch.setattr(
        processing_module,
        "DocumentPreparationService",
        lambda *args, **kwargs: created.setdefault("preparation", FakePreparation(*args, **kwargs)),
    )

    service = LegalDocumentProcessingService(tmp_path, "legal_matter_123")
    with pytest.raises(RuntimeError, match="extraction failed"):
        service.process_document("doc_abc")
    assert "preparation" in created
    assert created["preparation"].calls == []


def test_page_previews_reject_paths_outside_extraction_workspace(monkeypatch, tmp_path):
    class UnsafeExtraction(FakeExtraction):
        def list_extractions(self, document_id):
            outside = tmp_path / "outside.jsonl"
            outside.write_text(json.dumps({"page_number_physical": 1, "char_count": 1, "normalized_text": "x"}) + "\n")
            return [{
                "extraction_run_id": "extract_unsafe",
                "status": "completed",
                "pages_jsonl_relpath": outside.relative_to(tmp_path).as_posix(),
            }]

    monkeypatch.setattr(processing_module, "DocumentExtractionService", UnsafeExtraction)
    monkeypatch.setattr(processing_module, "DocumentPreparationService", FakePreparation)
    service = LegalDocumentProcessingService(tmp_path, "legal_matter_123")

    with pytest.raises(FileNotFoundError, match="outside"):
        service.page_previews("doc_abc")
