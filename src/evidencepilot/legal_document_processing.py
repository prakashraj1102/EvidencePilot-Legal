"""Run the existing extraction and preparation pipeline for one legal matter."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from evidencepilot.document_extraction import DocumentExtractionService
from evidencepilot.document_preparation import DocumentPreparationService


class LegalDocumentProcessingService:
    """Coordinate page-aware extraction and reviewable chunk preparation."""

    def __init__(
        self,
        project_root: str | Path,
        workspace_id: str,
        parser_backend: str = "docling",
    ) -> None:
        self.project_root = Path(project_root).expanduser().resolve()
        self.workspace_id = workspace_id
        self.extraction = DocumentExtractionService(
            self.project_root,
            workspace_id=workspace_id,
            parser_backend=parser_backend,
        )
        self.preparation = DocumentPreparationService(
            self.project_root,
            workspace_id=workspace_id,
            chunking_strategy="legal_structure_aware_v1",
        )

    def process_document(self, document_id: str, *, force: bool = False) -> dict[str, Any]:
        """Extract a registered PDF, then prepare chunks without approving or indexing them."""
        extraction_result = self.extraction.extract_document(document_id, force=force)
        extraction_run = extraction_result["run"]
        preparation_result = self.preparation.prepare_document(
            document_id,
            extraction_run_id=extraction_run["extraction_run_id"],
            force=force,
        )
        preparation_run = preparation_result["run"]
        report = preparation_result.get("report") or self._read_report(
            preparation_run.get("report_json_relpath"),
            self.preparation.preparations_root,
        )

        return {
            "document_id": document_id,
            "extraction": extraction_run,
            "preparation": preparation_run,
            "already_extracted": extraction_result.get("already_extracted", False),
            "already_prepared": preparation_result.get("already_prepared", False),
            "warnings": report.get("warnings", []),
            "pages_flagged_for_review": extraction_run.get("pages_flagged_for_review", []),
        }

    def list_runs(self, document_id: str) -> dict[str, list[dict[str, Any]]]:
        return {
            "extractions": self.extraction.list_extractions(document_id),
            "preparations": self.preparation.list_preparations(document_id),
        }

    def page_previews(
        self,
        document_id: str,
        extraction_run_id: str | None = None,
        *,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """Read a small, path-checked sample of extracted page text for inspection."""
        if not 1 <= limit <= 50:
            raise ValueError("limit must be between 1 and 50.")
        runs = self.extraction.list_extractions(document_id)
        run = next(
            (
                item for item in runs
                if item["status"] in {"completed", "completed_with_warnings"}
                and (extraction_run_id is None or item["extraction_run_id"] == extraction_run_id)
            ),
            None,
        )
        if run is None:
            return []

        pages_path = self._safe_output_path(
            run.get("pages_jsonl_relpath"), self.extraction.extractions_root
        )
        pages: list[dict[str, Any]] = []
        with pages_path.open("r", encoding="utf-8") as source:
            for line in source:
                if not line.strip():
                    continue
                page = json.loads(line)
                pages.append({
                    "page_number": int(page["page_number_physical"]),
                    "char_count": int(page.get("char_count", 0)),
                    "text": str(page.get("normalized_text") or ""),
                })
                if len(pages) >= limit:
                    break
        return pages

    def _read_report(self, relative_path: str | None, allowed_root: Path) -> dict[str, Any]:
        path = self._safe_output_path(relative_path, allowed_root)
        return json.loads(path.read_text(encoding="utf-8"))

    def _safe_output_path(self, relative_path: str | None, allowed_root: Path) -> Path:
        if not relative_path:
            raise FileNotFoundError("The processing run does not reference its output file.")
        path = (self.project_root / relative_path).resolve()
        if not path.is_relative_to(allowed_root.resolve()) or not path.is_file():
            raise FileNotFoundError("The processing output is missing or outside its workspace folder.")
        return path
