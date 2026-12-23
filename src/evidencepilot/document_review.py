"""Auditable human review of prepared EvidencePilot chunks.

Review decisions are append-only SQLite events. Finalized review snapshots are
immutable files; only explicitly approved chunks appear in approved_chunks.jsonl.
This module never changes extraction/preparation source artifacts or search indexes.
"""
from __future__ import annotations

import json
import re
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from evidencepilot.document_registry import DocumentRegistry, RegistryIntegrityError


class ReviewError(RuntimeError):
    """Raised when a prepared chunk cannot safely be reviewed or finalized."""


ALLOWED_DECISIONS = {"approved", "quarantined", "pending"}
ALLOWED_QUARANTINE_REASONS = {
    "page_header_footer",
    "malformed_or_uninterpretable_table",
    "not_research_evidence",
    "duplicated_or_redundant",
    "extraction_artifact_or_corrupted_text",
    "other",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ReviewError(f"Invalid JSON in {path.name}: {exc}") from exc
    if not isinstance(value, dict):
        raise ReviewError(f"Expected a JSON object in {path.name}.")
    return value


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as file_obj:
        for line_no, line in enumerate(file_obj, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ReviewError(f"Invalid JSON in {path.name}, line {line_no}: {exc}") from exc
            if not isinstance(row, dict):
                raise ReviewError(f"Expected a JSON object in {path.name}, line {line_no}.")
            rows.append(row)
    return rows


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as file_obj:
        for row in rows:
            file_obj.write(json.dumps(row, ensure_ascii=False) + "\n")
        file_obj.flush()
    temporary.replace(path)


def _collapsed(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _clean_table_context_value(value: str) -> str:
    value = value.replace(r"\|", "|")
    value = re.sub(r"_{2,}", " ", value)
    return re.sub(r"\s+", " ", value).strip() or "[blank]"

def _validate_column_labelled_table_context(
    chunk: dict[str, Any], page_text: str, start: int, end: int, target_tokens: int, model_max: int
) -> None:
    """Validate v2 retrieval context against exact source-cell spans and table headers."""
    chunk_id = str(chunk.get("chunk_id") or "unknown")
    if chunk.get("structure_type") != "table":
        raise ReviewError(f"Chunk {chunk_id} has labelled table context but is not a table.")
    header_start = int(chunk.get("table_header_start_char_on_page", -1))
    header_end = int(chunk.get("table_header_end_char_on_page", -1))
    header_text = str(chunk.get("table_header_text") or "")
    if (header_start < 0 or header_end <= header_start or header_end > len(page_text)
            or _collapsed(page_text[header_start:header_end]) != _collapsed(header_text)):
        raise ReviewError(f"Chunk {chunk_id} table header does not match its source-page offsets.")

    header_line = header_text.splitlines()[0] if header_text.splitlines() else ""
    source_headers = [value.strip() for value in header_line.strip().strip("|").split("|")]
    section_title = str(chunk.get("section_title") or "").strip()
    kind = str(chunk.get("table_context_kind") or "")
    cells = chunk.get("table_context_cells")
    if not isinstance(cells, list):
        raise ReviewError(f"Chunk {chunk_id} has missing table-cell provenance.")

    if kind == "header_only":
        if cells:
            raise ReviewError(f"Chunk {chunk_id} header-only context unexpectedly contains cells.")
        prefix = f"Section: {section_title}\n" if section_title else ""
        expected = prefix + "Table columns: " + "; ".join(source_headers)
    elif kind in {"rows", "cells", "key_value_rows", "key_value_cells"}:
        is_key_value = kind in {"key_value_rows", "key_value_cells"}
        if not cells:
            raise ReviewError(f"Chunk {chunk_id} labelled table context has no source cells.")
        grouped: dict[int, list[dict[str, Any]]] = {}
        last_key: tuple[int, int] | None = None
        for cell in cells:
            if not isinstance(cell, dict):
                raise ReviewError(f"Chunk {chunk_id} contains invalid table-cell provenance.")
            row_index = int(cell.get("row_index", 0))
            column_index = int(cell.get("column_index", 0))
            label = str(cell.get("column_header") or "").strip()
            source_text = str(cell.get("source_text") or "")
            cell_start = int(cell.get("start_char_on_page", -1))
            cell_end = int(cell.get("end_char_on_page", -1))
            key = (row_index, column_index)
            if row_index < 1 or column_index < 1 or not label or cell_end < cell_start:
                raise ReviewError(f"Chunk {chunk_id} contains incomplete table-cell provenance.")
            if last_key is not None and key <= last_key:
                raise ReviewError(f"Chunk {chunk_id} table-cell provenance is not in source order.")
            last_key = key
            if cell_start < start or cell_end > end or cell_end > len(page_text):
                raise ReviewError(f"Chunk {chunk_id} table-cell offsets fall outside its source chunk.")
            if _collapsed(page_text[cell_start:cell_end]) != _collapsed(source_text):
                raise ReviewError(f"Chunk {chunk_id} table-cell text does not match its source-page offsets.")
            if is_key_value:
                expected_label = "Field" if column_index == 1 else "Value" if column_index == 2 else None
                if label != expected_label:
                    raise ReviewError(f"Chunk {chunk_id} has an invalid key/value cell label.")
            elif label not in source_headers and not label.startswith("Column "):
                raise ReviewError(f"Chunk {chunk_id} table-cell label is absent from the source header.")
            grouped.setdefault(row_index, []).append({
                "column_index": column_index,
                "column_header": label,
                "source_text": source_text,
            })

        paragraphs = []
        for row_cells in grouped.values():
            lines = [f"Section: {section_title}"] if section_title else []
            if kind == "key_value_rows":
                by_column = {cell["column_index"]: cell for cell in row_cells}
                if set(by_column) != {1, 2}:
                    raise ReviewError(f"Chunk {chunk_id} key/value row must preserve both source cells.")
                field = _clean_table_context_value(by_column[1]["source_text"]).removesuffix(":").strip()
                value = _clean_table_context_value(by_column[2]["source_text"])
                lines.extend((f"Field: {field}", f"Value: {value}"))
            elif kind == "key_value_cells":
                if len(row_cells) != 1:
                    raise ReviewError(f"Chunk {chunk_id} key/value cell chunk must contain one source cell.")
                cell = row_cells[0]
                value = _clean_table_context_value(cell["source_text"])
                if cell["column_index"] == 1:
                    value = value.removesuffix(":").strip()
                lines.append(f"{cell['column_header']}: {value}")
            else:
                for cell in row_cells:
                    lines.append(
                        f"{cell['column_header']}: {_clean_table_context_value(cell['source_text'])}"
                    )
            paragraphs.append("\n".join(lines))
        expected = "\n\n".join(paragraphs)
    else:
        raise ReviewError(f"Chunk {chunk_id} has an unknown table-context kind: {kind!r}.")

    embedding_text = str(chunk.get("embedding_text") or "")
    if _collapsed(expected) != _collapsed(embedding_text):
        raise ReviewError(f"Chunk {chunk_id} labelled embedding text differs from its recorded source cells.")
    embedding_tokens = int(chunk.get("embedding_token_count_exact", 0))
    if embedding_tokens < 1 or embedding_tokens > target_tokens or embedding_tokens > model_max:
        raise ReviewError(f"Chunk {chunk_id} embedding context violates its recorded token limit.")
    if int(chunk.get("token_count_exact", -1)) != embedding_tokens:
        raise ReviewError(f"Chunk {chunk_id} token_count_exact differs from its labelled embedding context count.")


class DocumentChunkReviewService:
    """Review prepared chunks and create an immutable approval snapshot."""

    def __init__(self, project_root: str | Path, workspace_id: str = "local_default") -> None:
        self.project_root = Path(project_root).expanduser().resolve()
        self.workspace_id = workspace_id
        self.registry = DocumentRegistry(
            project_root=self.project_root,
            workspace_id=workspace_id,
            max_file_size_mb=50,
        )
        self.workspace_root = self.registry.workspace_root
        self.preparations_root = self.workspace_root / "preparations"
        self.extractions_root = self.workspace_root / "extractions"
        self.reviews_root = self.workspace_root / "reviews"
        self.database_path = self.registry.database_path
        self._initialize_schema()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 30000")
        return connection

    @contextmanager
    def _connection(self):
        connection = self._connect()
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _initialize_schema(self) -> None:
        with self._connection() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS document_chunk_review_decisions (
                    decision_seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    decision_id TEXT NOT NULL UNIQUE,
                    workspace_id TEXT NOT NULL,
                    document_id TEXT NOT NULL,
                    preparation_run_id TEXT NOT NULL,
                    chunk_id TEXT NOT NULL,
                    decision TEXT NOT NULL CHECK(decision IN ('approved','quarantined','pending')),
                    reason_code TEXT,
                    notes TEXT,
                    reviewer TEXT NOT NULL,
                    decided_at_utc TEXT NOT NULL,
                    FOREIGN KEY(workspace_id, document_id)
                        REFERENCES documents(workspace_id, document_id) ON DELETE RESTRICT,
                    FOREIGN KEY(preparation_run_id)
                        REFERENCES document_preparation_runs(preparation_run_id) ON DELETE RESTRICT
                );

                CREATE INDEX IF NOT EXISTS idx_chunk_review_latest
                    ON document_chunk_review_decisions(workspace_id, preparation_run_id, chunk_id, decision_seq DESC);

                CREATE TABLE IF NOT EXISTS document_chunk_review_snapshots (
                    review_run_id TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL,
                    document_id TEXT NOT NULL,
                    preparation_run_id TEXT NOT NULL,
                    source_sha256 TEXT NOT NULL CHECK(length(source_sha256) = 64),
                    status TEXT NOT NULL CHECK(status IN ('completed','superseded')),
                    output_relpath TEXT NOT NULL,
                    approved_chunk_count INTEGER NOT NULL,
                    quarantined_chunk_count INTEGER NOT NULL,
                    completed_at_utc TEXT NOT NULL,
                    FOREIGN KEY(workspace_id, document_id)
                        REFERENCES documents(workspace_id, document_id) ON DELETE RESTRICT,
                    FOREIGN KEY(preparation_run_id)
                        REFERENCES document_preparation_runs(preparation_run_id) ON DELETE RESTRICT
                );

                CREATE INDEX IF NOT EXISTS idx_review_snapshots_preparation
                    ON document_chunk_review_snapshots(workspace_id, preparation_run_id, completed_at_utc DESC);
                """
            )

    def list_documents(self) -> list[dict[str, Any]]:
        return self.registry.list_documents(limit=5000)

    def list_preparations(self, document_id: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT * FROM document_preparation_runs WHERE workspace_id = ?"
        params: list[Any] = [self.workspace_id]
        if document_id is not None:
            query += " AND document_id = ?"
            params.append(document_id)
        query += " ORDER BY started_at_utc DESC"
        with self._connection() as connection:
            rows = connection.execute(query, params).fetchall()
        output = []
        for row in rows:
            value = dict(row)
            value["config"] = json.loads(value.pop("config_json"))
            output.append(value)
        return output

    def _get_preparation_row(self, preparation_run_id: str) -> dict[str, Any]:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM document_preparation_runs WHERE workspace_id = ? AND preparation_run_id = ?",
                (self.workspace_id, preparation_run_id),
            ).fetchone()
        if row is None:
            raise KeyError(f"Preparation run not found in workspace {self.workspace_id}: {preparation_run_id}")
        result = dict(row)
        result["config"] = json.loads(result.pop("config_json"))
        if result.get("status") not in {"completed", "completed_with_warnings"}:
            raise ReviewError("Only completed preparation runs can be reviewed.")
        return result

    def _safe_file(self, relative_path: str, allowed_dir: Path) -> Path:
        path = (self.project_root / relative_path).resolve()
        if not path.is_relative_to(allowed_dir.resolve()):
            raise ReviewError("A registered artifact path escapes its allowed workspace folder.")
        if not path.is_file():
            raise FileNotFoundError(f"Required review artifact is missing: {relative_path}")
        return path

    def _load_bundle(self, preparation_run_id: str) -> dict[str, Any]:
        prep = self._get_preparation_row(preparation_run_id)
        document_id = prep["document_id"]
        source_hash = prep["source_sha256"]
        doc = next((d for d in self.registry.list_documents(limit=5000) if d["document_id"] == document_id), None)
        if doc is None:
            raise ReviewError("The prepared document is missing from the workspace registry.")
        if doc["source_sha256"] != source_hash or not self.registry.verify_original(document_id):
            raise RegistryIntegrityError("The original PDF is missing or its SHA-256 no longer matches the registry.")

        prep_dir = (self.project_root / prep["output_relpath"]).resolve()
        if not prep_dir.is_relative_to(self.preparations_root.resolve()) or not prep_dir.is_dir():
            raise ReviewError("The preparation output directory is missing or outside the workspace.")
        indexable_path = self._safe_file(prep["indexable_jsonl_relpath"], prep_dir)
        quarantined_path = self._safe_file(prep["quarantined_jsonl_relpath"], prep_dir)
        report_path = self._safe_file(prep["report_json_relpath"], prep_dir)
        metadata_path = self._safe_file(prep["metadata_json_relpath"], prep_dir)
        manifest_path = prep_dir / "preparation_manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError("Preparation manifest is missing.")

        chunks = _read_jsonl(indexable_path)
        preparation_quarantined = _read_jsonl(quarantined_path)
        report = _read_json(report_path)
        metadata = _read_json(metadata_path)
        manifest = _read_json(manifest_path)
        if (report.get("document_id") != document_id or report.get("source_sha256") != source_hash
                or report.get("preparation_run_id") != preparation_run_id):
            raise ReviewError("Preparation report provenance does not match its registry record.")
        if manifest.get("document_id") != document_id or manifest.get("preparation_run_id") != preparation_run_id:
            raise ReviewError("Preparation manifest identity does not match its registry record.")
        if manifest.get("source_sha256") != source_hash:
            raise ReviewError("Preparation manifest source hash does not match the registered PDF.")
        if manifest.get("status") not in {"completed", "completed_with_warnings"}:
            raise ReviewError("Preparation manifest does not record a successful preparation.")
        if manifest.get("extraction_run_id") != prep.get("extraction_run_id"):
            raise ReviewError("Preparation manifest references a different extraction run.")
        if metadata.get("document_id") != document_id or metadata.get("source_sha256") != source_hash:
            raise ReviewError("Document metadata provenance does not match the registered PDF.")
        if len(chunks) != int(prep.get("indexable_chunk_count") or -1):
            raise ReviewError("Prepared chunk count differs from the preparation registry.")
        if len(chunks) != int(report.get("indexable_chunk_count", -1)):
            raise ReviewError("Prepared chunk count differs from the validation report.")
        if len(preparation_quarantined) != int(report.get("quarantined_chunk_count", -1)):
            raise ReviewError("Preparation-stage quarantine count differs from the validation report.")
        for record in preparation_quarantined:
            if record.get("document_id") not in {None, document_id}:
                raise ReviewError("A preparation-quarantined record belongs to a different document.")
            if record.get("source_sha256") not in {None, source_hash}:
                raise ReviewError("A preparation-quarantined record has a mismatched source hash.")

        # Locate and validate the exact extraction page text used for offset provenance.
        with self._connection() as connection:
            extraction = connection.execute(
                "SELECT * FROM document_extraction_runs WHERE workspace_id = ? AND extraction_run_id = ?",
                (self.workspace_id, prep["extraction_run_id"]),
            ).fetchone()
        if extraction is None:
            raise ReviewError("The source extraction run is missing from the registry.")
        extraction = dict(extraction)
        if extraction["document_id"] != document_id or extraction["source_sha256"] != source_hash:
            raise ReviewError("The extraction run belongs to a different source document.")
        if extraction.get("status") not in {"completed", "completed_with_warnings"}:
            raise ReviewError("The source extraction run is not in a successful state.")
        if int(extraction.get("page_count") or -1) != int(doc["page_count"]):
            raise ReviewError("Extraction page count does not match the registered document.")
        extraction_dir = (self.project_root / extraction["output_relpath"]).resolve()
        if not extraction_dir.is_relative_to(self.extractions_root.resolve()):
            raise ReviewError("The extraction output path escapes the workspace extraction folder.")
        pages_path = self._safe_file(extraction["pages_jsonl_relpath"], extraction_dir)
        extraction_report_path = self._safe_file(extraction["report_json_relpath"], extraction_dir)
        extraction_manifest_path = extraction_dir / "extraction_manifest.json"
        if not extraction_manifest_path.is_file():
            raise FileNotFoundError("Source extraction manifest is missing.")
        extraction_report = _read_json(extraction_report_path)
        extraction_manifest = _read_json(extraction_manifest_path)
        manifest_hash = extraction_manifest.get(
            "source_sha256", extraction_manifest.get("source", {}).get("source_sha256")
        )
        if (extraction_report.get("document_id") != document_id
                or extraction_report.get("source_sha256") != source_hash
                or int(extraction_report.get("page_count", -1)) != int(doc["page_count"])):
            raise ReviewError("Source extraction report does not match the registered PDF.")
        if (extraction_manifest.get("document_id") != document_id
                or extraction_manifest.get("extraction_run_id") != prep["extraction_run_id"]
                or manifest_hash != source_hash
                or extraction_manifest.get("status") not in {"completed", "completed_with_warnings"}):
            raise ReviewError("Source extraction manifest does not match the registered extraction run.")
        pages = _read_jsonl(pages_path)
        if len(pages) != int(doc["page_count"]):
            raise ReviewError("Extraction page file row count does not match the registered PDF.")
        hybrid_report = extraction_report.get("hybrid_verification")
        hybrid_verification_enabled = "hybrid_verification" in extraction_report
        if hybrid_verification_enabled and not isinstance(hybrid_report, dict):
            raise ReviewError("Extraction hybrid-verification report is invalid.")

        def reported_pages(field: str) -> set[int]:
            values = (hybrid_report or {}).get(field, [])
            if not isinstance(values, list):
                raise ReviewError(f"Extraction hybrid-verification field {field} is invalid.")
            try:
                page_numbers = {int(value) for value in values}
            except (TypeError, ValueError) as exc:
                raise ReviewError(f"Extraction hybrid-verification field {field} is invalid.") from exc
            if any(value < 1 or value > int(doc["page_count"]) for value in page_numbers):
                raise ReviewError(f"Extraction hybrid-verification field {field} contains an invalid page.")
            return page_numbers

        blocking_verification_pages = reported_pages(
            "pages_blocking_indexing_pending_manual_check"
        )
        visual_review_pages = reported_pages("pages_needing_visual_review")
        page_map: dict[int, dict[str, Any]] = {}
        for page in pages:
            page_number = int(page.get("page_number_physical", 0))
            if (page.get("document_id") != document_id
                    or page.get("source_sha256") != source_hash
                    or page_number < 1 or page_number > int(doc["page_count"])
                    or page_number in page_map):
                raise ReviewError("Extraction page records contain invalid or mismatched provenance.")
            page_map[page_number] = page
        if set(page_map) != set(range(1, int(doc["page_count"]) + 1)):
            raise ReviewError("Extraction page records do not cover every physical PDF page.")

        seen_ids: set[str] = set()
        prepared_with_context: list[dict[str, Any]] = []
        target_tokens = int(metadata.get("target_tokens", 0))
        model_max = int(metadata.get("model_max_seq_length", 0))
        for chunk in chunks:
            chunk_id = str(chunk.get("chunk_id") or "")
            if not chunk_id or chunk_id in seen_ids:
                raise ReviewError("Prepared chunk IDs must be present and unique.")
            seen_ids.add(chunk_id)
            if chunk.get("document_id") != document_id or chunk.get("source_sha256") != source_hash:
                raise ReviewError(f"Chunk {chunk_id} has mismatched document/hash provenance.")
            if chunk.get("source_extraction_run_id") != prep["extraction_run_id"]:
                raise ReviewError(f"Chunk {chunk_id} refers to a different extraction run.")
            page_start = int(chunk.get("page_start", 0))
            page_end = int(chunk.get("page_end", 0))
            page_number = int(chunk.get("page_number_physical", page_start))
            if page_start != page_end or page_number != page_start or page_number not in page_map:
                raise ReviewError(f"Chunk {chunk_id} has invalid physical page provenance.")
            text = str(chunk.get("text") or "")
            if not text.strip():
                raise ReviewError(f"Chunk {chunk_id} has empty text.")
            token_count = int(chunk.get("token_count_exact", -1))
            if token_count < 1 or token_count > target_tokens or token_count > model_max:
                raise ReviewError(f"Chunk {chunk_id} violates its recorded token limit.")
            start = int(chunk.get("start_char_on_page", -1))
            end = int(chunk.get("end_char_on_page", -1))
            page_record = page_map[page_number]
            page_text = str(page_record.get("normalized_text") or "")
            extraction_verification = page_record.get("pymupdf_verification")
            if hybrid_verification_enabled:
                if not isinstance(extraction_verification, dict):
                    extraction_verification = {
                        "backend": (hybrid_report or {}).get("backend", "unknown"),
                        "status": "verification_metadata_missing",
                        "severity": "blocking_review",
                        "flags": ["page_verification_metadata_missing"],
                    }
                else:
                    extraction_verification = dict(extraction_verification)
                raw_verification_flags = extraction_verification.get("flags") or []
                if not isinstance(raw_verification_flags, list):
                    extraction_verification["severity"] = "blocking_review"
                    verification_flags = ["page_verification_flags_metadata_invalid"]
                else:
                    verification_flags = [str(value) for value in raw_verification_flags]
                if page_number in blocking_verification_pages:
                    extraction_verification["severity"] = "blocking_review"
                    if "report_marks_page_blocking_review" not in verification_flags:
                        verification_flags.append("report_marks_page_blocking_review")
                elif (
                    page_number in visual_review_pages
                    and extraction_verification.get("severity") == "no_threshold_alert"
                ):
                    extraction_verification["severity"] = "visual_review"
                    if "report_marks_page_visual_review" not in verification_flags:
                        verification_flags.append("report_marks_page_visual_review")
                extraction_verification["flags"] = verification_flags
            elif extraction_verification is not None and not isinstance(extraction_verification, dict):
                extraction_verification = {
                    "backend": "unknown",
                    "status": "verification_metadata_invalid",
                    "severity": "blocking_review",
                    "flags": ["page_verification_metadata_invalid"],
                }
            reference_render = page_record.get("pymupdf_reference_render")
            reference_render_path = (
                self._safe_file(str(reference_render), extraction_dir)
                if reference_render else None
            )
            if start < 0 or end <= start or end > len(page_text):
                raise ReviewError(f"Chunk {chunk_id} has invalid source character offsets.")
            source_slice = page_text[start:end]
            if _collapsed(source_slice) != _collapsed(text):
                raise ReviewError(f"Chunk {chunk_id} does not match its source page character offsets.")

            embedding_text = chunk.get("embedding_text")
            if embedding_text is not None:
                if chunk.get("table_context_format") == "column_labelled_cells_v2":
                    _validate_column_labelled_table_context(
                        chunk, page_text, start, end, target_tokens, model_max
                    )
                else:
                    prefix = str(chunk.get("embedding_context_prefix") or "")
                    header_start = int(chunk.get("table_header_start_char_on_page", -1))
                    header_end = int(chunk.get("table_header_end_char_on_page", -1))
                    header_text = str(chunk.get("table_header_text") or "")
                    if (chunk.get("structure_type") != "table" or not prefix
                            or header_start < 0 or header_end <= header_start
                            or header_end > len(page_text)):
                        raise ReviewError(f"Chunk {chunk_id} has incomplete table embedding-context provenance.")
                    if _collapsed(page_text[header_start:header_end]) != _collapsed(header_text):
                        raise ReviewError(f"Chunk {chunk_id} table header does not match its source-page offsets.")
                    if _collapsed(prefix) != _collapsed(header_text):
                        raise ReviewError(f"Chunk {chunk_id} embedding prefix differs from its source table header.")
                    expected_embedding_text = f"{prefix}\n{text}"
                    if _collapsed(expected_embedding_text) != _collapsed(str(embedding_text)):
                        raise ReviewError(f"Chunk {chunk_id} embedding text is not the recorded table header plus source text.")
                    embedding_tokens = int(chunk.get("embedding_token_count_exact", 0))
                    if embedding_tokens < 1 or embedding_tokens > target_tokens or embedding_tokens > model_max:
                        raise ReviewError(f"Chunk {chunk_id} embedding context violates its recorded token limit.")
            elif chunk.get("embedding_context_prefix"):
                raise ReviewError(f"Chunk {chunk_id} has a table embedding prefix without embedding text.")

            excerpt_start = max(0, start - 360)
            excerpt_end = min(len(page_text), end + 360)
            prepared_with_context.append({
                "chunk": chunk,
                "source_page_excerpt": page_text[excerpt_start:excerpt_end],
                "source_page_excerpt_start_char": excerpt_start,
                "source_page_text_length": len(page_text),
                "extraction_verification": extraction_verification,
                "pymupdf_reference_render": (
                    str(reference_render_path) if reference_render_path else None
                ),
            })

        with self._connection() as connection:
            decision_rows = connection.execute(
                """SELECT d.* FROM document_chunk_review_decisions d
                   JOIN (SELECT chunk_id, MAX(decision_seq) AS latest_seq
                         FROM document_chunk_review_decisions
                         WHERE workspace_id = ? AND preparation_run_id = ?
                         GROUP BY chunk_id) latest
                   ON d.decision_seq = latest.latest_seq
                   ORDER BY d.decision_seq""",
                (self.workspace_id, preparation_run_id),
            ).fetchall()
            snapshot_rows = connection.execute(
                "SELECT * FROM document_chunk_review_snapshots WHERE workspace_id = ? AND preparation_run_id = ? ORDER BY completed_at_utc DESC",
                (self.workspace_id, preparation_run_id),
            ).fetchall()
        decisions = {row["chunk_id"]: dict(row) for row in decision_rows}
        valid_ids = {item["chunk"]["chunk_id"] for item in prepared_with_context}
        unknown_decisions = set(decisions) - valid_ids
        if unknown_decisions:
            raise ReviewError("Review registry contains decisions for chunks absent from the preparation output.")
        latest_snapshot = dict(snapshot_rows[0]) if snapshot_rows else None
        counts = {"approved": 0, "quarantined": 0, "pending": 0}
        items: list[dict[str, Any]] = []
        for item in prepared_with_context:
            chunk = item["chunk"]
            decision = decisions.get(chunk["chunk_id"])
            current = decision["decision"] if decision else "pending"
            counts[current] += 1
            items.append({
                **item,
                "current_decision": current,
                "current_review": decision,
            })
        return {
            "preparation": prep,
            "document": doc,
            "report": report,
            "metadata": metadata,
            "manifest": manifest,
            "preparation_quarantined": preparation_quarantined,
            "items": items,
            "counts": counts,
            "latest_snapshot": latest_snapshot,
        }

    def get_review_bundle(self, preparation_run_id: str) -> dict[str, Any]:
        return self._load_bundle(preparation_run_id)

    def record_decision(
        self,
        preparation_run_id: str,
        chunk_id: str,
        decision: str,
        *,
        reason_code: str | None = None,
        notes: str = "",
        reviewer: str = "local_user",
    ) -> dict[str, Any]:
        decision = str(decision).strip().casefold()
        if decision not in ALLOWED_DECISIONS:
            raise ValueError(f"decision must be one of {sorted(ALLOWED_DECISIONS)}")
        bundle = self._load_bundle(preparation_run_id)
        item = next((x for x in bundle["items"] if x["chunk"]["chunk_id"] == chunk_id), None)
        if item is None:
            raise KeyError(f"Chunk not found in preparation run: {chunk_id}")
        if decision == "quarantined":
            if reason_code not in ALLOWED_QUARANTINE_REASONS:
                raise ValueError("A valid quarantine reason_code is required.")
            if reason_code == "other" and not str(notes).strip():
                raise ValueError("Add a note when quarantine reason is 'other'.")
        else:
            reason_code = None
        reviewer = str(reviewer).strip() or "local_user"
        notes = str(notes or "").strip()[:2000]
        decided_at = _utc_now()
        decision_id = uuid.uuid4().hex
        with self._connection() as connection:
            connection.execute(
                """INSERT INTO document_chunk_review_decisions (
                    decision_id, workspace_id, document_id, preparation_run_id,
                    chunk_id, decision, reason_code, notes, reviewer, decided_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    decision_id, self.workspace_id, bundle["preparation"]["document_id"],
                    preparation_run_id, chunk_id, decision, reason_code, notes,
                    reviewer, decided_at,
                ),
            )
            # Any new decision after finalization invalidates the previous snapshot.
            connection.execute(
                "UPDATE document_chunk_review_snapshots SET status = 'superseded' "
                "WHERE workspace_id = ? AND preparation_run_id = ? AND status = 'completed'",
                (self.workspace_id, preparation_run_id),
            )
            connection.execute(
                """INSERT INTO document_events
                   (document_id, workspace_id, event_type, event_at_utc, details_json)
                   VALUES (?, ?, ?, ?, ?)""",
                (
                    bundle["preparation"]["document_id"], self.workspace_id,
                    "prepared_chunk_review_decision_recorded", decided_at,
                    json.dumps({
                        "preparation_run_id": preparation_run_id,
                        "chunk_id": chunk_id,
                        "decision": decision,
                        "reason_code": reason_code,
                        "decision_id": decision_id,
                    }, ensure_ascii=False, sort_keys=True),
                ),
            )
        return self._load_bundle(preparation_run_id)

    def record_decisions_bulk(
        self,
        preparation_run_id: str,
        decisions: list[dict[str, Any]],
        *,
        reviewer: str = "local_user",
    ) -> dict[str, Any]:
        """Append a batch of decisions after validating the preparation once."""
        if not decisions:
            return self._load_bundle(preparation_run_id)
        bundle = self._load_bundle(preparation_run_id)
        valid_ids = {item["chunk"]["chunk_id"] for item in bundle["items"]}
        reviewer = str(reviewer).strip() or "local_user"
        events = []
        seen: set[str] = set()
        decided_at = _utc_now()
        for item in decisions:
            chunk_id = str(item.get("chunk_id") or "")
            decision = str(item.get("decision") or "").strip().casefold()
            reason_code = item.get("reason_code")
            notes = str(item.get("notes") or "").strip()[:2000]
            if not chunk_id or chunk_id not in valid_ids or chunk_id in seen:
                raise ReviewError("Bulk review decisions contain a missing, unknown or duplicate chunk ID.")
            if decision not in ALLOWED_DECISIONS:
                raise ValueError(f"decision must be one of {sorted(ALLOWED_DECISIONS)}")
            if decision == "quarantined":
                if reason_code not in ALLOWED_QUARANTINE_REASONS:
                    raise ValueError("A valid quarantine reason_code is required.")
                if reason_code == "other" and not notes:
                    raise ValueError("Add a note when quarantine reason is 'other'.")
            else:
                reason_code = None
            seen.add(chunk_id)
            events.append({
                "decision_id": uuid.uuid4().hex,
                "workspace_id": self.workspace_id,
                "document_id": bundle["preparation"]["document_id"],
                "preparation_run_id": preparation_run_id,
                "chunk_id": chunk_id,
                "decision": decision,
                "reason_code": reason_code,
                "notes": notes,
                "reviewer": reviewer,
                "decided_at_utc": decided_at,
            })

        with self._connection() as connection:
            connection.executemany(
                """INSERT INTO document_chunk_review_decisions (
                    decision_id, workspace_id, document_id, preparation_run_id,
                    chunk_id, decision, reason_code, notes, reviewer, decided_at_utc
                ) VALUES (
                    :decision_id, :workspace_id, :document_id, :preparation_run_id,
                    :chunk_id, :decision, :reason_code, :notes, :reviewer, :decided_at_utc
                )""",
                events,
            )
            connection.execute(
                "UPDATE document_chunk_review_snapshots SET status = 'superseded' "
                "WHERE workspace_id = ? AND preparation_run_id = ? AND status = 'completed'",
                (self.workspace_id, preparation_run_id),
            )
            connection.executemany(
                """INSERT INTO document_events
                   (document_id, workspace_id, event_type, event_at_utc, details_json)
                   VALUES (?, ?, ?, ?, ?)""",
                [
                    (
                        event["document_id"], self.workspace_id,
                        "prepared_chunk_review_decision_recorded", decided_at,
                        json.dumps({
                            "preparation_run_id": preparation_run_id,
                            "chunk_id": event["chunk_id"],
                            "decision": event["decision"],
                            "reason_code": event["reason_code"],
                            "decision_id": event["decision_id"],
                            "reviewer": reviewer,
                        }, ensure_ascii=False, sort_keys=True),
                    )
                    for event in events
                ],
            )
        return self._load_bundle(preparation_run_id)

    def list_snapshots(self, preparation_run_id: str) -> list[dict[str, Any]]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM document_chunk_review_snapshots WHERE workspace_id = ? AND preparation_run_id = ? ORDER BY completed_at_utc DESC",
                (self.workspace_id, preparation_run_id),
            ).fetchall()
        return [dict(row) for row in rows]

    def finalize_review(
        self,
        preparation_run_id: str,
        *,
        review_mode: str = "human",
        policy_id: str | None = None,
        decision_metadata_by_chunk_id: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Create an immutable review snapshot.

        ``review_mode='human'`` preserves the original M1.3.1 behaviour.
        ``review_mode='automatic'`` records deterministic policy decisions as
        automatic_review metadata and never labels them as human approval.
        """
        if review_mode not in {"human", "automatic"}:
            raise ValueError("review_mode must be 'human' or 'automatic'.")
        if review_mode == "automatic" and not policy_id:
            raise ValueError("policy_id is required for automatic review snapshots.")
        bundle = self._load_bundle(preparation_run_id)
        annotations = decision_metadata_by_chunk_id or {}
        if annotations and review_mode != "automatic":
            raise ValueError("Additional decision metadata is supported only for automatic review.")
        valid_chunk_ids = {item["chunk"]["chunk_id"] for item in bundle["items"]}
        if set(annotations) - valid_chunk_ids:
            raise ReviewError("Decision metadata references chunks absent from the preparation output.")
        if any(not isinstance(value, dict) or set(value) - {"quality_assessment"} for value in annotations.values()):
            raise ValueError("Additional decision metadata must use only the quality_assessment namespace.")
        counts = bundle["counts"]
        if counts["pending"]:
            raise ReviewError(
                f"Cannot finalize while {counts['pending']} chunk(s) remain pending review."
            )
        if counts["approved"] + counts["quarantined"] != len(bundle["items"]):
            raise ReviewError("Review decision totals do not equal the prepared candidate count.")

        decision_lookup = {
            item["chunk"]["chunk_id"]: item["current_review"] for item in bundle["items"]
        }
        approved: list[dict[str, Any]] = []
        quarantined: list[dict[str, Any]] = []
        for item in bundle["items"]:
            chunk = dict(item["chunk"])
            decision = decision_lookup[chunk["chunk_id"]]
            decision_metadata = {
                "decision": decision["decision"],
                "reason_code": decision["reason_code"],
                "notes": decision["notes"],
                "reviewer": decision["reviewer"],
                "decided_at_utc": decision["decided_at_utc"],
                "decision_id": decision["decision_id"],
            }
            if review_mode == "automatic":
                decision_metadata["policy_id"] = policy_id
                decision_metadata.update(annotations.get(chunk["chunk_id"], {}))
                chunk["automatic_review"] = decision_metadata
            else:
                chunk["human_review"] = decision_metadata
            if decision["decision"] == "approved":
                approved.append(chunk)
            elif decision["decision"] == "quarantined":
                if review_mode == "automatic":
                    chunk["automatic_quarantine_reason"] = decision["reason_code"]
                else:
                    chunk["human_quarantine_reason"] = decision["reason_code"]
                quarantined.append(chunk)
            else:
                raise ReviewError("Unexpected pending decision encountered during finalization.")

        review_run_id = "review_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + "_" + uuid.uuid4().hex[:8]
        output_dir = self.reviews_root / bundle["preparation"]["document_id"] / review_run_id
        output_dir.mkdir(parents=True, exist_ok=False)
        approved_path = output_dir / "approved_chunks.jsonl"
        quarantined_path = output_dir / "quarantined_chunks.jsonl"
        history_path = output_dir / "review_decisions.jsonl"
        preparation_quarantined_path = output_dir / "preparation_quarantined_chunks.jsonl"
        manifest_path = output_dir / "review_manifest.json"

        with self._connection() as connection:
            history_rows = connection.execute(
                """SELECT decision_seq, decision_id, chunk_id, decision, reason_code,
                          notes, reviewer, decided_at_utc
                   FROM document_chunk_review_decisions
                   WHERE workspace_id = ? AND preparation_run_id = ?
                   ORDER BY decision_seq""",
                (self.workspace_id, preparation_run_id),
            ).fetchall()
        history = [dict(row) for row in history_rows]
        _write_jsonl(approved_path, approved)
        _write_jsonl(quarantined_path, quarantined)
        _write_jsonl(history_path, history)
        _write_jsonl(preparation_quarantined_path, bundle["preparation_quarantined"])
        completed_at = _utc_now()
        manifest = {
            "schema_version": "1.0",
            "review_run_id": review_run_id,
            "workspace_id": self.workspace_id,
            "document_id": bundle["preparation"]["document_id"],
            "document_title": bundle["metadata"].get("document_title"),
            "source_filename": bundle["metadata"].get("source_filename"),
            "source_sha256": bundle["preparation"]["source_sha256"],
            "preparation_run_id": preparation_run_id,
            "extraction_run_id": bundle["preparation"]["extraction_run_id"],
            "status": "completed",
            "review_mode": review_mode,
            "review_complete": True,
            "human_review_complete": review_mode == "human",
            "automatic_review_complete": review_mode == "automatic",
            "automatic_review_policy_id": policy_id if review_mode == "automatic" else None,
            "prepared_candidate_count": len(bundle["items"]),
            "approved_chunk_count": len(approved),
            "quarantined_chunk_count": len(quarantined),
            "preparation_stage_quarantined_chunk_count": len(bundle["preparation_quarantined"]),
            "pending_chunk_count": 0,
            "approved_chunks_are_only_embedding_eligible_records": True,
            "started_or_finalized_at_utc": completed_at,
            "outputs": {
                "approved_chunks_jsonl": approved_path.relative_to(self.project_root).as_posix(),
                "quarantined_chunks_jsonl": quarantined_path.relative_to(self.project_root).as_posix(),
                "review_decisions_jsonl": history_path.relative_to(self.project_root).as_posix(),
                "preparation_quarantined_chunks_jsonl": preparation_quarantined_path.relative_to(self.project_root).as_posix(),
            },
            "limitations": (
                [
                    "Automatic approval is based only on deterministic quality-policy rules; it is not human review or proof of scientific correctness.",
                    "Ambiguous or suspicious chunks are quarantined rather than sent for semantic judgement.",
                    "Original PDF, extraction outputs and preparation outputs were not modified.",
                    "No embeddings were created and no BM25 or Qdrant index was modified during review finalization.",
                ]
                if review_mode == "automatic"
                else [
                    "Human approval is a content-review decision, not proof of scientific correctness.",
                    "Original PDF, extraction outputs and preparation outputs were not modified.",
                    "No embeddings were created and no BM25 or Qdrant index was modified.",
                ]
            ),
        }
        _write_json(manifest_path, manifest)
        output_relpath = output_dir.relative_to(self.project_root).as_posix()
        with self._connection() as connection:
            connection.execute(
                "UPDATE document_chunk_review_snapshots SET status = 'superseded' "
                "WHERE workspace_id = ? AND preparation_run_id = ? AND status = 'completed'",
                (self.workspace_id, preparation_run_id),
            )
            connection.execute(
                """INSERT INTO document_chunk_review_snapshots (
                    review_run_id, workspace_id, document_id, preparation_run_id,
                    source_sha256, status, output_relpath, approved_chunk_count,
                    quarantined_chunk_count, completed_at_utc
                ) VALUES (?, ?, ?, ?, ?, 'completed', ?, ?, ?, ?)""",
                (
                    review_run_id, self.workspace_id, bundle["preparation"]["document_id"],
                    preparation_run_id, bundle["preparation"]["source_sha256"],
                    output_relpath, len(approved), len(quarantined), completed_at,
                ),
            )
            connection.execute(
                """INSERT INTO document_events
                   (document_id, workspace_id, event_type, event_at_utc, details_json)
                   VALUES (?, ?, ?, ?, ?)""",
                (
                    bundle["preparation"]["document_id"], self.workspace_id,
                    "prepared_chunk_review_finalized", completed_at,
                    json.dumps({
                        "review_run_id": review_run_id,
                        "preparation_run_id": preparation_run_id,
                        "review_mode": review_mode,
                        "policy_id": policy_id if review_mode == "automatic" else None,
                        "approved_chunk_count": len(approved),
                        "quarantined_chunk_count": len(quarantined),
                        "output_relpath": output_relpath,
                    }, ensure_ascii=False, sort_keys=True),
                ),
            )
        return {
            "review_run_id": review_run_id,
            "status": "completed",
            "output_relpath": output_relpath,
            "approved_chunk_count": len(approved),
            "quarantined_chunk_count": len(quarantined),
            "review_mode": review_mode,
            "manifest": manifest,
        }
