"""Deterministic, versioned quality checks for prepared legal chunks."""
from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from evidencepilot.document_review import DocumentChunkReviewService

POLICY_ID = "evidencepilot_legal_chunk_quality"
POLICY_VERSION = "1.2.0"
MIN_SHORT_TOKENS = 20
MIN_OCR_CONFIDENCE = 0.85
FLAG_MESSAGES = {
    "short_chunk": "Short chunk retained; it may contain an important fact or legal reference.",
    "replacement_character": "Text contains a Unicode replacement character.",
    "control_character": "Text contains an unusual control character.",
    "extraction_blocking_review": (
        "Independent PDF cross-check found a blocking issue on this page. "
        "This chunk was held for review; verify the original page and reference render before relying on it."
    ),
    "extraction_verification_unknown": (
        "Page extraction-verification severity is missing or unrecognized; manual review is required."
    ),
    "low_ocr_confidence": "OCR confidence is below 85%.",
    "ocr_confidence_unavailable": "OCR was used but confidence metadata is unavailable.",
}
QUARANTINE_MESSAGES = {
    "no_readable_content": "The chunk contains no readable letters or numbers.",
    "invalid_token_count": "The chunk has an invalid token count.",
}


class QualityAssessmentError(RuntimeError):
    """Raised when a quality assessment cannot be safely read or written."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise QualityAssessmentError(f"Could not read {path.name}: {exc}") from exc
    if not isinstance(value, dict):
        raise QualityAssessmentError(f"Expected a JSON object in {path.name}.")
    return value


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    try:
        with path.open(encoding="utf-8") as handle:
            for number, line in enumerate(handle, 1):
                if line.strip():
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise QualityAssessmentError(f"Invalid JSONL in {path.name}, line {number}.") from exc
                    if not isinstance(row, dict):
                        raise QualityAssessmentError(f"Expected an object in {path.name}, line {number}.")
                    rows.append(row)
    except OSError as exc:
        raise QualityAssessmentError(f"Could not read {path.name}: {exc}") from exc
    return rows


def _write(path: Path, rows: list[dict[str, Any]] | dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    if path.suffix == ".jsonl":
        with temporary.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
    else:
        temporary.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


class LegalChunkQualityService:
    """Assess chunks once per policy version; preserve each run and reviewer event."""

    def __init__(self, project_root: str | Path, workspace_id: str, *, review_service=None):
        self.project_root = Path(project_root).expanduser().resolve()
        self.workspace_id = workspace_id
        self.review_service = review_service or DocumentChunkReviewService(
            self.project_root, workspace_id=workspace_id
        )
        self.quality_root = self.review_service.workspace_root / "quality_assessments"

    @staticmethod
    def assess_chunk(
        chunk: dict[str, Any],
        extraction_verification: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        text = str(chunk.get("text") or "")
        try:
            tokens = int(chunk.get("token_count_exact", 0))
        except (TypeError, ValueError):
            tokens = 0

        flags, quarantine, extraction_warnings = [], [], []
        add_flag = lambda code: flags.append({"code": code, "message": FLAG_MESSAGES[code]})
        add_quarantine = lambda code: quarantine.append({"code": code, "message": QUARANTINE_MESSAGES[code]})

        if extraction_verification is not None:
            if not isinstance(extraction_verification, dict):
                add_flag("extraction_verification_unknown")
                extraction_verification = {
                    "severity": "unknown",
                    "flags": ["invalid_verification_metadata"],
                }
            else:
                severity = str(extraction_verification.get("severity") or "").casefold()
                if severity == "blocking_review":
                    add_flag("extraction_blocking_review")
                elif severity == "visual_review":
                    raw_flags = extraction_verification.get("flags", [])
                    details = (
                        ", ".join(str(value) for value in raw_flags)
                        if isinstance(raw_flags, list) else "verification flags unavailable"
                    )
                    extraction_warnings.append(
                        "Independent PDF cross-check recommends visual inspection of this page"
                        + (f" ({details})" if details else "")
                        + ". This advisory does not block indexing by itself."
                    )
                elif severity != "no_threshold_alert":
                    add_flag("extraction_verification_unknown")

        if not text.strip() or not any(char.isalnum() for char in text):
            add_quarantine("no_readable_content")
        if tokens < 1:
            add_quarantine("invalid_token_count")
        elif chunk.get("short_chunk_warning") or tokens < MIN_SHORT_TOKENS:
            add_flag("short_chunk")
        if "\ufffd" in text:
            add_flag("replacement_character")
        if any(ord(char) < 32 and char not in "\n\r\t" for char in text):
            add_flag("control_character")

        if chunk.get("ocr_used"):
            confidence = chunk.get("ocr_confidence")
            try:
                confidence = float(confidence) if confidence is not None else None
            except (TypeError, ValueError):
                confidence = None
            if confidence is not None and 1 < confidence <= 100:
                confidence /= 100
            if confidence is None:
                add_flag("ocr_confidence_unavailable")
            elif not 0 <= confidence <= 1 or confidence < MIN_OCR_CONFIDENCE:
                add_flag("low_ocr_confidence")

        status = "quarantined" if quarantine else "flagged" if flags else "auto_cleared"
        warning_parts = [row["message"] for row in flags] + extraction_warnings
        return {
            "status": status,
            "flags": flags,
            "extraction_warnings": extraction_warnings,
            "extraction_verification": extraction_verification,
            "quarantine_reasons": quarantine,
            "indexing_eligible_by_default": status == "auto_cleared",
            "search_warning": (
                "Quality warning: " + " ".join(warning_parts)
                if warning_parts else None
            ),
        }

    def list_assessments(self, document_id: str, preparation_run_id: str) -> list[dict[str, Any]]:
        folder = self.quality_root / document_id / preparation_run_id
        manifests = [_read_json(path) for path in folder.glob("*/assessment_manifest.json")] if folder.is_dir() else []
        return sorted(manifests, key=lambda row: row.get("created_at_utc", ""), reverse=True)

    def assess_preparation(self, preparation_run_id: str, *, reevaluate: bool = False) -> dict[str, Any]:
        source = self.review_service.get_review_bundle(preparation_run_id)
        document = source["document"]
        previous = self.list_assessments(document["document_id"], preparation_run_id)
        if previous and not reevaluate:
            latest = previous[0]
            if latest.get("policy_id") == POLICY_ID and latest.get("policy_version") == POLICY_VERSION and latest.get("source_sha256") == document["source_sha256"]:
                return latest

        created = _now()
        run_id = "quality_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + "_" + uuid.uuid4().hex[:8]
        output = self.quality_root / document["document_id"] / preparation_run_id / run_id
        output.mkdir(parents=True, exist_ok=False)
        assessments, indexable, review_required, quarantined = [], [], [], []
        for item in source["items"]:
            chunk = dict(item["chunk"])
            assessment = {
                "chunk_id": chunk["chunk_id"],
                "document_id": document["document_id"],
                "source_sha256": document["source_sha256"],
                "preparation_run_id": preparation_run_id,
                "quality_run_id": run_id,
                "policy_id": POLICY_ID,
                "policy_version": POLICY_VERSION,
                "assessed_at_utc": created,
                "pymupdf_reference_render": item.get("pymupdf_reference_render"),
                **self.assess_chunk(chunk, item.get("extraction_verification")),
            }
            assessments.append(assessment)
            chunk["quality_assessment"] = assessment
            if assessment["status"] == "auto_cleared":
                indexable.append(chunk)
            elif assessment["status"] == "flagged":
                review_required.append(chunk)
            else:
                quarantined.append(chunk)

        counts = {status: sum(row["status"] == status for row in assessments)
                  for status in ("auto_cleared", "flagged", "quarantined")}
        outputs = {
            "assessments": "chunk_assessments.jsonl",
            "indexable": "indexable_chunks.jsonl",
            "review_required": "review_required_chunks.jsonl",
            "quarantined": "quarantined_chunks.jsonl",
            "overrides": "human_overrides.jsonl",
        }
        for key, rows in (
            ("assessments", assessments),
            ("indexable", indexable),
            ("review_required", review_required),
            ("quarantined", quarantined),
            ("overrides", []),
        ):
            _write(output / outputs[key], rows)
        manifest = {
            "schema_version": "1.0", "quality_run_id": run_id,
            "workspace_id": self.workspace_id, "document_id": document["document_id"],
            "source_sha256": document["source_sha256"], "preparation_run_id": preparation_run_id,
            "policy_id": POLICY_ID, "policy_version": POLICY_VERSION, "created_at_utc": created,
            "status": "completed", "chunk_count": len(assessments), "counts": counts,
            "preparation_stage_quarantined_chunk_count": len(source["preparation_quarantined"]),
            "policy_config": {
                "minimum_short_chunk_tokens": MIN_SHORT_TOKENS,
                "minimum_ocr_confidence": MIN_OCR_CONFIDENCE,
                "extraction_verification": {
                    "blocking_severity": "blocking_review",
                    "advisory_severity": "visual_review",
                    "unknown_severity_requires_review": True,
                },
            },
            "auto_cleared_chunks_indexable_by_default": True,
            "flagged_chunks_searchable_by_default": False,
            "quarantined_chunks_searchable_by_default": False,
            "human_review_scope": "flagged_chunks_only",
            "previous_quality_run_id": previous[0]["quality_run_id"] if previous else None,
            "outputs": outputs,
            "limitations": [
                "Rules are deterministic structural checks, not legal reasoning or proof of content accuracy.",
                "Chunks on pages with blocking extraction-verification findings are flagged and held out until a reviewer explicitly keeps them searchable.",
                "Visual-review extraction findings are attached as non-blocking warnings.",
                "Missing or unrecognized page-verification severity is treated as requiring review.",
                "Auto-cleared chunks are eligible by policy; this is not human approval.",
                "A new assessment creates a new snapshot; previous runs and overrides are preserved.",
            ],
        }
        _write(output / "assessment_manifest.json", manifest)
        return manifest

    def _run(self, quality_run_id: str) -> tuple[Path, dict[str, Any]]:
        if not re.fullmatch(r"quality_[A-Za-z0-9_]+", quality_run_id):
            raise KeyError(f"Invalid quality run ID: {quality_run_id}")
        matches = list(self.quality_root.glob(f"*/*/{quality_run_id}/assessment_manifest.json"))
        if len(matches) != 1:
            raise KeyError(f"Quality run not found: {quality_run_id}")
        path = matches[0].resolve()
        if not path.is_relative_to(self.quality_root.resolve()):
            raise QualityAssessmentError("Quality run path escapes the workspace.")
        return path.parent, _read_json(path)

    def get_assessment_bundle(self, quality_run_id: str) -> dict[str, Any]:
        folder, manifest = self._run(quality_run_id)
        if manifest.get("workspace_id") != self.workspace_id or manifest.get("quality_run_id") != quality_run_id:
            raise QualityAssessmentError("Quality run identity does not match this workspace.")
        names = {
            "assessments": "chunk_assessments.jsonl",
            "indexable": "indexable_chunks.jsonl",
            "quarantined": "quarantined_chunks.jsonl",
            "overrides": "human_overrides.jsonl",
        }
        paths = {key: (folder / name).resolve() for key, name in names.items()}
        outputs = manifest.get("outputs")
        if not isinstance(outputs, dict):
            raise QualityAssessmentError("Quality output manifest is invalid.")
        review_required_name = outputs.get("review_required")
        if review_required_name is not None:
            if not isinstance(review_required_name, str) or not review_required_name.strip():
                raise QualityAssessmentError("Review-required output path is invalid.")
            paths["review_required"] = (folder / review_required_name).resolve()
        if any(not path.is_relative_to(folder.resolve()) or not path.is_file() for path in paths.values()):
            raise QualityAssessmentError("A quality output is missing or outside its run folder.")
        assessments, indexable, quarantined, overrides = (
            _read_jsonl(paths[key]) for key in names
        )
        review_required = (
            _read_jsonl(paths["review_required"]) if "review_required" in paths else []
        )
        ids = [row.get("chunk_id") for row in indexable + review_required + quarantined]
        by_id = {row["chunk_id"]: row for row in assessments}
        if (len(assessments) != manifest["chunk_count"] or len(by_id) != len(assessments)
                or len(ids) != len(set(ids)) or set(ids) != set(by_id)):
            raise QualityAssessmentError("Quality outputs do not cover every assessed chunk exactly once.")
        indexable_ids = {row["chunk_id"] for row in indexable}
        review_required_ids = {row["chunk_id"] for row in review_required}
        quarantined_ids = {row["chunk_id"] for row in quarantined}
        if (
            any(not by_id[item]["indexing_eligible_by_default"] for item in indexable_ids)
            or any(
                by_id[item]["status"] != "flagged"
                or by_id[item]["indexing_eligible_by_default"]
                for item in review_required_ids
            )
            or any(
                by_id[item]["status"] != "quarantined"
                or by_id[item]["indexing_eligible_by_default"]
                for item in quarantined_ids
            )
        ):
            raise QualityAssessmentError("Quality output records do not match their assessment category.")

        latest_overrides = {}
        for event in overrides:
            if (event.get("workspace_id") != self.workspace_id or event.get("quality_run_id") != quality_run_id
                    or event.get("decision") not in {"keep_searchable", "quarantine"}):
                raise QualityAssessmentError("Invalid human override metadata.")
            latest_overrides[event["chunk_id"]] = event

        for chunk_id, event in latest_overrides.items():
            if chunk_id not in by_id or by_id[chunk_id]["status"] != "flagged":
                raise QualityAssessmentError("Human overrides must target flagged chunks in this quality run.")
        source = self.review_service.get_review_bundle(manifest["preparation_run_id"])
        if (source["document"]["document_id"] != manifest["document_id"]
                or source["document"]["source_sha256"] != manifest["source_sha256"]):
            raise QualityAssessmentError("Original document identity/hash changed since assessment.")
        source_by_id = {item["chunk"]["chunk_id"]: item for item in source["items"]}
        if set(by_id) != set(source_by_id) or set(latest_overrides) - set(by_id):
            raise QualityAssessmentError("Assessment or override chunk IDs do not match the prepared source.")

        items = []
        for chunk in indexable + review_required + quarantined:
            chunk_id = chunk["chunk_id"]
            assessment, override = by_id[chunk_id], latest_overrides.get(chunk_id)
            if (chunk.get("source_sha256") != manifest["source_sha256"]
                    or chunk.get("quality_assessment") != assessment):
                raise QualityAssessmentError(f"Chunk {chunk_id} quality/provenance mismatch.")
            items.append({
                "chunk": chunk, "assessment": assessment,
                "source_page_excerpt": source_by_id[chunk_id]["source_page_excerpt"],
                "extraction_verification": assessment.get("extraction_verification"),
                "pymupdf_reference_render": source_by_id[chunk_id].get("pymupdf_reference_render"),
                "human_override": override,
                "effective_indexing_eligible": (
                    override["decision"] == "keep_searchable" if override else assessment["indexing_eligible_by_default"]
                ),
            })
        return {"manifest": manifest, "assessments": assessments, "items": items,
                "overrides": overrides, "counts": manifest["counts"]}

    def record_human_decision(self, quality_run_id: str, chunk_id: str, decision: str,
                              *, notes: str = "", reviewer: str = "local_user") -> dict[str, Any]:
        if decision not in {"keep_searchable", "quarantine"}:
            raise ValueError("decision must be 'keep_searchable' or 'quarantine'.")
        bundle = self.get_assessment_bundle(quality_run_id)
        item = next((row for row in bundle["items"] if row["chunk"]["chunk_id"] == chunk_id), None)
        if item is None or item["assessment"]["status"] != "flagged":
            raise ValueError("Human review decisions are available only for flagged chunks.")
        event = {
            "event_id": uuid.uuid4().hex, "workspace_id": self.workspace_id,
            "document_id": bundle["manifest"]["document_id"],
            "source_sha256": bundle["manifest"]["source_sha256"],
            "preparation_run_id": bundle["manifest"]["preparation_run_id"],
            "quality_run_id": quality_run_id, "chunk_id": chunk_id, "decision": decision,
            "notes": str(notes or "").strip()[:2000],
            "reviewer": str(reviewer or "local_user").strip()[:120], "decided_at_utc": _now(),
        }
        folder, _ = self._run(quality_run_id)
        with (folder / "human_overrides.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")
            handle.flush()
        return self.get_assessment_bundle(quality_run_id)

    def get_indexable_chunks(self, quality_run_id: str) -> list[dict[str, Any]]:
        return [
            {**item["chunk"], "effective_indexing_eligible": True,
             "human_quality_override": item["human_override"]}
            for item in self.get_assessment_bundle(quality_run_id)["items"]
            if item["effective_indexing_eligible"]
        ]
