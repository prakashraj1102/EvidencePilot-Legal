"""Matter-scoped indexing from immutable legal quality assessments."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from evidencepilot.document_indexing import DocumentIndexingService
from evidencepilot.document_review import DocumentChunkReviewService
from evidencepilot.legal_chunk_quality import LegalChunkQualityService

LEGAL_QDRANT_PATH = Path("data/qdrant_evidencepilot_legal")
LEGAL_QDRANT_COLLECTION = "evidencepilot_legal_v1"
LEGAL_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
BRIDGE_REVIEWER = "legal_quality_bridge"
QUARANTINE_REASON_MAP = {
    "no_readable_content": "extraction_artifact_or_corrupted_text",
    "invalid_token_count": "extraction_artifact_or_corrupted_text",
    "low_ocr_confidence": "extraction_artifact_or_corrupted_text",
    "ocr_confidence_unavailable": "extraction_artifact_or_corrupted_text",
}


class LegalIndexingError(RuntimeError):
    """Raised when legal quality output cannot safely be indexed."""


def _canonical_hash(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _timestamp(value: str) -> datetime:
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("Index timestamps must include a timezone.")
    return parsed.astimezone(timezone.utc)


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


class LegalDocumentIndexingService:
    """Bridge quality-assessed legal chunks into the existing validated indexer.

    Auto-cleared chunks and flagged chunks explicitly kept searchable are represented
    by an automatic review snapshot. Unresolved flagged chunks are held out; the existing
    DocumentIndexingService then handles validation, embeddings, Qdrant and BM25 writes.
    """

    def __init__(
        self,
        project_root: str | Path,
        workspace_id: str,
        *,
        quality_service: LegalChunkQualityService | None = None,
        review_service: DocumentChunkReviewService | None = None,
        indexer: DocumentIndexingService | None = None,
        model_name: str = LEGAL_EMBEDDING_MODEL,
        qdrant_path: str | Path = LEGAL_QDRANT_PATH,
        collection_name: str = LEGAL_QDRANT_COLLECTION,
        device: str = "auto",
        model_loader=None,
        qdrant_client_factory=None,
        qdrant_models=None,
    ) -> None:
        self.project_root = Path(project_root).expanduser().resolve()
        self.workspace_id = workspace_id
        if quality_service is None:
            self.review_service = review_service or DocumentChunkReviewService(
                self.project_root, workspace_id=workspace_id
            )
            self.quality_service = LegalChunkQualityService(
                self.project_root, workspace_id, review_service=self.review_service
            )
        else:
            self.quality_service = quality_service
            self.review_service = review_service or quality_service.review_service
        self.indexer = indexer or DocumentIndexingService(
            self.project_root,
            workspace_id=workspace_id,
            model_name=model_name,
            qdrant_path=qdrant_path,
            collection_name=collection_name,
            device=device,
            model_loader=model_loader,
            qdrant_client_factory=qdrant_client_factory,
            qdrant_models=qdrant_models,
        )
        self.collection_name = collection_name

    @staticmethod
    def _policy_id(manifest: dict[str, Any], overrides: list[dict[str, Any]]) -> str:
        override_state = [
            {
                "event_id": event.get("event_id"),
                "chunk_id": event.get("chunk_id"),
                "decision": event.get("decision"),
                "notes": event.get("notes", ""),
            }
            for event in overrides
        ]
        fingerprint = _canonical_hash(override_state)[:12]
        return ":".join((
            str(manifest["policy_id"]),
            str(manifest["policy_version"]),
            str(manifest["quality_run_id"]),
            fingerprint,
        ))

    def _existing_review_run(self, preparation_run_id: str, policy_id: str) -> str | None:
        for snapshot in self.review_service.list_snapshots(preparation_run_id):
            if snapshot.get("status") != "completed":
                continue
            folder = (self.project_root / snapshot["output_relpath"]).resolve()
            allowed_root = self.review_service.reviews_root.resolve()
            manifest_path = (folder / "review_manifest.json").resolve()
            if not folder.is_relative_to(allowed_root) or not manifest_path.is_file():
                raise LegalIndexingError("An existing review snapshot has an invalid output path.")
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            if data.get("automatic_review_policy_id") == policy_id:
                if data.get("workspace_id") != self.workspace_id:
                    raise LegalIndexingError("Existing automatic review snapshot has the wrong workspace.")
                return str(snapshot["review_run_id"])
        return None

    @staticmethod
    def _decision(item: dict[str, Any]) -> tuple[str, str | None, str]:
        assessment = item["assessment"]
        override = item.get("human_override")
        eligible = bool(item["effective_indexing_eligible"])
        status = assessment["status"]

        if eligible:
            decision = "approved"
            reason = None
            notes = f"Quality assessment {assessment['quality_run_id']}: {status}; eligible for indexing."
        elif override and override.get("decision") == "quarantine":
            decision = "quarantined"
            reason = "other"
            reviewer_note = str(override.get("notes") or "No additional reviewer note.").strip()
            notes = f"Reviewer quarantine of flagged chunk: {reviewer_note}"
        elif status == "flagged" and not override:
            decision = "quarantined"
            reason = "other"
            flags = "; ".join(row.get("message", "") for row in assessment.get("flags", []))
            notes = (
                "Flagged chunk held out of indexing pending explicit human review: "
                f"{flags or 'quality policy'}"
            )
        else:
            decision = "quarantined"
            reasons = assessment.get("quarantine_reasons") or []
            reason_code = reasons[0].get("code") if reasons else None
            reason = QUARANTINE_REASON_MAP.get(reason_code, "extraction_artifact_or_corrupted_text")
            reason_text = "; ".join(row.get("message", "") for row in reasons).strip()
            notes = f"Automatic quality quarantine ({status}): {reason_text or reason_code or 'quality policy'}"

        return decision, reason, notes[:2000]

    @staticmethod
    def _decision_context(item: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]:
        assessment = item["assessment"]
        override = item.get("human_override")
        quality = {
            "quality_run_id": manifest["quality_run_id"],
            "policy_id": manifest["policy_id"],
            "policy_version": manifest["policy_version"],
            "status": assessment["status"],
            "flags": assessment.get("flags", []),
            "quarantine_reasons": assessment.get("quarantine_reasons", []),
            "search_warning": assessment.get("search_warning"),
            "extraction_warnings": assessment.get("extraction_warnings", []),
            "extraction_verification": assessment.get("extraction_verification"),
            "pymupdf_reference_render": assessment.get("pymupdf_reference_render"),
            "indexing_eligible_by_default": assessment["indexing_eligible_by_default"],
            "effective_indexing_eligible": bool(item["effective_indexing_eligible"]),
            "human_override": None,
        }
        if override:
            quality["human_override"] = {
                key: override.get(key)
                for key in ("event_id", "decision", "notes", "reviewer", "decided_at_utc")
            }
        return {"quality_assessment": quality}

    def prepare_review_snapshot(self, document_id: str, quality_run_id: str) -> dict[str, Any]:
        """Create/reuse an automatic review snapshot representing current quality eligibility."""
        bundle = self.quality_service.get_assessment_bundle(quality_run_id)
        manifest = bundle["manifest"]
        identity = (manifest.get("workspace_id"), manifest.get("document_id"))
        if identity[0] != self.workspace_id or not identity[1] or identity[1] != document_id:
            raise LegalIndexingError("Quality assessment does not belong to this matter/document.")
        if manifest.get("status") != "completed":
            raise LegalIndexingError("Only completed quality assessments can be indexed.")
        if not bundle["items"]:
            raise LegalIndexingError("The quality assessment contains no prepared chunks.")

        preparation_run_id = str(manifest["preparation_run_id"])
        automatic_policy_id = self._policy_id(manifest, bundle["overrides"])
        existing = self._existing_review_run(preparation_run_id, automatic_policy_id)
        eligible_count = sum(bool(item["effective_indexing_eligible"]) for item in bundle["items"])
        quarantined_count = len(bundle["items"]) - eligible_count
        if existing:
            return {
                "review_run_id": existing,
                "quality_run_id": quality_run_id,
                "automatic_review_policy_id": automatic_policy_id,
                "eligible_chunk_count": eligible_count,
                "quarantined_chunk_count": quarantined_count,
                "reused": True,
            }

        source = self.review_service.get_review_bundle(preparation_run_id)
        if (source["document"]["document_id"] != document_id
                or source["document"]["source_sha256"] != manifest["source_sha256"]):
            raise LegalIndexingError("Prepared source document/hash differs from the quality assessment.")
        source_items = {item["chunk"]["chunk_id"]: item for item in source["items"]}
        quality_items = {item["chunk"]["chunk_id"]: item for item in bundle["items"]}
        if len(source_items) != len(source["items"]) or set(source_items) != set(quality_items):
            raise LegalIndexingError("Quality assessment chunks do not match the prepared source candidates.")

        annotations: dict[str, dict[str, Any]] = {}
        decisions_to_record = []
        for chunk_id, item in quality_items.items():
            decision, reason_code, notes = self._decision(item)
            current = source_items[chunk_id]
            current_review = current.get("current_review") or {}
            if not (
                current.get("current_decision") == decision
                and current_review.get("reviewer") == BRIDGE_REVIEWER
                and current_review.get("notes") == notes
                and current_review.get("reason_code") == reason_code
            ):
                decisions_to_record.append({
                    "chunk_id": chunk_id,
                    "decision": decision,
                    "reason_code": reason_code,
                    "notes": notes,
                })
            annotations[chunk_id] = self._decision_context(item, manifest)

        if decisions_to_record:
            self.review_service.record_decisions_bulk(
                preparation_run_id, decisions_to_record, reviewer=BRIDGE_REVIEWER
            )

        finalized = self.review_service.finalize_review(
            preparation_run_id,
            review_mode="automatic",
            policy_id=automatic_policy_id,
            decision_metadata_by_chunk_id=annotations,
        )
        return {
            "review_run_id": finalized["review_run_id"],
            "quality_run_id": quality_run_id,
            "automatic_review_policy_id": automatic_policy_id,
            "eligible_chunk_count": eligible_count,
            "quarantined_chunk_count": quarantined_count,
            "reused": False,
        }

    def _exclude_document(self, document_id: str, quality_run_id: str, snapshot: dict[str, Any]) -> dict[str, Any]:
        """Remove any old points when the current quality run has no eligible chunks."""
        removed = 0
        # A failed first indexing attempt can leave partial Qdrant points even
        # though no completed index run exists. Reconcile any existing local
        # collection, not only collections with a previous completed run.
        qdrant_path = getattr(self.indexer, "qdrant_path", None)
        if qdrant_path is not None and Path(qdrant_path).exists():
            client = None
            try:
                client, qmodels = self.indexer._load_qdrant()
                if client.collection_exists(self.collection_name):
                    point_ids = [
                        point.id for point in self.indexer._scroll_document_points(client)
                        if (point.payload or {}).get("workspace_id") == self.workspace_id
                        and (point.payload or {}).get("document_id") == document_id
                    ]
                    if point_ids:
                        client.delete(
                            collection_name=self.collection_name,
                            points_selector=qmodels.PointIdsList(points=point_ids),
                            wait=True,
                        )
                        removed = len(point_ids)
                    remaining = [
                        point for point in self.indexer._scroll_document_points(client)
                        if (point.payload or {}).get("workspace_id") == self.workspace_id
                        and (point.payload or {}).get("document_id") == document_id
                    ]
                    if remaining:
                        raise LegalIndexingError("Qdrant points remain after applying the exclusion state.")
            finally:
                if client is not None:
                    client.close()

        marker_dir = (self.indexer.indexes_root / document_id).resolve()
        if not marker_dir.is_relative_to(self.indexer.indexes_root.resolve()):
            raise LegalIndexingError("Document index marker path escapes the matter index directory.")
        marker_path = marker_dir / "index_exclusion.json"
        _write_json(marker_path, {
            "schema_version": "1.0",
            "workspace_id": self.workspace_id,
            "document_id": document_id,
            "source_sha256": self.quality_service.get_assessment_bundle(quality_run_id)["manifest"]["source_sha256"],
            "quality_run_id": quality_run_id,
            "automatic_review_policy_id": snapshot["automatic_review_policy_id"],
            "created_at_utc": _utc_now(),
            "collection": self.collection_name,
            "reason": "No chunks are eligible for indexing under the current quality assessment.",
            "removed_qdrant_points": removed,
        })
        document = self.indexer.registry._get_document(document_id)
        if document.get("status") == "indexed":
            self.indexer.registry.update_status(
                document_id, "validated",
                details={"quality_run_id": quality_run_id, "removed_qdrant_points": removed},
            )
        return {
            "status": "PASS_EXCLUDED_ZERO_ELIGIBLE_CHUNKS",
            "document_id": document_id,
            "quality_run_id": quality_run_id,
            "review_run_id": snapshot["review_run_id"],
            "approved_chunk_count": 0,
            "qdrant_point_count_for_document": 0,
            "stale_points_removed": removed,
            "collection": self.collection_name,
            "exclusion_marker": str(marker_path),
        }

    def index_document(
        self, document_id: str, quality_run_id: str, *, apply: bool = False, batch_size: int = 32
    ) -> dict[str, Any]:
        snapshot = self.prepare_review_snapshot(document_id, quality_run_id)
        if snapshot["eligible_chunk_count"] == 0:
            if not apply:
                return {
                    "status": "validated_no_index_writes",
                    "document_id": document_id,
                    "quality_run_id": quality_run_id,
                    "eligible_chunk_count": 0,
                    "no_embeddings_or_qdrant_writes_performed": True,
                }
            return self._exclude_document(document_id, quality_run_id, snapshot)
        result = self.indexer.index_document(
            document_id,
            review_run_id=snapshot["review_run_id"],
            apply=apply,
            batch_size=batch_size,
        )
        return {
            **result,
            "quality_run_id": quality_run_id,
            "eligible_chunk_count": snapshot["eligible_chunk_count"],
            "quality_quarantined_chunk_count": snapshot["quarantined_chunk_count"],
            "automatic_review_snapshot_reused": snapshot["reused"],
        }

    def get_indexing_status(self, document_id: str, quality_run_id: str) -> dict[str, Any]:
        """Compare active index state and surface incomplete newer attempts."""
        bundle = self.quality_service.get_assessment_bundle(quality_run_id)
        if bundle["manifest"].get("workspace_id") != self.workspace_id or bundle["manifest"].get("document_id") != document_id:
            raise LegalIndexingError("Quality assessment does not belong to this matter/document.")
        expected_policy = self._policy_id(bundle["manifest"], bundle["overrides"])

        runs = [
            run for run in self.indexer.list_index_runs(document_id)
            if run.get("qdrant_collection") == self.collection_name
        ]
        runs.sort(
            key=lambda run: _timestamp(run["started_at_utc"]),
            reverse=True,
        )
        latest_attempt = runs[0] if runs else None
        latest = next(
            (run for run in runs if run.get("status") == "completed"),
            None,
        )

        marker_path = self.indexer.indexes_root / document_id / "index_exclusion.json"
        if marker_path.is_file():
            marker = json.loads(marker_path.read_text(encoding="utf-8"))
            marker_matches = (
                marker.get("workspace_id") == self.workspace_id
                and marker.get("document_id") == document_id
                and marker.get("source_sha256") == bundle["manifest"]["source_sha256"]
                and marker.get("automatic_review_policy_id") == expected_policy
            )
            try:
                marker_time = _timestamp(marker["created_at_utc"])
                newer_index_exists = bool(
                    latest and _timestamp(latest["started_at_utc"]) > marker_time
                )
                newer_attempt_exists = bool(
                    latest_attempt
                    and _timestamp(latest_attempt["started_at_utc"]) > marker_time
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise LegalIndexingError("Invalid timestamp in index exclusion history.") from exc
            if marker_matches and not newer_index_exists and not newer_attempt_exists:
                return {"state": "excluded", "exclusion": marker, "latest_run": latest}

        # A newer failed/running run takes precedence over an older completed run
        # or exclusion marker. A later matching exclusion marker is itself a
        # successful reconciliation and is handled above.
        if (
            latest_attempt
            and latest_attempt.get("status") in {"running", "failed"}
            and (
                latest is None
                or _timestamp(latest_attempt["started_at_utc"])
                > _timestamp(latest["started_at_utc"])
            )
        ):
            return {
                "state": "recovery_required",
                "latest_attempt": latest_attempt,
                "latest_run": latest,
                "current_quality_policy_id": expected_policy,
            }

        if latest is None:
            return {"state": "not_indexed", "latest_run": None}

        output = (self.project_root / latest["output_relpath"]).resolve()
        if not output.is_relative_to(self.indexer.indexes_root.resolve()):
            raise LegalIndexingError("Index run output path escapes this matter's index directory.")
        report_path = output / "indexing_report.json"
        if not report_path.is_file():
            raise LegalIndexingError("Latest completed index run is missing its report.")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        current = report.get("automatic_review_policy_id") == expected_policy
        return {
            "state": "current" if current else "outdated",
            "latest_run": latest,
            "indexed_quality_policy_id": report.get("automatic_review_policy_id"),
            "current_quality_policy_id": expected_policy,
        }


    def list_index_runs(self, document_id: str | None = None) -> list[dict[str, Any]]:
        return self.indexer.list_index_runs(document_id)
