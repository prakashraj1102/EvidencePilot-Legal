"""Matter-scoped hybrid retrieval and lightweight indexed-corpus access."""
from __future__ import annotations

import json
import re
from contextlib import contextmanager
from pathlib import Path
from threading import RLock
from typing import Any, Iterator

from .library_retrieval import LibraryHybridRetriever, library_index_signature
from .reranking import CrossEncoderReranker
from .legal_indexing import (
    LEGAL_QDRANT_COLLECTION,
    LEGAL_QDRANT_PATH,
    LegalDocumentIndexingService,
)
from .legal_chunk_quality import POLICY_ID, POLICY_VERSION


def _chronology_subqueries(query: str) -> list[str]:
    """Build small event-specific searches only for explicit chronology questions."""
    value = (query or "").strip()
    lower = value.lower()
    if not (
        re.search(r"\bchronolog(?:y|ical)\b", lower)
        or re.search(r"\b(?:put|place|list|arrange)\b.{0,100}\b(?:events?|items?)\b.{0,50}\b(?:order|earliest|latest)\b", lower)
    ):
        return []

    event_searches = (
        (r"\bagreement\b", "original sale and purchase agreement execution date agreement dated signed on"),
        (r"\bamendment\b", "Amendment No. 1 executed on signed date effective date"),
        (r"\bfinal\s+(?:payment|balance)\b", "final balance payment date received final payment receipt issued date"),
        (r"\bhandover\b", "actual handover date physical possession delivered handover certificate"),
        (r"\bwaiver\b", "written waiver of late payment charge waiver letter dated waiver date"),
    )
    return [search for pattern, search in event_searches if re.search(pattern, lower)]

class LegalRetrievalService:
    """Use hybrid search for general questions and corpus-only access for identifiers."""

    def __init__(
        self,
        project_root: str | Path,
        workspace_id: str,
        *,
        retriever: Any | None = None,
        reranker: Any | None = None,
    ) -> None:
        self.project_root = Path(project_root).expanduser().resolve()
        self.workspace_id = workspace_id
        self.retriever = retriever
        self.reranker = reranker
        self._owns_retriever = retriever is None
        self._closed = False

    def _ensure_retriever(self, *, load_search_components: bool) -> Any:
        if self._closed:
            raise RuntimeError("LegalRetrievalService is closed.")
        if self.retriever is None:
            self.retriever = LibraryHybridRetriever(
                project_root=self.project_root,
                workspace_id=self.workspace_id,
                qdrant_path=LEGAL_QDRANT_PATH,
                collection_name=LEGAL_QDRANT_COLLECTION,
                load_search_components=load_search_components,
            )
        elif (load_search_components and self._owns_retriever
              and not getattr(self.retriever, "_search_components_loaded", True)):
            self.retriever.close()
            self.retriever = LibraryHybridRetriever(
                project_root=self.project_root,
                workspace_id=self.workspace_id,
                qdrant_path=LEGAL_QDRANT_PATH,
                collection_name=LEGAL_QDRANT_COLLECTION,
                load_search_components=True,
            )
        if self._owns_retriever:
            self._validate_quality_policy(self.retriever)
        return self.retriever

    def _current_review_state_error(
        self, row: dict[str, Any], automatic_review: dict[str, Any],
        assessment: dict[str, Any],
    ) -> str | None:
        """Return an error when an index no longer matches its latest quality decisions."""
        document_id = str(row.get("document_id") or "")
        preparation_run_id = assessment.get("preparation_run_id")
        quality_run_id = assessment.get("quality_run_id")
        if not document_id or not isinstance(preparation_run_id, str) or not isinstance(quality_run_id, str):
            return "quality assessment identity is missing"

        quality_root = (
            self.project_root / "data" / "workspaces" / self.workspace_id / "quality_assessments"
        ).resolve()
        run_parent = (quality_root / document_id / preparation_run_id).resolve()
        if not run_parent.is_relative_to(quality_root) or not run_parent.is_dir():
            return "quality assessment history is missing"

        manifests = []
        for manifest_path in run_parent.glob("*/assessment_manifest.json"):
            resolved = manifest_path.resolve()
            if not resolved.is_relative_to(quality_root):
                return "quality assessment path is invalid"
            try:
                manifest = json.loads(resolved.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return "quality assessment history is invalid"
            if not isinstance(manifest, dict):
                return "quality assessment history is invalid"
            manifests.append((resolved, manifest))

        if not manifests:
            return "quality assessment history is missing"
        manifest_path, current_manifest = max(
            manifests,
            key=lambda item: str(item[1].get("created_at_utc") or ""),
        )
        if (
            current_manifest.get("workspace_id") != self.workspace_id
            or current_manifest.get("document_id") != document_id
            or current_manifest.get("preparation_run_id") != preparation_run_id
            or current_manifest.get("status") != "completed"
        ):
            return "current quality assessment identity is invalid"
        if current_manifest.get("quality_run_id") != quality_run_id:
            return "a newer quality assessment exists"
        if (
            current_manifest.get("policy_id") != POLICY_ID
            or current_manifest.get("policy_version") != POLICY_VERSION
        ):
            return "latest quality assessment uses an outdated policy"
        if row.get("source_sha256") != current_manifest.get("source_sha256"):
            return "quality assessment source does not match the indexed document"

        overrides_path = manifest_path.parent / "human_overrides.jsonl"
        overrides = []
        try:
            with overrides_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        event = json.loads(line)
                        if (
                            not isinstance(event, dict)
                            or not isinstance(event.get("event_id"), str)
                            or not isinstance(event.get("chunk_id"), str)
                            or event.get("workspace_id") != self.workspace_id
                            or event.get("quality_run_id") != quality_run_id
                            or event.get("decision") not in {"keep_searchable", "quarantine"}
                        ):
                            return "reviewer decision history is invalid"
                        overrides.append(event)
        except (OSError, json.JSONDecodeError):
            return "reviewer decision history is missing or invalid"

        current_policy_id = LegalDocumentIndexingService._policy_id(
            current_manifest, overrides
        )
        if automatic_review.get("policy_id") != current_policy_id:
            return "reviewer decisions changed since indexing"

        chunk_id = row.get("chunk_id")
        chunk_overrides = [
            event for event in overrides if event.get("chunk_id") == chunk_id
        ]
        latest_override = chunk_overrides[-1] if chunk_overrides else None
        recorded_override = assessment.get("human_override")
        if latest_override is None:
            if recorded_override is not None:
                return "indexed chunk contains an unrecorded reviewer decision"
        elif (
            not isinstance(recorded_override, dict)
            or recorded_override.get("event_id") != latest_override.get("event_id")
            or recorded_override.get("decision") != latest_override.get("decision")
        ):
            return "indexed chunk reviewer decision differs from the latest review event"
        return None

    def _validate_quality_policy(self, retriever: Any) -> None:
        """Fail closed when an active index differs from current quality or review state."""
        records = getattr(retriever, "corpus_records", None)
        if not isinstance(records, list):
            return

        invalid_chunks: dict[str, str] = {}
        review_state_cache: dict[tuple[str, str, str], str | None] = {}
        for row in records:
            automatic_review = row.get("automatic_review")
            if not isinstance(automatic_review, dict):
                automatic_review = {}
            assessment = automatic_review.get("quality_assessment")
            if not isinstance(assessment, dict):
                assessment = {}
            document = str(
                row.get("source_filename") or row.get("document_id") or "unknown document"
            )
            if (
                assessment.get("policy_id") != POLICY_ID
                or assessment.get("policy_version") != POLICY_VERSION
            ):
                reason = "older or missing quality-policy assessment"
            elif assessment.get("effective_indexing_eligible") is not True:
                reason = "chunk is not eligible under its recorded quality decision"
            elif assessment.get("human_review_required"):
                override = assessment.get("human_override")
                if not isinstance(override, dict) or override.get("decision") != "keep_searchable":
                    reason = "required reviewer decision is missing"
                else:
                    reason = self._current_review_state_error(row, automatic_review, assessment)
            else:
                state_key = (
                    str(row.get("document_id") or ""),
                    str(assessment.get("preparation_run_id") or ""),
                    str(assessment.get("quality_run_id") or ""),
                )
                if state_key not in review_state_cache:
                    review_state_cache[state_key] = self._current_review_state_error(
                        row, automatic_review, assessment
                    )
                reason = review_state_cache[state_key]

            if reason:
                invalid_chunks[document] = reason

        if invalid_chunks:
            try:
                retriever.close()
            finally:
                if self.retriever is retriever:
                    self.retriever = None
            details = "; ".join(
                f"{name}: {reason}" for name, reason in sorted(invalid_chunks.items())
            )
            raise RuntimeError(
                "Search is paused because indexed content failed the current quality-policy checks: "
                f"{details}. Reassess and re-index these documents before searching."
            )

    def indexed_corpus_for_identifier_lookup(self) -> dict[str, Any]:
        """Expose validated active text chunks without loading search models."""
        retriever = self._ensure_retriever(load_search_components=False)
        records = getattr(retriever, "corpus_records", None)
        if not isinstance(records, list):
            raise RuntimeError("The active indexed corpus is unavailable for identifier lookup.")

        indexed_document_ids = {
            str(row.get("document_id")) for row in records if row.get("document_id")
        }
        registered_not_indexed = []
        registry = getattr(retriever, "registry", None)
        if registry is not None:
            for document in registry.list_documents(limit=5000):
                document_id = str(document.get("document_id") or "")
                if document_id and document_id not in indexed_document_ids:
                    registered_not_indexed.append(document_id)

        return {
            "workspace_id": self.workspace_id,
            "records": [dict(row) for row in records],
            "coverage": {
                "indexed_document_count": len(indexed_document_ids),
                "registered_documents_not_indexed_count": len(registered_not_indexed),
            },
        }

    def search(
        self,
        query: str,
        *,
        candidate_k: int = 20,
        top_k: int = 5,
        identifier_lookup_only: bool = False,
    ) -> dict[str, Any]:
        if self._closed:
            raise RuntimeError("LegalRetrievalService is closed.")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Enter a search question.")

        if identifier_lookup_only:
            self._ensure_retriever(load_search_components=False)
            return {
                "workspace_id": self.workspace_id,
                "query": query.strip(),
                "hybrid_candidate_count": 0,
                "hybrid_candidates": [],
                "results": [],
                "retrieval": "Skipped for deterministic document-wide identifier lookup",
                "answer_generation": "deterministic identifier lookup",
                "identifier_lookup_only": True,
            }

        if candidate_k < 1 or top_k < 1 or top_k > candidate_k:
            raise ValueError("Require candidate_k >= 1 and 1 <= top_k <= candidate_k.")
        retriever = self._ensure_retriever(load_search_components=True)
        if self.reranker is None:
            self.reranker = CrossEncoderReranker(device="cpu")
        hybrid = retriever.retrieve(query.strip(), candidate_k=candidate_k)
        if not hybrid:
            raise RuntimeError("No candidate passages were retrieved.")
        chronology_subqueries = _chronology_subqueries(query.strip())
        rerank_input = list(hybrid)
        if chronology_subqueries:
            seen_chunk_ids = {
                str(item.get("chunk_id")) for item in rerank_input if item.get("chunk_id")
            }
            # A small per-event candidate set supplements (but does not replace)
            # the original hybrid search. It is matter-scoped by the same retriever.
            focused_k = min(max(4, min(candidate_k, 5)), candidate_k)
            for focused_query in chronology_subqueries:
                focused_rows = retriever.retrieve(focused_query, candidate_k=focused_k)
                for item in focused_rows:
                    chunk_id = str(item.get("chunk_id") or "")
                    if chunk_id and chunk_id not in seen_chunk_ids:
                        rerank_input.append(item)
                        seen_chunk_ids.add(chunk_id)

        reranked = self.reranker.rerank(
            query.strip(), rerank_input, candidate_k=len(rerank_input)
        )
        effective_top_k = min(max(top_k, 12), len(reranked)) if chronology_subqueries else top_k
        return {
            "workspace_id": self.workspace_id,
            "query": query.strip(),
            "hybrid_candidate_count": len(hybrid),
            "hybrid_candidates": hybrid,
            "results": reranked[:effective_top_k],
            "retrieval": "Dense + BM25 + RRF + Cross-encoder" + (" + event-targeted chronology retrieval" if chronology_subqueries else ""),
            "retrieval_subqueries": chronology_subqueries,
            "chronology_expanded": bool(chronology_subqueries),
            "answer_generation": "not run in retrieval preview",
            "identifier_lookup_only": False,
        }

    def close(self) -> None:
        if self._closed:
            return
        try:
            if self.reranker is not None:
                self.reranker.close()
        finally:
            if self.retriever is not None:
                self.retriever.close()
            self._closed = True

    def __enter__(self) -> "LegalRetrievalService":
        if self._closed:
            raise RuntimeError("LegalRetrievalService is closed.")
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()


class LegalRetrievalServiceManager:
    """Serialize local Qdrant access and keep one up-to-date matter retriever."""

    def __init__(self, project_root: str | Path) -> None:
        self.project_root = Path(project_root).expanduser().resolve()
        self._lock = RLock()
        self._service: LegalRetrievalService | None = None
        self._workspace_id: str | None = None
        self._index_signature: str | None = None

    @contextmanager
    def use(self, workspace_id: str) -> Iterator[LegalRetrievalService]:
        """Lease the current matter service for one retrieval operation."""
        with self._lock:
            signature = library_index_signature(self.project_root, workspace_id)
            if self._service is not None and (
                self._workspace_id != workspace_id
                or self._index_signature != signature
                or self._service._closed
            ):
                self._close_unlocked()

            if self._service is None:
                self._service = LegalRetrievalService(self.project_root, workspace_id)
                self._workspace_id = workspace_id
                self._index_signature = signature

            try:
                yield self._service
            except Exception:
                self._close_unlocked()
                raise

    @contextmanager
    def indexing(self) -> Iterator[None]:
        """Release retrieval's Qdrant handle while an index update owns storage."""
        with self._lock:
            self._close_unlocked()
            yield

    def close(self) -> None:
        with self._lock:
            self._close_unlocked()

    def _close_unlocked(self) -> None:
        service = self._service
        self._service = None
        self._workspace_id = None
        self._index_signature = None
        if service is not None:
            service.close()
