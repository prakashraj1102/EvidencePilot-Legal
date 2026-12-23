"""Matter-scoped hybrid retrieval and lightweight indexed-corpus access."""
from __future__ import annotations

import re
from contextlib import contextmanager
from pathlib import Path
from threading import RLock
from typing import Any, Iterator

from .library_retrieval import LibraryHybridRetriever, library_index_signature
from .reranking import CrossEncoderReranker
from .legal_indexing import LEGAL_QDRANT_COLLECTION, LEGAL_QDRANT_PATH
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

    def _validate_quality_policy(self, retriever: Any) -> None:
        """Fail closed when active indexes were produced under an older quality policy."""
        records = getattr(retriever, "corpus_records", None)
        if not isinstance(records, list):
            return

        invalid_chunks: dict[str, str] = {}
        for row in records:
            automatic_review = row.get("automatic_review") or {}
            assessment = automatic_review.get("quality_assessment") or {}
            document = str(
                row.get("source_filename") or row.get("document_id") or "unknown document"
            )
            if (
                assessment.get("policy_id") != POLICY_ID
                or assessment.get("policy_version") != POLICY_VERSION
            ):
                invalid_chunks[document] = "older or missing quality-policy assessment"
            elif assessment.get("effective_indexing_eligible") is not True:
                invalid_chunks[document] = "chunk is not eligible under its recorded quality decision"
            elif (
                assessment.get("human_review_required")
                and (assessment.get("human_override") or {}).get("decision") != "keep_searchable"
            ):
                invalid_chunks[document] = "required reviewer decision is missing"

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
