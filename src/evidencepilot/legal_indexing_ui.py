"""Streamlit controls for matter-scoped local legal indexing."""
from __future__ import annotations

from contextlib import nullcontext

from .legal_indexing import LEGAL_EMBEDDING_MODEL, LEGAL_QDRANT_COLLECTION


def render_legal_indexing(
    st, matter: dict, document_id: str, preparation: dict, quality_service, indexing_service,
    indexing_context_factory=None,
) -> None:
    st.divider()
    st.subheader("Build local search index")
    st.caption(
        "Auto-cleared chunks and flagged chunks explicitly kept searchable are embedded locally. "
        "Blocking page-level extraction findings require review. Unresolved flagged chunks and "
        "quarantined chunks are excluded; visual-only findings and kept flagged chunks retain warnings."
    )

    try:
        quality_manifest = quality_service.assess_preparation(
            preparation["preparation_run_id"]
        )
        quality_bundle = quality_service.get_assessment_bundle(quality_manifest["quality_run_id"])
    except Exception as exc:
        st.error(f"Could not load the current quality assessment: {type(exc).__name__}: {exc}")
        return

    eligible = [item for item in quality_bundle["items"] if item["effective_indexing_eligible"]]
    flagged_eligible = [
        item for item in eligible if item["assessment"]["status"] == "flagged"
    ]
    quarantined = len(quality_bundle["items"]) - len(eligible)
    columns = st.columns(3)
    columns[0].metric("Eligible chunks", len(eligible))
    columns[1].metric("Flagged included", len(flagged_eligible))
    columns[2].metric("Excluded from index", quarantined)
    st.caption(
        f"Embedding model: {LEGAL_EMBEDDING_MODEL} · "
        f"Qdrant collection: {LEGAL_QDRANT_COLLECTION} · Local CPU/GPU selection"
    )

    try:
        index_status = indexing_service.get_indexing_status(
            document_id, quality_manifest["quality_run_id"]
        )
    except Exception as exc:
        st.warning(f"Could not verify the current index state: {type(exc).__name__}: {exc}")
        index_status = {"state": "unknown"}
    if index_status["state"] == "current":
        st.success("This document is indexed using the current quality assessment.")
    elif index_status["state"] == "excluded":
        st.warning("This document currently has no eligible chunks and has been excluded from search.")
    elif index_status["state"] == "outdated":
        st.warning("The search index predates the current quality assessment or reviewer decisions. Re-index to apply the latest eligibility and warnings.")
    elif index_status["state"] == "recovery_required":
        attempt = index_status["latest_attempt"]
        attempt_status = attempt.get("status", "incomplete")
        if attempt_status == "running":
            st.error(
                "An indexing attempt is still marked as running. It may have been interrupted. "
                "Make sure no other indexing process is active, then retry to reconcile Qdrant "
                "with the current approved chunks."
            )
        else:
            st.error(
                "The latest indexing attempt failed. Qdrant may contain a partial update, so "
                "search can remain unavailable until indexing is retried and verified."
            )
        if attempt.get("error_message"):
            st.caption(f"Previous error: {attempt['error_message']}")

    if index_status["state"] == "recovery_required":
        action_label = (
            "Retry exclusion and reconcile search state" if not eligible
            else "Retry indexing and reconcile search state"
        )
    else:
        action_label = (
            "Index eligible chunks" if eligible
            else "Apply current eligibility policy and remove excluded chunks"
        )
    if matter["status"] != "open":
        st.info("Reopen this matter before changing its search index.")
    elif st.button(
        action_label,
        type="primary",
        key=f"legal_index_{matter['matter_id']}_{document_id}_{quality_manifest['quality_run_id']}",
        disabled=index_status["state"] == "excluded",
    ):
        try:
            with st.spinner(
                f"Validating chunks, creating local embeddings and updating {LEGAL_QDRANT_COLLECTION}..."
            ):
                indexing_context = (
                    indexing_context_factory()
                    if indexing_context_factory is not None
                    else nullcontext()
                )
                with indexing_context:
                    result = indexing_service.index_document(
                        document_id,
                        quality_manifest["quality_run_id"],
                        apply=True,
                    )
        except Exception as exc:
            st.error(f"Indexing failed: {type(exc).__name__}: {exc}")
        else:
            if result["status"] == "PASS_EXCLUDED_ZERO_ELIGIBLE_CHUNKS":
                st.warning(
                    f"No chunks were indexed. Removed {result['stale_points_removed']} previous Qdrant point(s) "
                    "for this document so ineligible content is not returned by search."
                )
            else:
                st.success("Local search indexing completed and verified.")
                metrics = st.columns(3)
                metrics[0].metric("Indexed chunks", result["approved_chunk_count"])
                metrics[1].metric("Qdrant points", result["qdrant_point_count_for_document"])
                metrics[2].metric("Stale points removed", result["stale_points_removed"])
                st.caption(
                    f"Index run: {result['index_run_id']} · "
                    f"Quality run: {result['quality_run_id']} · "
                    f"Collection: {result['collection']}"
                )
                st.info(
                    "Dense vectors and BM25 source/token snapshots were created locally. "
                    "This is an indexing verification, not yet a legal retrieval accuracy evaluation."
                )
            st.rerun()

    try:
        runs = indexing_service.list_index_runs(document_id)
    except Exception as exc:
        st.warning(f"Could not read indexing history: {type(exc).__name__}: {exc}")
    else:
        incomplete = [run for run in runs if run["status"] in {"running", "failed"}]
        if incomplete:
            with st.expander("Incomplete indexing attempts"):
                for run in incomplete[:5]:
                    st.warning(
                        f"{run['status'].title()} · {run['index_run_id']} · "
                        f"Started (UTC): {run['started_at_utc']}"
                    )
                    if run.get("error_message"):
                        st.caption(
                            f"{run.get('error_type') or 'Error'}: {run['error_message']}"
                        )
        completed = [run for run in runs if run["status"] == "completed"]
        if completed:
            latest = completed[0]
            with st.expander("Latest completed indexing run"):
                st.write(f"Index run: {latest['index_run_id']}")
                st.write(f"Indexed chunks: {latest.get('approved_chunk_count')}")
                st.write(f"Qdrant collection: {latest['qdrant_collection']}")
                st.write(f"Embedding model: {latest['embedding_model']}")
                st.write(f"Completed (UTC): {latest['completed_at_utc']}")
