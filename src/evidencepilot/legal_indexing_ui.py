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
        "Auto-cleared chunks and short chunks are eligible by policy. Text-integrity and OCR-confidence "
        "flags stay out of the index until a reviewer keeps them searchable. Quality warnings are retained in "
        "the BM25 corpus and Qdrant payload; quarantined chunks are excluded."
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
    held_for_review = [
        item for item in quality_bundle["items"]
        if item["assessment"].get("human_review_required")
        and not item["human_override"]
        and not item["effective_indexing_eligible"]
    ]
    held_chunk_ids = {item["chunk"]["chunk_id"] for item in held_for_review}
    quarantined = [
        item for item in quality_bundle["items"]
        if not item["effective_indexing_eligible"]
        and item["chunk"]["chunk_id"] not in held_chunk_ids
    ]
    columns = st.columns(4)
    columns[0].metric("Eligible chunks", len(eligible))
    columns[1].metric("Flagged included", len(flagged_eligible))
    columns[2].metric("Held for review", len(held_for_review))
    columns[3].metric("Quarantined", len(quarantined))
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

    action_label = "Index eligible chunks" if eligible else "Apply quality holds and remove from search"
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
                    "for this document so quarantined content is not returned by search."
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
        completed = [run for run in runs if run["status"] == "completed"]
        if completed:
            latest = completed[0]
            with st.expander("Latest completed indexing run"):
                st.write(f"Index run: {latest['index_run_id']}")
                st.write(f"Indexed chunks: {latest.get('approved_chunk_count')}")
                st.write(f"Qdrant collection: {latest['qdrant_collection']}")
                st.write(f"Embedding model: {latest['embedding_model']}")
                st.write(f"Completed (UTC): {latest['completed_at_utc']}")
