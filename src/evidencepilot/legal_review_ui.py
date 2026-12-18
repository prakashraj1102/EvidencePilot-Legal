"""Small Streamlit view for the existing append-only chunk review service."""
from __future__ import annotations

REASONS = {
    "page_header_footer": "Repeated page header or footer",
    "malformed_or_uninterpretable_table": "Malformed or unreadable table",
    "duplicated_or_redundant": "Duplicated or redundant content",
    "extraction_artifact_or_corrupted_text": "Extraction artifact or corrupted text",
    "other": "Other (explain in notes)",
}
DECISIONS = ("pending", "approved", "quarantined")


def render_chunk_review(st, service, preparation: dict) -> None:
    """Review prepared chunks; source artifacts remain immutable."""
    st.divider()
    st.subheader("Human review")
    st.caption("Approve usable chunks or quarantine unsuitable ones. Only approved chunks become index-eligible.")

    run_id = preparation["preparation_run_id"]
    try:
        bundle = service.get_review_bundle(run_id)
    except Exception as exc:
        st.error(f"Could not load review data: {type(exc).__name__}: {exc}")
        return

    counts = bundle["counts"]
    cols = st.columns(3)
    for col, label in zip(cols, ("Pending", "Approved", "Quarantined")):
        col.metric(label, counts[label.casefold()])
    if bundle["preparation_quarantined"]:
        st.warning(f"{len(bundle['preparation_quarantined'])} chunk(s) were quarantined during preparation.")

    for item in bundle["items"]:
        chunk = item["chunk"]
        chunk_id = chunk["chunk_id"]
        current = item["current_decision"]
        review = item["current_review"] or {}
        page = chunk.get("page_number_physical", chunk.get("page_start", "Unknown"))
        key = f"review_{run_id}_{chunk_id}"

        with st.expander(f"{chunk_id} · Page {page} · {current.title()}"):
            st.caption(
                f"{bundle['document']['original_filename']} · "
                f"{chunk.get('token_count_exact', 'Unknown')} tokens"
            )
            st.markdown("**Prepared text**")
            st.text(chunk.get("text", ""))
            flags = chunk.get("quality_flags") or chunk.get("warnings") or []
            if flags:
                st.warning("Quality flags: " + ", ".join(map(str, flags)))
            with st.expander("Source-page context"):
                st.text(item["source_page_excerpt"])
            if review.get("notes"):
                st.caption(f"Previous reviewer note: {review['notes']}")

            reasons = list(REASONS)
            previous_reason = review.get("reason_code") or "other"
        if previous_reason not in reasons:
            previous_reason = "other"
            with st.form(key):
                decision = st.selectbox(
                    "Decision", DECISIONS, index=DECISIONS.index(current),
                    format_func=str.title, key=f"{key}_decision",
                )
                reason = st.selectbox(
                    "Quarantine reason", reasons,
                    index=reasons.index(previous_reason),
                    format_func=lambda value: REASONS[value], key=f"{key}_reason",
                )
                notes = st.text_area(
                    "Reviewer notes", value=review.get("notes") or "",
                    max_chars=2000, key=f"{key}_notes",
                )
                submitted = st.form_submit_button("Save decision")

            if submitted:
                selected_reason = reason if decision == "quarantined" else None
                if (
                    decision == current
                    and selected_reason == review.get("reason_code")
                    and notes.strip() == (review.get("notes") or "")
                ):
                    st.info("No changes to save.")
                    continue
                try:
                    service.record_decision(
                        run_id, chunk_id, decision,
                        reason_code=selected_reason, notes=notes,
                    )
                except (TypeError, ValueError, KeyError, RuntimeError) as exc:
                    st.error(f"Could not save decision: {exc}")
                else:
                    st.success("Decision recorded.")
                    st.rerun()

    snapshot = bundle.get("latest_snapshot")
    if snapshot and snapshot["status"] == "completed":
        st.success("Human review finalized.")
        st.caption(
            f"{snapshot['approved_chunk_count']} approved · "
            f"{snapshot['quarantined_chunk_count']} quarantined · "
            f"Review ID: {snapshot['review_run_id']}"
        )
    elif counts["pending"]:
        st.info(f"{counts['pending']} chunk(s) still need a decision.")
    elif bundle["items"]:
        if st.button("Finalize human review", type="primary", key=f"finalize_{run_id}"):
            try:
                result = service.finalize_review(run_id, review_mode="human")
            except Exception as exc:
                st.error(f"Could not finalize review: {type(exc).__name__}: {exc}")
            else:
                st.success(
                    f"Review finalized: {result['approved_chunk_count']} approved, "
                    f"{result['quarantined_chunk_count']} quarantined."
                )
                st.rerun()

    st.info("Original PDFs, extracted text and prepared chunks are unchanged. No search indexes are modified here.")
