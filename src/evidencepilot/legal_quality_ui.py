"""Streamlit view for automated chunk quality assessment and required review holds."""
from __future__ import annotations


def _render_flagged_chunk(st, service, bundle: dict, item: dict) -> None:
    chunk = item["chunk"]
    assessment = item["assessment"]
    override = item["human_override"]
    chunk_id = chunk["chunk_id"]
    page = chunk.get("page_number_physical", chunk.get("page_start", "Unknown"))
    if override and override["decision"] == "quarantine":
        label = "Quarantined by reviewer"
    elif override and override["decision"] == "keep_searchable":
        label = "Kept searchable with warning"
    elif assessment.get("human_review_required") and not item["effective_indexing_eligible"]:
        label = "Held from indexing — review required"
    else:
        label = "Searchable with warning"

    with st.expander(f"{chunk_id} · Page {page} · {label}"):
        st.caption(
            f"{bundle['manifest']['document_id']} · "
            f"{chunk.get('token_count_exact', 'Unknown')} tokens"
        )
        st.text(chunk.get("text", ""))
        for flag in assessment["flags"]:
            st.warning(flag["message"])
        with st.expander("Extracted source-page context"):
            st.caption(
                "This is extracted text, not a rendered copy of the PDF page. Compare it with "
                "the cited page in the original PDF before keeping this chunk searchable."
            )
            st.text(item["source_page_excerpt"])

        if override:
            st.caption(
                f"Latest reviewer decision: {override['decision']} by "
                f"{override['reviewer']} at {override['decided_at_utc']}"
            )
            if override.get("notes"):
                st.write(f"Reviewer note: {override['notes']}")

        with st.form(f"quality_review_{bundle['manifest']['quality_run_id']}_{chunk_id}"):
            choices = ["no_change", "keep_searchable", "quarantine"]
            action = st.selectbox(
                "Review action",
                choices,
                format_func={
                    "no_change": "No change",
                    "keep_searchable": "Keep searchable (retain warning)",
                    "quarantine": "Quarantine this chunk",
                }.get,
                key=f"quality_action_{bundle['manifest']['quality_run_id']}_{chunk_id}",
            )
            notes = st.text_input(
                "Reviewer note (required when keeping a held chunk searchable)",
                key=f"quality_note_{bundle['manifest']['quality_run_id']}_{chunk_id}",
            )
            submitted = st.form_submit_button("Save review decision")

        if submitted and action != "no_change":
            try:
                service.record_human_decision(
                    bundle["manifest"]["quality_run_id"], chunk_id, action, notes=notes
                )
            except Exception as exc:
                st.error(f"Could not save review decision: {type(exc).__name__}: {exc}")
            else:
                st.success("Reviewer decision recorded.")
                st.rerun()


def render_quality_assessment(st, service, preparation: dict) -> None:
    """Show immutable policy results separately from current effective eligibility."""
    st.divider()
    st.subheader("Automated quality assessment")
    st.caption(
        "Quality checks are deterministic and run locally. Short chunks remain searchable "
        "with a warning. Text-integrity and OCR-confidence flags are held from indexing until "
        "a reviewer chooses to keep them searchable or quarantine them."
    )

    prep_id = preparation["preparation_run_id"]
    try:
        manifest = service.assess_preparation(prep_id)
        bundle = service.get_assessment_bundle(manifest["quality_run_id"])
    except Exception as exc:
        st.error(f"Quality assessment failed: {type(exc).__name__}: {exc}")
        return

    counts = bundle["counts"]
    items = bundle["items"]
    flagged = [row for row in items if row["assessment"]["status"] == "flagged"]
    pending = [
        row for row in flagged
        if row["assessment"].get("human_review_required")
        and not row["human_override"]
        and not row["effective_indexing_eligible"]
    ]
    searchable_unreviewed = [
        row for row in flagged
        if row["effective_indexing_eligible"] and not row["human_override"]
    ]
    kept = [
        row for row in flagged
        if row["human_override"] and row["human_override"]["decision"] == "keep_searchable"
    ]
    reviewer_quarantined = [
        row for row in flagged
        if row["human_override"] and row["human_override"]["decision"] == "quarantine"
    ]
    policy_quarantined = [
        row for row in items if row["assessment"]["status"] == "quarantined"
    ]
    eligible = sum(bool(row["effective_indexing_eligible"]) for row in items)

    st.markdown("**Original automated classification**")
    first = st.columns(4)
    first[0].metric("Prepared chunks", manifest["chunk_count"])
    first[1].metric("Auto-cleared", counts["auto_cleared"])
    first[2].metric("Flagged by policy", counts["flagged"])
    first[3].metric("Quarantined by policy", counts["quarantined"])

    st.markdown("**Current indexing status (after reviewer decisions)**")
    second = st.columns(5)
    second[0].metric("Eligible for indexing", eligible)
    second[1].metric("Held for review", len(pending))
    second[2].metric("Flagged searchable by policy", len(searchable_unreviewed))
    second[3].metric("Kept searchable after review", len(kept))
    second[4].metric("Quarantined by reviewer", len(reviewer_quarantined))

    st.caption(
        f"Policy: {manifest['policy_id']} · Version: {manifest['policy_version']} · "
        f"Assessment: {manifest['quality_run_id']}"
    )
    st.caption(
        f"Preparation-stage quarantined chunks: "
        f"{manifest.get('preparation_stage_quarantined_chunk_count', 0)}. "
        "These are separate from quality-policy quarantines."
    )

    if st.button("Re-evaluate all chunks", key=f"legal_quality_reevaluate_{prep_id}"):
        try:
            new_run = service.assess_preparation(prep_id, reevaluate=True)
        except Exception as exc:
            st.error(f"Re-evaluation failed: {type(exc).__name__}: {exc}")
        else:
            st.success(f"New assessment created: {new_run['quality_run_id']}")
            st.info(
                "Previous assessments and reviewer decisions are preserved. "
                "The new assessment starts with fresh reviewer status."
            )
            st.rerun()

    if pending:
        st.markdown("#### Flagged chunks held pending review")
        st.warning(
            f"{len(pending)} flagged chunk(s) are not eligible for indexing until a reviewer "
            "checks the original page and chooses whether to keep the passage searchable or quarantine it."
        )
        for item in pending:
            _render_flagged_chunk(st, service, bundle, item)
    elif not flagged:
        st.success("No chunks were flagged by the current quality policy.")
    else:
        st.success("No flagged chunks are currently held pending a reviewer decision.")

    if searchable_unreviewed:
        with st.expander(
            f"Flagged chunks searchable with warning by policy ({len(searchable_unreviewed)})"
        ):
            for item in searchable_unreviewed:
                _render_flagged_chunk(st, service, bundle, item)

    if kept:
        with st.expander(f"Flagged chunks kept searchable with warning ({len(kept)})"):
            for item in kept:
                _render_flagged_chunk(st, service, bundle, item)

    auto_cleared = [
        row for row in items if row["assessment"]["status"] == "auto_cleared"
    ]
    if auto_cleared:
        with st.expander(f"Auto-cleared chunks ({len(auto_cleared)}) — eligible for indexing"):
            for item in auto_cleared:
                chunk = item["chunk"]
                page = chunk.get("page_number_physical", chunk.get("page_start", "Unknown"))
                st.markdown(
                    f"**{chunk['chunk_id']} · Page {page} · "
                    f"{chunk.get('token_count_exact', 'Unknown')} tokens**"
                )
                st.text(chunk.get("text", ""))
                with st.expander(f"Original page context · {chunk['chunk_id']}"):
                    st.text(item["source_page_excerpt"])

    quarantined_total = len(policy_quarantined) + len(reviewer_quarantined)
    if quarantined_total:
        with st.expander(f"Quarantined chunks ({quarantined_total}) — excluded from search"):
            if policy_quarantined:
                st.markdown("**Automatically quarantined by quality policy**")
                for item in policy_quarantined:
                    chunk = item["chunk"]
                    page = chunk.get("page_number_physical", chunk.get("page_start", "Unknown"))
                    st.markdown(f"**{chunk['chunk_id']} · Page {page}**")
                    st.text(chunk.get("text", ""))
                    for reason in item["assessment"]["quarantine_reasons"]:
                        st.error(reason["message"])
                    with st.expander(f"Original page context · {chunk['chunk_id']}"):
                        st.text(item["source_page_excerpt"])

            if reviewer_quarantined:
                st.markdown("**Quarantined by reviewer**")
                for item in reviewer_quarantined:
                    _render_flagged_chunk(st, service, bundle, item)

    if manifest.get("preparation_stage_quarantined_chunk_count", 0):
        st.warning(
            f"{manifest['preparation_stage_quarantined_chunk_count']} chunk(s) were already "
            "quarantined during preparation and are not part of this assessment."
        )

    st.info(
        f"Currently eligible for indexing: {eligible}. "
        "Auto-cleared chunks and short-chunk flags are eligible by default. "
        "Text-integrity and OCR-confidence flags remain excluded until a reviewer explicitly keeps them searchable. "
        "Search availability starts after indexing is completed."
    )
