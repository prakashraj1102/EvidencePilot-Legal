"""Streamlit legal search and local answer interface."""
from __future__ import annotations

from .legal_answer_generation import identify_requested_identifier_type


def _quality_metadata(result: dict) -> dict:
    automatic = result.get("automatic_review") or {}
    return automatic.get("quality_assessment") or {}


def _render_answer(st, answer: dict) -> None:
    st.subheader("Evidence-based answer")
    for warning in answer.get("response_warnings", []):
        st.warning(warning)

    identifier_lookup = answer.get("identifier_lookup")
    if identifier_lookup:
        st.info(identifier_lookup["summary"])
        st.caption(identifier_lookup["coverage_note"])

    if answer["insufficient_evidence"]:
        if identifier_lookup:
            st.warning("No matching explicitly labelled identifier was found in the eligible indexed content searched.")
        else:
            st.warning("The retrieved passages do not fully answer the question.")
        if answer["insufficiency_reason"]:
            st.write(answer["insufficiency_reason"])

    if not answer["claims"]:
        st.info(
            "No factual claim could be supported by the indexed evidence searched."
            if identifier_lookup else "No factual claim could be supported by the retrieved passages."
        )
    for claim in answer["claims"]:
        citations = " ".join(f"**[{source_id}]**" for source_id in claim["source_ids"])
        st.markdown(f"{claim['text']} {citations}")

    st.markdown("**Sources**")
    source_text_by_id = {source.get("source_id"): source for source in answer.get("sources", [])}
    for source_id in answer["citation_ids_used"]:
        source = answer["source_register"][source_id]
        page_start, page_end = source["page_start"], source["page_end"]
        pages = str(page_start) if page_start == page_end else f"{page_start}–{page_end}"
        st.caption(
            f"[{source_id}] {source['source_filename']} · Page {pages} · "
            f"Chunk {source['chunk_id']}"
        )
        if source.get("quality_warning"):
            st.warning(source["quality_warning"])
        matched = source_text_by_id.get(source_id)
        if identifier_lookup and matched:
            with st.expander(f"Inspect matching evidence [{source_id}]", expanded=False):
                retrieval_text = str(matched.get("text") or "")
                exact_text = str(matched.get("source_text") or retrieval_text)
                if retrieval_text and retrieval_text != exact_text:
                    st.markdown("**Field-aware retrieval context**")
                    st.text(retrieval_text)
                    st.markdown("**Exact source text**")
                    st.text(exact_text)
                else:
                    st.text(exact_text)

    answer_generation = answer.get("answer_generation")
    metrics = answer.get("metrics") or {}

    if answer_generation == "deterministic_identifier_check":
        st.caption(
            "Identifier lookup: deterministic local matching against all active eligible indexed chunks in this matter. "
            "No answer-generation model was used. This lookup was performed locally. Unindexed and quarantined content is outside this search scope."
        )
    elif metrics.get("mode") == "deterministic":
        deterministic_messages = {
            "deterministic_chronology": (
                "Chronology answer: constructed from explicitly labelled evidence. "
                "No answer-generation model was used."
            ),
            "deterministic_total_received": (
                "Total received: extracted from an explicitly labelled receipt record. "
                "No answer-generation model was used."
            ),
            "deterministic_daily_late_charge": (
                "Late charge: independently calculated and checked against the source. "
                "No answer-generation model was used."
            ),
        }
        st.caption(
            deterministic_messages.get(
                answer_generation,
                "Deterministic answer: constructed from explicitly labelled evidence. "
                "No answer-generation model was used.",
            )
        )
        st.caption(
            "Citation checks confirm that source IDs exist in the retrieved evidence. "
            "They do not independently prove semantic support. Verify important statements against the original documents."
        )
    else:
        st.caption(
            f"Model: {answer['model']} · Generation time: {metrics['wall_seconds']} sec · "
            f"Generated tokens: {metrics['generated_tokens']} · "
            f"Speed: {metrics['generation_tokens_per_second'] or 'n/a'} tokens/sec"
        )
        st.caption(
            "Citation checks confirm that source IDs exist in the retrieved evidence. "
            "They do not independently prove semantic support. Verify important statements against the original documents."
        )


def render_legal_search(
    st,
    matter: dict,
    retrieval_service_factory,
    answer_generator_factory,
    gemini_answer_generator_factory=None,
) -> None:
    """Retrieve and optionally answer using only local matter-scoped evidence."""
    st.divider()
    st.subheader("Ask this matter")
    matter_id = matter["matter_id"]

    local_provider = "Local Phi-4-mini"
    gemini_provider = "Google Gemini 4 Hydrogen"

    st.caption(
        "Evidence retrieval and indexing remain local. General answers use the selected provider. "
        "Explicit identifier questions always use deterministic local lookup."
    )

    provider_options = [local_provider]
    if gemini_answer_generator_factory is not None:
        provider_options.append(gemini_provider)

    answer_provider = st.selectbox(
        "Answer-generation provider",
        options=provider_options,
        index=0,
        key=f"legal_answer_provider_{matter_id}",
    )

    use_gemini = answer_provider == gemini_provider
    gemini_acknowledged = False

    if use_gemini:
        st.warning(
            "Google Gemini Free Tier disclosure: your question and the selected retrieved "
            "evidence passages will be sent to Google for answer generation. Google may use "
            "Free Tier prompts and responses to improve its products. Only submit material "
            "you are authorized to share. Confirm that the associated Google AI Studio project "
            "remains on the Free Tier; upgrading the project may cause API usage to be billed."
        )
        gemini_acknowledged = st.checkbox(
            "I am authorized to share this question and its selected evidence with Google, "
            "and I acknowledge the Free Tier data-use conditions.",
            key=f"legal_gemini_acknowledged_{matter_id}",
        )
    with st.form(f"legal_search_form_{matter_id}"):
        query = st.text_input(
            "Question",
            placeholder="e.g. What is the total sale consideration?",
            max_chars=2000,
        )
        generate_answer = st.checkbox(
            "Generate an answer",
            value=True,
        )
        submitted = st.form_submit_button("Search and answer", type="primary")

    state_key = f"legal_search_results_{matter_id}"
    if submitted:
        if not query.strip():
            st.warning("Enter a question to search.")
            st.session_state.pop(state_key, None)
        else:
            try:
                identifier_corpus = None
                with st.spinner("Retrieving and reranking evidence locally..."):
                    with retrieval_service_factory(matter["workspace_id"]) as retrieval:
                        identifier_type = identify_requested_identifier_type(query)
                        identifier_lookup_only = bool(generate_answer and identifier_type)
                        result = retrieval.search(
                            query, candidate_k=20, top_k=5,
                            identifier_lookup_only=identifier_lookup_only,
                        )
                        if identifier_lookup_only:
                            identifier_corpus = retrieval.indexed_corpus_for_identifier_lookup()
                            st.info("Identifier lookup: hybrid retrieval and cross-encoder reranking were skipped.")
                answer = None
                answer_error = None
                answer_provider_label = None

                if generate_answer:
                    answer_provider_label = answer_provider

                    try:
                        identifier_type = identify_requested_identifier_type(query)

                        if identifier_type:
                            # Identifier queries always use the existing local,
                            # deterministic implementation. Gemini is never called.
                            generator_factory = answer_generator_factory
                            answer_provider_label = "Deterministic identifier lookup (local)"
                            spinner_text = (
                                "Searching all eligible indexed chunks for the requested identifier..."
                            )

                        elif use_gemini:
                            identifier_corpus = None
                            if not gemini_acknowledged:
                                generator_factory = None
                                answer_error = (
                                    "Gemini was selected, but the data-sharing acknowledgement "
                                    "was not confirmed. No request was sent to Google."
                                )
                            else:
                                generator_factory = gemini_answer_generator_factory
                                spinner_text = (
                                    "Generating a source-cited answer with Google Gemini 4 Hydrogen..."
                                )

                        else:
                            identifier_corpus = None
                            generator_factory = answer_generator_factory
                            spinner_text = (
                                "Generating a source-cited answer with local Phi-4-mini..."
                            )

                        if generator_factory is not None:
                            with st.spinner(spinner_text):
                                generator = generator_factory()
                                generation_kwargs = {"max_sources": 5}

                                if identifier_corpus is not None:
                                    generation_kwargs["identifier_corpus"] = identifier_corpus

                                answer = generator.generate(
                                    query,
                                    result["results"],
                                    matter["workspace_id"],
                                    **generation_kwargs,
                                )

                    except Exception as exc:
                        answer_error = f"{type(exc).__name__}: {exc}"
                st.session_state[state_key] = {
                    "retrieval": result,
                    "answer": answer,
                    "answer_error": answer_error,
                    "answer_provider": answer_provider_label,
                }
            except Exception as exc:
                st.error(f"Search failed: {type(exc).__name__}: {exc}")
                st.session_state.pop(state_key, None)

    state = st.session_state.get(state_key)
    if not state:
        st.info("Search becomes available after at least one document has been indexed.")
        return

    result = state["retrieval"]
    st.caption(
        f"Query: {result['query']} · {result['hybrid_candidate_count']} hybrid candidates · "
        f"{len(result['results'])} reranked passages"
    )
    if state["answer"]:
        _render_answer(st, state["answer"])
    elif state["answer_error"]:
        provider_label = state.get("answer_provider") or "Selected provider"
        st.error(f"Answer generation not completed ({provider_label}): {state['answer_error']}")
        st.info(
            "No automatic provider fallback was attempted. "
            "Retrieved evidence is still available below."
        )

    evidence_heading = (
        "Top hybrid-retrieved passages (preview)"
        if state["answer"] and state["answer"].get("identifier_lookup")
        else "Inspect retrieved evidence passages"
    )
    with st.expander(evidence_heading, expanded=not bool(state["answer"])):
        for rank, item in enumerate(result["results"], 1):
            filename = item.get("source_filename") or item.get("document_title") or "Unknown document"
            page_start = item.get("page_start", "Unknown")
            page_end = item.get("page_end", page_start)
            page_label = str(page_start) if page_start == page_end else f"{page_start}–{page_end}"
            quality = _quality_metadata(item)
            is_flagged = quality.get("status") == "flagged"
            with st.expander(
                f"#{rank} · {filename} · Page {page_label}" + (" · FLAGGED" if is_flagged else ""),
                expanded=rank == 1 and not state["answer"],
            ):
                if quality.get("search_warning"):
                    st.warning(quality["search_warning"])
                if quality.get("quality_extraction_verification"):
                    verification = quality["quality_extraction_verification"]
                    st.caption(
                        "Extraction cross-check: "
                        f"{verification.get('severity', 'unknown')} · "
                        f"flags: {', '.join(verification.get('flags') or []) or 'none'}"
                    )
                retrieval_text = str(item.get("text", ""))
                source_text = str(item.get("source_text") or retrieval_text)
                if source_text != retrieval_text:
                    st.markdown("**Table-aware context supplied to retrieval and the answer model**")
                    st.text(retrieval_text)
                    st.markdown("**Exact source text**")
                    st.text(source_text)
                    st.caption(
                        "Column labels are paired with their source cell values for retrieval; the exact source text and page offsets remain unchanged."
                    )
                else:
                    st.text(retrieval_text)
                st.caption(f"Chunk: {item.get('chunk_id')} · Reranker rank: {item.get('reranker_rank', rank)}")
                with st.expander("Retrieval diagnostics"):
                    st.write(f"Dense rank: {item.get('dense_rank', 'Not available')}")
                    st.write(f"BM25 rank: {item.get('bm25_rank', 'Not available')}")
                    st.write(f"RRF score: {item.get('rrf_score', 'Not available')}")
                    st.write(f"Cross-encoder score: {item.get('cross_encoder_score', 'Not available')} (raw logit, not a probability)")
