from evidencepilot.legal_answer_generation import (
    _build_explicit_outstanding_balance_answer,
    _build_explicit_total_received_answer,
    _build_explicit_daily_late_charge_answer,
    _build_explicit_unchanged_charge_answer,
    _build_explicit_deadline_comparison_answer,
    _is_chronology_query,
    _reliability_retry_reasons,
    _refine_structured_field_citations,
    _refine_structured_monetary_citations,
)
from evidencepilot.legal_retrieval import _chronology_subqueries


def _source(source_id, text):
    return {"source_id": source_id, "text": text}


def test_abstention_reason_with_supported_rate_triggers_retry():
    answer = {
        "claims": [],
        "insufficient_evidence": True,
        "insufficiency_reason": "The original late payment charge rate remains unchanged at 0.05% per calendar day.",
    }
    sources = [_source("S1", "The original late payment charge remains unchanged at 0.05% per calendar day, subject to a 10-day cap.")]
    assert any("insufficiency_reason" in reason for reason in _reliability_retry_reasons("Did Amendment No. 1 change the late-payment charge rate?", answer, sources))


def test_amendment_precedence_omission_triggers_retry():
    answer = {"claims": [{"text": "Original deadline: 15 March 2026. Revised deadline: 18 March 2026.", "source_ids": ["S1"]}], "insufficient_evidence": False, "insufficiency_reason": ""}
    sources = [_source("S1", "If an original term conflicts with this Amendment No. 1, this Amendment No. 1 prevails. Original term: 15 March 2026. Revised term: 18 March 2026.")]
    assert any("priority" in reason for reason in _reliability_retry_reasons("What were the original and revised dates, and which one applies?", answer, sources))


def test_deadline_fallback_selects_amended_date_and_cites_both_fields():
    query = (
        "Was the final balance received by the amended deadline? "
        "Explain using the due date and receipt date."
    )
    sources = [
        {
            "source_id": "S1",
            "document_title": "Amendment No. 1 to Sale Agreement",
            "section_title": "1. Revised Dates",
            "text": (
                "Original final balance due date was 15 March 2026. "
                "Amended final balance due date was 18 March 2026."
            ),
        },
        {
            "source_id": "S2",
            "document_title": "Final Balance Payment Receipt",
            "source_filename": "04_final_payment_receipt.pdf",
            "text": (
                "Payment component: Final balance\n"
                "Date received: 19 March 2026"
            ),
        },
    ]

    answer = _build_explicit_deadline_comparison_answer(
        query, sources, {"S1", "S2"}
    )

    assert answer is not None
    claim = answer["claims"][0]
    assert "18 March 2026" in claim["text"]
    assert "19 March 2026" in claim["text"]
    assert "one day" in claim["text"]
    assert claim["source_ids"] == ["S1", "S2"]
    assert _reliability_retry_reasons(query, answer, sources) == []


def test_deadline_fallback_rejects_conflicting_amended_due_dates():
    query = "Was the final balance received by the amended deadline?"
    sources = [
        {
            "source_id": "S1",
            "document_title": "Amendment No. 1",
            "text": "Amended final balance due date was 18 March 2026.",
        },
        {
            "source_id": "S2",
            "document_title": "Amendment No. 2",
            "text": "Amended final balance due date was 20 March 2026.",
        },
        {
            "source_id": "S3",
            "document_title": "Final Balance Payment Receipt",
            "text": "Date received: 19 March 2026.",
        },
    ]

    assert _build_explicit_deadline_comparison_answer(
        query, sources, {"S1", "S2", "S3"}
    ) is None


def test_deadline_fallback_rejects_conflicting_receipt_dates():
    query = "Was the final balance received by the amended deadline?"
    sources = [
        {
            "source_id": "S1",
            "document_title": "Amendment No. 1",
            "text": "Amended final balance due date was 18 March 2026.",
        },
        {
            "source_id": "S2",
            "document_title": "Final Balance Payment Receipt",
            "text": "Date received: 19 March 2026.",
        },
        {
            "source_id": "S3",
            "document_title": "Final Balance Payment Receipt",
            "text": "Date received: 20 March 2026.",
        },
    ]

    assert _build_explicit_deadline_comparison_answer(
        query, sources, {"S1", "S2", "S3"}
    ) is None


def test_deadline_answer_that_reverses_dates_triggers_retry():
    answer = {"claims": [{"text": "The final balance was received by the amended deadline.", "source_ids": ["S1"]}], "insufficient_evidence": False, "insufficiency_reason": ""}
    sources = [_source("S1", "The amended final balance due date was 18 March 2026. The final balance was received on 19 March 2026, resulting in a delay of one calendar day.")]
    assert any("due date" in reason for reason in _reliability_retry_reasons("Was the final balance received by the amended deadline? Explain using the due date and receipt date.", answer, sources))


def test_receipt_issue_date_must_use_issue_passage_and_date():
    answer = {"claims": [{"text": "The initial payment receipt was issued on 10 January 2026.", "source_ids": ["S2"]}], "insufficient_evidence": False, "insufficiency_reason": ""}
    sources = [
        _source("S1", "This receipt is issued on 20 February 2026."),
        _source("S2", "Payment component: Booking advance. Date received: 10 January 2026."),
    ]
    assert any("receipt issue date" in reason for reason in _reliability_retry_reasons("On what date was the initial payment receipt issued?", answer, sources))


def test_chronology_labels_without_dates_trigger_retry_when_dates_available():
    answer = {"claims": [{"text": "Agreement. Amendment. Final payment. Handover. Late-charge waiver.", "source_ids": ["S1"]}], "insufficient_evidence": False, "insufficiency_reason": ""}
    sources = [_source("S1", "Agreement dated 10 January 2026. Amendment executed 10 March 2026. Final balance received 19 March 2026. Handover 22 March 2026. Waiver dated 24 March 2026.")]
    assert any("event/date pair" in reason for reason in _reliability_retry_reasons("Put these recorded events in chronological order: agreement, amendment, final payment, handover, and late-charge waiver.", answer, sources))


def test_chronology_queries_expand_to_event_specific_searches():
    query = "Put these recorded events in chronological order: agreement, amendment, final payment, handover, and late-charge waiver."
    subqueries = _chronology_subqueries(query)
    assert len(subqueries) == 5
    assert _is_chronology_query(query)


def test_normal_query_does_not_expand_retrieval_or_retry():
    query = "What amount was due for the second instalment?"
    assert _chronology_subqueries(query) == []
    answer = {"claims": [{"text": "INR 12,50,000.", "source_ids": ["S1"]}], "insufficient_evidence": False, "insufficiency_reason": ""}
    sources = [_source("S1", "Amount (INR): 12,50,000")]
    assert _reliability_retry_reasons(query, answer, sources) == []


# Regression tests for precise field and role consistency.

def test_property_address_cannot_be_replaced_by_seller_address():
    answer = {
        "claims": [{
            "text": "The property address is 12 Lotus Lane, Patna, Bihar 800001.",
            "source_ids": ["S1"],
        }],
        "insufficient_evidence": False,
        "insufficiency_reason": "",
    }
    sources = [_source(
        "S1",
        "Seller address: 12 Lotus Lane, Patna, Bihar 800001\n"
        "Buyer address: 8 Lake Road, Muzaffarpur, Bihar 842001\n"
        "Property address: 42 River View Road, Patna, Bihar 800001",
    )]
    reasons = _reliability_retry_reasons("What is the property address?", answer, sources)
    assert any("property address" in reason.lower() for reason in reasons)


def test_correct_property_address_does_not_trigger_retry():
    answer = {
        "claims": [{
            "text": "The property address is 42 River View Road, Patna, Bihar 800001.",
            "source_ids": ["S1"],
        }],
        "insufficient_evidence": False,
        "insufficiency_reason": "",
    }
    sources = [_source(
        "S1",
        "Seller address: 12 Lotus Lane, Patna, Bihar 800001\n"
        "Property address: 42 River View Road, Patna, Bihar 800001",
    )]
    assert _reliability_retry_reasons("What is the property address?", answer, sources) == []


def test_witness_role_is_not_inferred_from_seller_name():
    answer = {
        "claims": [{
            "text": "The witness was Ms. Kavya Sharma.",
            "source_ids": ["S1"],
        }],
        "insufficient_evidence": False,
        "insufficiency_reason": "",
    }
    sources = [_source("S1", "Seller: Ms. Kavya Sharma.")]
    reasons = _reliability_retry_reasons(
        "Who was the witness to the agreement signing?", answer, sources
    )
    assert any("does not identify a witness" in reason.lower() for reason in reasons)


def test_explicit_witness_label_does_not_trigger_retry():
    answer = {
        "claims": [{
            "text": "The witness was Ms. Kavya Sharma.",
            "source_ids": ["S1"],
        }],
        "insufficient_evidence": False,
        "insufficiency_reason": "",
    }
    sources = [_source("S1", "Witness: Ms. Kavya Sharma.")]
    assert _reliability_retry_reasons(
        "Who was the witness to the agreement signing?", answer, sources
    ) == []


def test_explicit_outstanding_balance_prevents_incorrect_abstention():
    answer = {
        "claims": [],
        "insufficient_evidence": True,
        "insufficiency_reason": "The amount is not stated in the supplied evidence.",
    }
    sources = [_source(
        "S1", "The outstanding balance after this receipt is INR 31,00,000."
    )]
    reasons = _reliability_retry_reasons(
        "What was the outstanding sale balance after the initial receipt?",
        answer,
        sources,
    )
    assert any("INR 3100000" in reason for reason in reasons)


def test_correct_outstanding_balance_does_not_trigger_retry():
    answer = {
        "claims": [{
            "text": "The outstanding balance was INR 31,00,000.",
            "source_ids": ["S1"],
        }],
        "insufficient_evidence": False,
        "insufficiency_reason": "",
    }
    sources = [_source(
        "S1", "The outstanding balance after this receipt is INR 31,00,000."
    )]
    assert _reliability_retry_reasons(
        "What was the outstanding sale balance after the initial receipt?",
        answer,
        sources,
    ) == []


def test_explicitly_unchanged_charge_cannot_be_reported_as_changed():
    answer = {
        "claims": [{
            "text": "Amendment No. 1 changed the late-payment charge rate.",
            "source_ids": ["S1"],
        }],
        "insufficient_evidence": False,
        "insufficiency_reason": "",
    }
    sources = [_source(
        "S1",
        "The original late payment charge remains unchanged at 0.05% per calendar day.",
    )]
    reasons = _reliability_retry_reasons(
        "Did Amendment No. 1 change the late-payment charge rate?",
        answer,
        sources,
    )
    assert any("explicitly says" in reason.lower() for reason in reasons)


def test_unchanged_charge_answer_does_not_trigger_retry():
    answer = {
        "claims": [{
            "text": "The late-payment charge remains unchanged at 0.05% per calendar day.",
            "source_ids": ["S1"],
        }],
        "insufficient_evidence": False,
        "insufficiency_reason": "",
    }
    sources = [_source(
        "S1",
        "The original late payment charge remains unchanged at 0.05% per calendar day.",
    )]
    assert _reliability_retry_reasons(
        "Did Amendment No. 1 change the late-payment charge rate?",
        answer,
        sources,
    ) == []


def test_property_address_field_value_layout_is_recognised():
    answer = {
        "claims": [{"text": "12 Lotus Lane, Patna, Bihar 800001.", "source_ids": ["S1"]}],
        "insufficient_evidence": False,
        "insufficiency_reason": "",
    }
    sources = [_source(
        "S1",
        "Field: Seller address\nValue: 12 Lotus Lane, Patna, Bihar 800001\n"
        "Field: Property address\nValue: 42 River View Road, Patna, Bihar 800001",
    )]
    reasons = _reliability_retry_reasons(
        "What is the full address of the property being sold?", answer, sources
    )
    assert any("property address" in reason.lower() for reason in reasons)


def test_initial_receipt_balance_is_selected_over_later_final_balance():
    answer = {
        "claims": [],
        "insufficient_evidence": True,
        "insufficiency_reason": "The balance is not reported.",
    }
    sources = [
        {
            **_source("S1", "The outstanding sale balance is INR 0 as at 19 March 2026."),
            "document_title": "Final Balance Payment Receipt",
            "source_filename": "04_final_payment_receipt.pdf",
        },
        {
            **_source("S2", "The outstanding balance after this receipt is INR 31,00,000."),
            "document_title": "Initial Payment Receipt and Account Summary",
            "source_filename": "03_initial_payment_receipt.pdf",
        },
    ]
    reasons = _reliability_retry_reasons(
        "What outstanding sale balance did the initial receipt report?", answer, sources
    )
    assert any("INR 3100000" in reason for reason in reasons)


def test_final_receipt_balance_is_selected_over_initial_balance():
    answer = {
        "claims": [{
            "text": "The final receipt was issued on 19 March 2026.",
            "source_ids": ["S1"],
        }],
        "insufficient_evidence": False,
        "insufficiency_reason": "",
    }
    sources = [
        {
            **_source("S1", "The outstanding sale balance is INR 0 as at 19 March 2026."),
            "document_title": "Final Balance Payment Receipt",
            "source_filename": "04_final_payment_receipt.pdf",
        },
        {
            **_source("S2", "The outstanding balance after this receipt is INR 31,00,000."),
            "document_title": "Initial Payment Receipt and Account Summary",
            "source_filename": "03_initial_payment_receipt.pdf",
        },
    ]
    reasons = _reliability_retry_reasons(
        "After the final receipt was issued, what sale balance remained outstanding?",
        answer,
        sources,
    )
    assert any("INR 0" in reason for reason in reasons)


def test_correct_final_receipt_zero_balance_does_not_trigger_retry():
    answer = {
        "claims": [{
            "text": "The outstanding sale balance after the final receipt was INR 0.",
            "source_ids": ["S1"],
        }],
        "insufficient_evidence": False,
        "insufficiency_reason": "",
    }
    sources = [
        {
            **_source("S1", "The outstanding sale balance is INR 0 as at 19 March 2026."),
            "document_title": "Final Balance Payment Receipt",
            "source_filename": "04_final_payment_receipt.pdf",
        },
        {
            **_source("S2", "The outstanding balance after this receipt is INR 31,00,000."),
            "document_title": "Initial Payment Receipt and Account Summary",
            "source_filename": "03_initial_payment_receipt.pdf",
        },
    ]
    assert _reliability_retry_reasons(
        "After the final receipt was issued, what sale balance remained outstanding?",
        answer,
        sources,
    ) == []


def test_deterministic_balance_fallback_uses_matching_receipt_and_citations():
    sources = [
        {
            "source_id": "S1",
            "document_title": "Final Balance Payment Receipt",
            "source_filename": "04_final_payment_receipt.pdf",
            "text": (
                "The Seller confirms that the final balance payment has been received "
                "and that the outstanding sale balance is INR 0 as at 19 March 2026."
            ),
        },
        {
            "source_id": "S2",
            "document_title": "Initial Payment Receipt and Account Summary",
            "source_filename": "03_initial_payment_receipt.pdf",
            "text": "The outstanding balance after this receipt is INR 31,00,000.",
        },
        {
            "source_id": "S3",
            "document_title": "Final Balance Payment Receipt",
            "source_filename": "04_final_payment_receipt.pdf",
            "text": (
                "Section: Final Balance Payment Receipt\n"
                "Description: Outstanding sale balance\n"
                "Date received: As at 19 March 2026\n"
                "Amount (INR): 0"
            ),
        },
    ]

    answer = _build_explicit_outstanding_balance_answer(
        "After the final receipt was issued, what sale balance remained outstanding?",
        sources,
        {"S1", "S2", "S3"},
    )

    assert answer is not None
    assert "INR 0" in answer["claims"][0]["text"]
    assert answer["claims"][0]["source_ids"] == ["S1", "S3"]
    assert answer["insufficient_evidence"] is False


def test_deterministic_balance_fallback_rejects_conflicting_amounts():
    sources = [
        {
            "source_id": "S1",
            "document_title": "Final Balance Payment Receipt",
            "source_filename": "04_final_payment_receipt.pdf",
            "text": "The outstanding sale balance is INR 0.",
        },
        {
            "source_id": "S2",
            "document_title": "Final Balance Payment Receipt",
            "source_filename": "04_final_payment_receipt.pdf",
            "text": "The outstanding sale balance is INR 5,000.",
        },
    ]

    assert _build_explicit_outstanding_balance_answer(
        "After the final receipt, what outstanding balance remained?",
        sources,
        {"S1", "S2"},
    ) is None


def test_deterministic_balance_fallback_requires_receipt_stage_metadata():
    sources = [{
        "source_id": "S1",
        "text": "The outstanding sale balance is INR 0.",
    }]

    assert _build_explicit_outstanding_balance_answer(
        "After the final receipt, what outstanding balance remained?",
        sources,
        {"S1"},
    ) is None


def test_balance_question_does_not_trigger_receipt_issue_date_check():
    query = "After the final receipt was issued, what sale balance remained outstanding?"
    answer = {
        "claims": [{
            "text": "The outstanding sale balance was INR 0.",
            "source_ids": ["S1"],
        }],
        "insufficient_evidence": False,
        "insufficiency_reason": "",
    }
    sources = [_source(
        "S1",
        "This receipt is issued on 19 March 2026. "
        "The outstanding sale balance is INR 0.",
    )]

    reasons = _reliability_retry_reasons(query, answer, sources)

    assert not any("receipt issue date" in reason.lower() for reason in reasons)
    assert reasons == []


def test_unchanged_charge_fallback_extracts_complete_explicit_clause():
    sources = [_source(
        "S1",
        "The original late payment charge remains unchanged at "
        "0.05% of the overdue instalment per calendar day, "
        "subject to the original 10-day cap. The Seller may waive the charge "
        "through a separate signed written instrument.",
    )]

    answer = _build_explicit_unchanged_charge_answer(
        "Did Amendment No. 1 change the late-payment charge rate?",
        sources,
        {"S1"},
    )

    assert answer is not None
    claim = answer["claims"][0]
    assert claim["text"].startswith("No.")
    assert "0.05%" in claim["text"]
    assert "per calendar day" in claim["text"]
    assert "10-day cap" in claim["text"]
    assert claim["source_ids"] == ["S1"]
    assert answer["insufficient_evidence"] is False
    assert _reliability_retry_reasons(
        "Did Amendment No. 1 change the late-payment charge rate?",
        answer,
        sources,
    ) == []


def test_unchanged_charge_fallback_rejects_conflicting_explicit_clauses():
    sources = [
        _source(
            "S1",
            "The original late payment charge remains unchanged at "
            "0.05% of the overdue instalment per calendar day, "
            "subject to the original 10-day cap.",
        ),
        _source(
            "S2",
            "The original late payment charge remains unchanged at "
            "0.04% of the overdue instalment per calendar day, "
            "subject to the original 10-day cap.",
        ),
    ]

    assert _build_explicit_unchanged_charge_answer(
        "Did Amendment No. 1 change the late-payment charge rate?",
        sources,
        {"S1", "S2"},
    ) is None


def test_structured_field_citation_refinement_keeps_exact_seller_source():
    answer = {
        "claims": [{
            "text": "Ms. Kavya Sharma",
            "source_ids": ["S1", "S2", "S3", "S4", "S5"],
        }],
        "citation_ids_used": ["S1", "S2", "S3", "S4", "S5"],
        "semantic_support_checked": False,
        "insufficient_evidence": False,
    }
    sources = [
        _source(
            "S1",
            "Field: Seller\nValue: Ms. Kavya Sharma",
        ),
        _source("S2", "The agreement is between the Seller and Buyer."),
        _source("S3", "The Seller agrees to transfer the property."),
        _source("S4", "Amendment executed by Ms. Kavya Sharma (Seller)."),
        _source("S5", "The Seller remains Ms. Kavya Sharma."),
    ]

    result = _refine_structured_field_citations(
        "Who is identified as the seller in the sale agreement?",
        answer,
        sources,
    )

    assert result["claims"][0]["source_ids"] == ["S1"]
    assert result["citation_ids_used"] == ["S1"]
    assert result["citation_refinement"]["field_label"] == "Seller"
    assert result["citation_refinement"]["removed_source_ids"] == [
        "S2", "S3", "S4", "S5"
    ]
    assert result["semantic_support_checked"] is False
    assert answer["claims"][0]["source_ids"] == ["S1", "S2", "S3", "S4", "S5"]


def test_structured_field_refinement_prefers_specific_address_field():
    answer = {
        "claims": [{
            "text": "12 Lotus Lane, Patna, Bihar 800001",
            "source_ids": ["S1", "S2"],
        }],
        "citation_ids_used": ["S1", "S2"],
        "insufficient_evidence": False,
    }
    sources = [
        _source("S1", "Field: Seller\nValue: Ms. Kavya Sharma"),
        _source(
            "S2",
            "Field: Seller address\n"
            "Value: 12 Lotus Lane, Patna, Bihar 800001",
        ),
    ]

    result = _refine_structured_field_citations(
        "What is the seller's address?",
        answer,
        sources,
    )

    assert result["claims"][0]["source_ids"] == ["S2"]
    assert result["citation_refinement"]["field_label"] == "Seller address"



def test_structured_field_refinement_preserves_identifier_punctuation():
    answer = {
        "claims": [{
            "text": "The property reference is PROP-DEMO-042.",
            "source_ids": ["S1", "S2"],
        }],
        "citation_ids_used": ["S1", "S2"],
        "insufficient_evidence": False,
    }

    sources = [
        _source("S1", "Field: Property reference\\nValue: PROP-DEMO-042"),
        _source("S2", "Field: Property reference\\nValue: PROP DEMO 042"),
    ]

    result = _refine_structured_field_citations(
        "What is the property reference?",
        answer,
        sources,
    )

    assert result is answer

def test_structured_field_refinement_skips_conflicting_values():
    answer = {
        "claims": [{
            "text": "Ms. Kavya Sharma",
            "source_ids": ["S1", "S2"],
        }],
        "citation_ids_used": ["S1", "S2"],
        "insufficient_evidence": False,
    }
    sources = [
        _source("S1", "Field: Seller\nValue: Ms. Kavya Sharma"),
        _source("S2", "Field: Seller\nValue: Ms. Arjun Mehta"),
    ]

    result = _refine_structured_field_citations(
        "Who is the seller?",
        answer,
        sources,
    )

    assert result is answer
    assert result["claims"][0]["source_ids"] == ["S1", "S2"]


def test_structured_field_refinement_skips_prose_and_cross_document_questions():
    answer = {
        "claims": [{
            "text": "Ms. Kavya Sharma",
            "source_ids": ["S1", "S2"],
        }],
        "citation_ids_used": ["S1", "S2"],
        "insufficient_evidence": False,
    }
    prose_sources = [
        _source("S1", "The Seller is Ms. Kavya Sharma."),
        _source("S2", "The Seller remains Ms. Kavya Sharma."),
    ]

    prose_result = _refine_structured_field_citations(
        "Who is the seller?",
        answer,
        prose_sources,
    )
    assert prose_result is answer

    structured_sources = [
        _source("S1", "Field: Seller\nValue: Ms. Kavya Sharma"),
        _source("S2", "The amendment confirms the seller's identity."),
    ]

    comparison_result = _refine_structured_field_citations(
        "Compare the seller in the sale agreement and the amendment.",
        answer,
        structured_sources,
    )
    assert comparison_result is answer


def test_structured_monetary_citations_select_exact_amount_sources():
    answer = {
        "claims": [
            {
                "text": "Initial amount received (INR): 17,50,000",
                "source_ids": ["S2", "S3"],
            },
            {
                "text": "Final amount received (INR): 31,00,000",
                "source_ids": ["S4"],
            },
            {
                "text": "Total amount received (INR): 48,50,000",
                "source_ids": ["S2", "S5"],
            },
        ],
        "citation_ids_used": ["S2", "S3", "S4", "S5"],
        "insufficient_evidence": False,
    }
    sources = [
        _source(
            "S1",
            "Description: Final balance payment\n"
            "Amount (INR): 31,00,000\n"
            "Description: Cumulative payments received\n"
            "Amount (INR): 48,50,000",
        ),
        _source(
            "S2",
            "Description: Total received\n"
            "Amount (INR): 17,50,000",
        ),
        _source(
            "S3",
            "The initial receipt records INR 17,50,000.",
        ),
        _source(
            "S4",
            "The Seller confirms final payment was received.",
        ),
        _source(
            "S5",
            "The final receipt was issued by the Seller.",
        ),
    ]

    result = _refine_structured_monetary_citations(
        "Add the amounts in the initial and final receipts. "
        "What total amount had the seller received?",
        answer,
        sources,
    )

    assert [claim["source_ids"] for claim in result["claims"]] == [
        ["S2"], ["S1"], ["S1"]
    ]
    assert result["citation_ids_used"] == ["S1", "S2"]
    assert result["monetary_citation_refinement"]["applied"] is True
    assert len(result["monetary_citation_refinement"]["claims"]) == 3
    assert answer["claims"][1]["source_ids"] == ["S4"]


def test_structured_monetary_refinement_preserves_computed_amount_citations():
    answer = {
        "claims": [{
            "text": "The calculated total is INR 48,50,000.",
            "source_ids": ["S1", "S2"],
        }],
        "citation_ids_used": ["S1", "S2"],
        "insufficient_evidence": False,
    }
    sources = [
        _source("S1", "Initial receipt amount: INR 17,50,000."),
        _source("S2", "Final payment amount: INR 31,00,000."),
    ]

    result = _refine_structured_monetary_citations(
        "Add the amounts in the initial and final receipts. "
        "What total amount had the seller received?",
        answer,
        sources,
    )

    assert result is answer


def test_structured_monetary_refinement_skips_ambiguous_sources():
    answer = {
        "claims": [{
            "text": "The amount received was INR 17,50,000.",
            "source_ids": ["S1", "S2"],
        }],
        "citation_ids_used": ["S1", "S2"],
        "insufficient_evidence": False,
    }
    sources = [
        _source("S1", "Amount (INR): 17,50,000"),
        _source("S2", "Amount (INR): 17,50,000"),
    ]

    result = _refine_structured_monetary_citations(
        "Add the amounts in the initial and final receipts. "
        "What total amount had the seller received?",
        answer,
        sources,
    )

    assert result is answer


def test_structured_monetary_refinement_skips_outstanding_balance_queries():
    query = (
        "After the final receipt was issued, "
        "what sale balance remained outstanding?"
    )
    answer = {
        "claims": [{
            "text": "The outstanding sale balance was INR 0.",
            "source_ids": ["S1", "S3"],
        }],
        "citation_ids_used": ["S1", "S3"],
        "insufficient_evidence": False,
    }
    sources = [
        _source(
            "S1",
            "The Seller confirms that the final balance payment has been received. "
            "The outstanding sale balance is INR 0 as at 19 March 2026.",
        ),
        _source(
            "S3",
            "Section: Final Balance Payment Receipt\n"
            "Description: Outstanding sale balance\n"
            "Amount (INR): 0",
        ),
    ]

    result = _refine_structured_monetary_citations(query, answer, sources)

    assert result is answer
    assert result["claims"][0]["source_ids"] == ["S1", "S3"]



def test_explicit_total_received_answer_matches_initial_receipt_date():
    query = (
        "How much had the seller received in total by 20 February 2026, "
        "according to the initial receipt?"
    )
    sources = [{
        "source_id": "S1",
        "document_title": "Initial Payment Receipt and Account Summary",
        "source_filename": "03_initial_payment_receipt.pdf",
        "section": "Initial Payment Receipt and Account Summary",
        "text": (
            "Section: Initial Payment Receipt and Account Summary\n"
            "Payment component: Total received\n"
            "Date received: As at 20 February 2026\n"
            "Amount (INR): 17,50,000"
        ),
    }]

    answer = _build_explicit_total_received_answer(query, sources, {"S1"})

    assert answer is not None
    assert "INR 17,50,000" in answer["claims"][0]["text"]
    assert answer["claims"][0]["source_ids"] == ["S1"]
    assert answer["insufficient_evidence"] is False


def test_explicit_total_received_answer_rejects_wrong_receipt_stage():
    query = (
        "How much had the seller received in total by 20 February 2026, "
        "according to the initial receipt?"
    )
    sources = [{
        "source_id": "S1",
        "document_title": "Final Balance Payment Receipt",
        "source_filename": "04_final_payment_receipt.pdf",
        "section": "Final Balance Payment Receipt",
        "text": (
            "Payment component: Total received\n"
            "Date received: As at 20 February 2026\n"
            "Amount (INR): 17,50,000"
        ),
    }]

    assert _build_explicit_total_received_answer(query, sources, {"S1"}) is None


def test_explicit_daily_late_charge_is_verified_with_decimal():
    query = (
        "Using the contract rate, calculate one day's late charge "
        "on INR 31,00,000 at 0.05% per day."
    )
    sources = [_source(
        "S1",
        "Calculation item: Overdue amount\n"
        "Value: INR 31,00,000\n\n"
        "Calculation item: Daily late charge rate\n"
        "Value: 0.05%\n\n"
        "Calculation item: Delay period\n"
        "Value: 1 calendar day\n\n"
        "Calculation item: Calculated late payment charge\n"
        "Value: INR 1,550",
    )]

    answer = _build_explicit_daily_late_charge_answer(query, sources, {"S1"})

    assert answer is not None
    assert "INR 1,550" in answer["claims"][0]["text"]
    assert answer["claims"][0]["source_ids"] == ["S1"]
    assert answer["insufficient_evidence"] is False


def test_explicit_daily_late_charge_rejects_inconsistent_recorded_amount():
    query = (
        "Using the contract rate, calculate one day's late charge "
        "on INR 31,00,000 at 0.05% per day."
    )
    sources = [_source(
        "S1",
        "Calculation item: Overdue amount\n"
        "Value: INR 31,00,000\n\n"
        "Calculation item: Daily late charge rate\n"
        "Value: 0.05%\n\n"
        "Calculation item: Delay period\n"
        "Value: 1 calendar day\n\n"
        "Calculation item: Calculated late payment charge\n"
        "Value: INR 155",
    )]

    assert _build_explicit_daily_late_charge_answer(query, sources, {"S1"}) is None


def test_daily_late_charge_builder_does_not_capture_waiver_amount_questions():
    query = "What amount of late-payment charge did the seller waive in writing?"
    sources = [_source(
        "S1",
        "Calculation item: Overdue amount\n"
        "Value: INR 31,00,000\n\n"
        "Calculation item: Daily late charge rate\n"
        "Value: 0.05%\n\n"
        "Calculation item: Delay period\n"
        "Value: 1 calendar day\n\n"
        "Calculation item: Calculated late payment charge\n"
        "Value: INR 1,550",
    )]

    assert _build_explicit_daily_late_charge_answer(query, sources, {"S1"}) is None


def test_daily_charge_rejects_fields_split_across_sources():
    query = (
        "Using the contract rate, calculate one day's late charge "
        "on INR 31,00,000 at 0.05% per day."
    )
    sources = [
        _source(
            "S1",
            "Calculation item: Overdue amount\\n"
            "Value: INR 31,00,000\\n\\n"
            "Calculation item: Daily late charge rate\\n"
            "Value: 0.05%",
        ),
        _source(
            "S2",
            "Calculation item: Delay period\\n"
            "Value: 1 calendar day\\n\\n"
            "Calculation item: Calculated late payment charge\\n"
            "Value: INR 1,550",
        ),
    ]

    assert _build_explicit_daily_late_charge_answer(
        query, sources, {"S1", "S2"}
    ) is None
