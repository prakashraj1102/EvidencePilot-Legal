from evidencepilot.legal_answer_generation import _is_chronology_query, _reliability_retry_reasons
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
