import json

import pytest

from evidencepilot.legal_answer_generation import (
    LocalAnswerError,
    SYSTEM_PROMPT,
    validate_model_output,
)

PROMPT = " ".join(SYSTEM_PROMPT.split())


def test_prompt_distinguishes_receipt_issue_and_payment_received_dates():
    assert "receipt issue date" in PROMPT
    assert "payment received date" in PROMPT
    assert "Never use" in PROMPT


def test_prompt_requires_actual_values_and_all_requested_parts():
    assert "INCLUDE THE VALUES IN THE ANSWER" in PROMPT
    assert "actual value" in PROMPT


def test_prompt_requires_amendment_effect_and_unchanged_rate_values():
    assert "STATE THE AMENDMENT'S EFFECT" in PROMPT
    assert "actual rate" in PROMPT


def test_prompt_requires_event_date_pairs_in_chronologies():
    assert "CHRONOLOGY MUST CONTAIN EVENT-DATE PAIRS" in PROMPT
    assert "sort those pairs" in PROMPT


def test_insufficient_answer_with_claims_is_suppressed_to_clean_abstention():
    raw = json.dumps({
        "claims": [{"text": "Ms. Kavya Sharma", "source_ids": ["S1", "S2"]}],
        "insufficient_evidence": True,
        "insufficiency_reason": "The witness identity is not stated.",
    })

    answer = validate_model_output(raw, {"S1", "S2"})

    assert answer["claims"] == []
    assert answer["insufficient_evidence"] is True
    assert answer["citation_ids_used"] == []
    assert any("suppressed" in warning for warning in answer["response_warnings"])


def test_clean_abstention_remains_clean():
    raw = json.dumps({
        "claims": [],
        "insufficient_evidence": True,
        "insufficiency_reason": "The requested field is not stated.",
    })

    answer = validate_model_output(raw, {"S1"})

    assert answer["claims"] == []
    assert answer["citation_ids_used"] == []
    assert answer["insufficient_evidence"] is True


def test_sufficient_supported_answer_keeps_its_claim_and_citation():
    raw = json.dumps({
        "claims": [{"text": "The due date is 20 February 2026.", "source_ids": ["S1"]}],
        "insufficient_evidence": False,
        "insufficiency_reason": "",
    })

    answer = validate_model_output(raw, {"S1"})

    assert answer["claims"] == [
        {"text": "The due date is 20 February 2026.", "source_ids": ["S1"]}
    ]
    assert answer["citation_ids_used"] == ["S1"]
    assert answer["insufficient_evidence"] is False


def test_insufficient_answer_still_requires_a_reason():
    raw = json.dumps({
        "claims": [],
        "insufficient_evidence": True,
        "insufficiency_reason": "",
    })

    with pytest.raises(LocalAnswerError, match="without explaining why"):
        validate_model_output(raw, {"S1"})
