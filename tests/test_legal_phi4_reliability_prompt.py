from evidencepilot.legal_answer_generation import SYSTEM_PROMPT


def test_prompt_requires_explicit_values_for_requested_fields():
    assert "ANSWER WITH VALUES, NOT LABELS" in SYSTEM_PROMPT
    assert "Never return" in SYSTEM_PROMPT


def test_prompt_distinguishes_receipt_issue_and_received_dates():
    assert "receipt issue date" in SYSTEM_PROMPT
    assert "payment received date" in SYSTEM_PROMPT


def test_prompt_handles_amendments_and_unchanged_terms():
    assert "READ AMENDMENTS PRECISELY" in SYSTEM_PROMPT
    assert "remain unchanged" in SYSTEM_PROMPT


def test_prompt_requires_date_comparison_for_deadlines():
    assert "COMPARE DATES BEFORE CONCLUDING" in SYSTEM_PROMPT
    assert "calendar dates" in SYSTEM_PROMPT


def test_prompt_prevents_inventing_witness_identity():
    assert "DO NOT INFER A PERSON'S ROLE" in SYSTEM_PROMPT
    assert "empty claims array" in SYSTEM_PROMPT


def test_prompt_requires_cited_claims_or_clean_abstention():
    assert "ABSTAIN CLEANLY WHEN EVIDENCE IS MISSING" in SYSTEM_PROMPT
    assert "claims=[]" in SYSTEM_PROMPT


def test_prompt_preserves_table_row_associations():
    assert "TABLE ROW ASSOCIATION" in SYSTEM_PROMPT
    assert "same row" in SYSTEM_PROMPT
