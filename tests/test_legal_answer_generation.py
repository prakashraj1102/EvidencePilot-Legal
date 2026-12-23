from __future__ import annotations

import json
import pytest

from evidencepilot.legal_answer_generation import (
    LocalAnswerError,
    LocalLegalAnswerGenerator,
    build_evidence_context,
    validate_model_output,
    _build_explicit_chronology_answer,
    _reliability_retry_reasons,
)

HASH = "a" * 64


def candidate(chunk="chunk-1", **extra):
    return {
        "chunk_id": chunk,
        "document_id": "doc-1",
        "source_sha256": HASH,
        "source_filename": "Agreement.pdf",
        "document_title": "Sale Agreement",
        "page_start": 2,
        "page_end": 2,
        "text": "Total sale consideration is INR 48,50,000.",
        **extra,
    }


class FakeResponse:
    def __init__(self, value):
        self.value = value

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return json.dumps(self.value).encode()


class FakeOpener:
    def __init__(self, response, *, model_installed=True):
        self.response = response
        self.model_installed = model_installed
        self.requests = []

    def open(self, request, timeout):
        self.requests.append((request, timeout))
        if request.full_url.endswith("/api/tags"):
            models = [{"name": "phi4-mini:3.8b"}] if self.model_installed else []
            return FakeResponse({"models": models})
        return FakeResponse(self.response)


def test_build_context_assigns_source_ids_and_preserves_quality_warning():
    row = candidate(automatic_review={"quality_assessment": {
        "status": "flagged", "search_warning": "Short passage retained.",
        "effective_indexing_eligible": True,
    }})
    sources, register = build_evidence_context("What is the price?", [row], "matter-1")
    assert sources[0]["source_id"] == "S1"
    assert sources[0]["quality_warning"] == "Short passage retained."
    assert register["S1"]["page_start"] == 2


def test_context_rejects_cross_matter_source():
    with pytest.raises(LocalAnswerError, match="different matter"):
        build_evidence_context("question", [candidate(workspace_id="other")], "matter-1")


def test_context_rejects_quarantined_chunk():
    row = candidate(automatic_review={"quality_assessment": {
        "status": "flagged", "effective_indexing_eligible": False,
    }})
    with pytest.raises(LocalAnswerError, match="Quarantined"):
        build_evidence_context("question", [row], "matter-1")


def test_context_rejects_bad_hash_and_page():
    with pytest.raises(LocalAnswerError, match="SHA-256"):
        build_evidence_context("question", [candidate(source_sha256="bad")], "matter-1")
    with pytest.raises(LocalAnswerError, match="page"):
        build_evidence_context("question", [candidate(page_start=0)], "matter-1")


def test_validate_model_output_rejects_unknown_source_id():
    raw = json.dumps({"claims": [{"text": "The price is X.", "source_ids": ["S2"]}],
                      "insufficient_evidence": False, "insufficiency_reason": ""})
    with pytest.raises(LocalAnswerError, match="unknown source IDs"):
        validate_model_output(raw, {"S1"})


def test_validate_model_output_requires_citation_for_each_claim():
    raw = json.dumps({"claims": [{"text": "The price is X.", "source_ids": []}],
                      "insufficient_evidence": False, "insufficiency_reason": ""})
    with pytest.raises(LocalAnswerError, match="at least one source ID"):
        validate_model_output(raw, {"S1"})


def test_validate_model_output_accepts_insufficient_evidence():
    raw = json.dumps({"claims": [], "insufficient_evidence": True,
                      "insufficiency_reason": "The notice date is absent."})
    answer = validate_model_output(raw, {"S1"})
    assert answer["insufficient_evidence"] is True


def test_generator_calls_only_loopback_and_returns_provenance():
    model_response = {
        "model": "phi4-mini:3.8b",
        "message": {"content": json.dumps({
            "claims": [{"text": "The sale consideration is INR 48,50,000.", "source_ids": ["S1"]}],
            "insufficient_evidence": False,
            "insufficiency_reason": "",
        })},
        "done_reason": "stop",
        "eval_count": 25,
        "eval_duration": 2_000_000_000,
        "load_duration": 100_000_000,
        "prompt_eval_count": 100,
    }
    opener = FakeOpener(model_response)
    generator = LocalLegalAnswerGenerator(opener=opener)
    result = generator.generate("What is the sale consideration?", [candidate()], "matter-1")
    assert result["claims"][0]["source_ids"] == ["S1"]
    assert result["source_register"]["S1"]["source_filename"] == "Agreement.pdf"
    assert result["external_api_used"] is False
    assert len(opener.requests) == 2
    assert all(request.full_url.startswith("http://127.0.0.1:11434/") for request, _ in opener.requests)
    payload = json.loads(opener.requests[1][0].data)
    assert payload["think"] is False
    assert payload["stream"] is False
    assert payload["format"]["type"] == "object"
    assert payload["options"]["num_predict"] == 384


def test_generator_uses_larger_output_budget_for_chronology(monkeypatch):
    monkeypatch.setattr(
        "evidencepilot.legal_answer_generation._reliability_retry_reasons",
        lambda *_args: [],
    )
    model_response = {
        "message": {"content": json.dumps({
            "claims": [{
                "text": "The event chronology is supported by the supplied evidence.",
                "source_ids": ["S1"],
            }],
            "insufficient_evidence": False,
            "insufficiency_reason": "",
        })},
        "done_reason": "stop",
        "eval_count": 50,
        "eval_duration": 1_000_000_000,
    }

    opener = FakeOpener(model_response)
    generator = LocalLegalAnswerGenerator(opener=opener)

    query = (
        "Put these recorded events in chronological order: "
        "agreement, amendment, final payment, handover, and late-charge waiver."
    )
    generator.generate(query, [candidate()], "matter-1")

    payload = json.loads(opener.requests[1][0].data)
    assert payload["options"]["num_predict"] == 768


def test_generator_rejects_truncated_output():
    opener = FakeOpener({
        "message": {"content": "{}"}, "done_reason": "length",
        "eval_count": 384, "eval_duration": 1_000_000_000,
    })
    generator = LocalLegalAnswerGenerator(opener=opener)
    with pytest.raises(LocalAnswerError, match="truncated"):
        generator.generate("What is the price?", [candidate()], "matter-1")


def test_generator_rejects_non_loopback_endpoint():
    with pytest.raises(ValueError, match="loopback"):
        LocalLegalAnswerGenerator(host="http://example.com:11434")


def test_generator_rejects_missing_local_model():
    opener = FakeOpener({}, model_installed=False)
    generator = LocalLegalAnswerGenerator(opener=opener)
    with pytest.raises(LocalAnswerError, match="not installed"):
        generator.generate("question", [candidate()], "matter-1")

def test_validate_model_output_keeps_claims_when_sufficient_reason_is_nonempty():
    raw = json.dumps({
        "claims": [{"text": "The total sale consideration is INR 48,50,000.", "source_ids": ["S1"]}],
        "insufficient_evidence": False,
        "insufficiency_reason": "The evidence is sufficient to answer the question.",
    })
    answer = validate_model_output(raw, {"S1"})
    assert answer["claims"][0]["text"].endswith("INR 48,50,000.")
    assert answer["insufficiency_reason"] == ""
    assert len(answer["response_warnings"]) == 1


def test_validate_model_output_empty_reason_when_sufficient_has_no_warning():
    raw = json.dumps({
        "claims": [{"text": "The completion date is 20 March 2026.", "source_ids": ["S1"]}],
        "insufficient_evidence": False,
        "insufficiency_reason": "",
    })
    answer = validate_model_output(raw, {"S1"})
    assert answer["response_warnings"] == []


def test_validate_model_output_partial_answer_keeps_reason():
    raw = json.dumps({
        "claims": [{"text": "The booking amount was INR 5,00,000.", "source_ids": ["S1"]}],
        "insufficient_evidence": True,
        "insufficiency_reason": "The date of the second payment is not available.",
    })
    answer = validate_model_output(raw, {"S1"})
    assert answer["insufficient_evidence"] is True
    assert answer["insufficiency_reason"] == "The date of the second payment is not available."

def test_generator_prompt_prioritizes_exact_question_and_role_names():
    model_response = {
        "message": {"content": json.dumps({
            "claims": [{"text": "The seller is Kavya Sharma.", "source_ids": ["S1"]}],
            "insufficient_evidence": False,
            "insufficiency_reason": "",
        })},
        "done_reason": "stop",
        "eval_count": 20,
        "eval_duration": 1_000_000_000,
    }
    opener = FakeOpener(model_response)
    generator = LocalLegalAnswerGenerator(opener=opener)
    generator.generate("Who is the seller?", [candidate()], "matter-1")
    payload = json.loads(opener.requests[1][0].data)
    prompt = payload["messages"][1]["content"]
    assert "Answer only what is asked" in prompt
    assert "actual person named under each role heading" in prompt


# Regression tests for the local generator's corrective retry.

class SequencedFakeOpener(FakeOpener):
    def __init__(self, responses):
        super().__init__({}, model_installed=True)
        self.responses = list(responses)

    def open(self, request, timeout):
        self.requests.append((request, timeout))
        if request.full_url.endswith("/api/tags"):
            return FakeResponse({"models": [{"name": "phi4-mini:3.8b"}]})
        if not self.responses:
            raise AssertionError("No fake model response remains.")
        return FakeResponse(self.responses.pop(0))


def _ollama_claim_response(claim_text):
    return {
        "model": "phi4-mini:3.8b",
        "message": {"content": json.dumps({
            "claims": [{"text": claim_text, "source_ids": ["S1"]}],
            "insufficient_evidence": False,
            "insufficiency_reason": "",
        })},
        "done_reason": "stop",
        "eval_count": 25,
        "eval_duration": 2_000_000_000,
        "load_duration": 100_000_000,
        "prompt_eval_count": 100,
    }


_PROPERTY_ADDRESS_EVIDENCE = (
    "Seller address: 12 Lotus Lane, Patna, Bihar 800001\n"
    "Buyer address: 8 Lake Road, Muzaffarpur, Bihar 842001\n"
    "Property address: 42 River View Road, Patna, Bihar 800001"
)


def test_local_generator_retries_and_corrects_wrong_address_field():
    opener = SequencedFakeOpener([
        _ollama_claim_response(
            "The property address is 12 Lotus Lane, Patna, Bihar 800001."
        ),
        _ollama_claim_response(
            "The property address is 42 River View Road, Patna, Bihar 800001."
        ),
    ])
    generator = LocalLegalAnswerGenerator(opener=opener)

    result = generator.generate(
        "What is the property address?",
        [candidate(text=_PROPERTY_ADDRESS_EVIDENCE)],
        "matter-1",
    )

    assert "42 River View Road" in result["claims"][0]["text"]
    assert any("corrected in one retry" in warning for warning in result["response_warnings"])
    assert len(opener.requests) == 3  # tags check, initial generation, corrective generation


def test_local_generator_rejects_wrong_address_field_if_retry_does_not_fix_it():
    wrong_answer = _ollama_claim_response(
        "The property address is 12 Lotus Lane, Patna, Bihar 800001."
    )
    opener = SequencedFakeOpener([wrong_answer, wrong_answer])
    generator = LocalLegalAnswerGenerator(opener=opener)

    with pytest.raises(LocalAnswerError, match="after one retry"):
        generator.generate(
            "What is the property address?",
            [candidate(text=_PROPERTY_ADDRESS_EVIDENCE)],
            "matter-1",
        )

    assert len(opener.requests) == 3


def test_local_generator_uses_balance_fallback_after_failed_corrective_retry():
    wrong_answer = _ollama_claim_response(
        "The issue date of the final receipt is 19 March 2026."
    )
    opener = SequencedFakeOpener([wrong_answer, wrong_answer])
    generator = LocalLegalAnswerGenerator(opener=opener)

    candidates = [
        candidate(
            "final-prose",
            document_title="Final Balance Payment Receipt",
            source_filename="04_final_payment_receipt.pdf",
            text=(
                "The Seller confirms that the final balance payment has been received "
                "and that the outstanding sale balance is INR 0 as at 19 March 2026."
            ),
        ),
        candidate(
            "initial-prose",
            document_title="Initial Payment Receipt and Account Summary",
            source_filename="03_initial_payment_receipt.pdf",
            text="The outstanding balance after this receipt is INR 31,00,000.",
        ),
        candidate(
            "final-table",
            document_title="Final Balance Payment Receipt",
            source_filename="04_final_payment_receipt.pdf",
            text=(
                "Section: Final Balance Payment Receipt\n"
                "Description: Outstanding sale balance\n"
                "Date received: As at 19 March 2026\n"
                "Amount (INR): 0"
            ),
        ),
    ]

    result = generator.generate(
        "After the final receipt was issued, what sale balance remained outstanding?",
        candidates,
        "matter-1",
    )

    claim = result["claims"][0]
    assert "INR 0" in claim["text"]
    assert claim["source_ids"] == ["S1", "S3"]
    assert any(
        "deterministic answer" in warning.lower()
        for warning in result["response_warnings"]
    )
    assert len(opener.requests) == 3  # tags check, initial generation, corrective generation


def test_local_generator_uses_explicit_unchanged_charge_fallback():
    wrong_answer = _ollama_claim_response(
        "Amendment No. 1 changed the late-payment charge rate."
    )
    opener = SequencedFakeOpener([wrong_answer, wrong_answer])
    generator = LocalLegalAnswerGenerator(opener=opener)

    amendment_clause = (
        "The original late payment charge remains unchanged at "
        "0.05% of the overdue instalment per calendar day, "
        "subject to the original 10-day cap."
    )

    result = generator.generate(
        "Did Amendment No. 1 change the late-payment charge rate?",
        [candidate(
            document_title="Amendment No. 1 to Sale and Purchase Agreement",
            source_filename="02_amendment_no_1.pdf",
            text=amendment_clause,
        )],
        "matter-1",
    )

    claim = result["claims"][0]
    assert claim["text"].startswith("No.")
    assert "0.05%" in claim["text"]
    assert "per calendar day" in claim["text"]
    assert "10-day cap" in claim["text"]
    assert claim["source_ids"] == ["S1"]
    assert any(
        "deterministic answer" in warning.lower()
        for warning in result["response_warnings"]
    )
    assert len(opener.requests) == 3


def test_local_generator_uses_explicit_deadline_fallback():
    wrong_answer = _ollama_claim_response(
        "The final balance was received by the amended deadline."
    )
    opener = SequencedFakeOpener([wrong_answer, wrong_answer])
    generator = LocalLegalAnswerGenerator(opener=opener)

    candidates = [
        candidate(
            "amended-deadline",
            document_title="Amendment No. 1 to Sale and Purchase Agreement",
            source_filename="02_amendment_no_1.pdf",
            text=(
                "Amended final balance due date was 18 March 2026."
            ),
        ),
        candidate(
            "final-receipt",
            document_title="Final Balance Payment Receipt",
            source_filename="04_final_payment_receipt.pdf",
            text=(
                "Payment component: Final balance\n"
                "Date received: 19 March 2026."
            ),
        ),
    ]

    result = generator.generate(
        "Was the final balance received by the amended deadline? "
        "Explain using the due date and receipt date.",
        candidates,
        "matter-1",
    )

    claim = result["claims"][0]
    assert "18 March 2026" in claim["text"]
    assert "19 March 2026" in claim["text"]
    assert "one day" in claim["text"]
    assert claim["source_ids"] == ["S1", "S2"]
    assert any(
        "deterministic answer" in warning.lower()
        for warning in result["response_warnings"]
    )
    assert len(opener.requests) == 3


def _chronology_query():
    return (
        "Put these recorded events in chronological order: "
        "agreement, amendment, final payment, handover, and late-charge waiver."
    )


def _chronology_candidates():
    return [
        candidate(
            "chron-agreement",
            document_title="Sale and Purchase Agreement",
            source_filename="01_sale_and_purchase_agreement.pdf",
            text=(
                "THIS SALE AND PURCHASE AGREEMENT is made on "
                "10 January 2026 (the Agreement Date)."
            ),
        ),
        candidate(
            "chron-amendment",
            document_title="Amendment No. 1",
            source_filename="02_amendment_no_1.pdf",
            text=(
                "This Amendment No. 1 is executed on 10 March 2026. "
                "This amendment takes effect on 10 March 2026."
            ),
        ),
        candidate(
            "chron-payment",
            document_title="Final Balance Payment Receipt",
            source_filename="04_final_payment_receipt.pdf",
            text=(
                "Description: Final balance payment\n"
                "Date received: 19 March 2026\n"
                "Amount (INR): 31,00,000"
            ),
        ),
        candidate(
            "chron-handover",
            document_title="Property Handover Certificate",
            source_filename="06_property_handover_certificate.pdf",
            text=(
                "Handover detail: Actual handover date\n"
                "Recorded value: 22 March 2026"
            ),
        ),
        candidate(
            "chron-waiver",
            document_title="Written Waiver of Late Payment Charge",
            source_filename="05_late_charge_waiver_letter.pdf",
            text=(
                "Field: Waiver date\n"
                "Value: 24 March 2026"
            ),
        ),
    ]


def test_explicit_chronology_builder_returns_sorted_cited_event_dates():
    query = _chronology_query()
    sources, register = build_evidence_context(
        query, _chronology_candidates(), "matter-1", max_sources=12
    )

    answer = _build_explicit_chronology_answer(
        query, sources, {item["source_id"] for item in sources}
    )

    assert answer is not None
    assert [item["text"] for item in answer["claims"]] == [
        "Agreement: 10 January 2026.",
        "Amendment: 10 March 2026.",
        "Final payment: 19 March 2026.",
        "Handover: 22 March 2026.",
        "Late-charge waiver: 24 March 2026.",
    ]

    expected_files = [
        "01_sale_and_purchase_agreement.pdf",
        "02_amendment_no_1.pdf",
        "04_final_payment_receipt.pdf",
        "06_property_handover_certificate.pdf",
        "05_late_charge_waiver_letter.pdf",
    ]

    for claim, filename in zip(answer["claims"], expected_files):
        assert len(claim["source_ids"]) == 1
        source_id = claim["source_ids"][0]
        assert register[source_id]["source_filename"] == filename


def test_explicit_chronology_builder_refuses_missing_event_date():
    query = _chronology_query()
    candidates = _chronology_candidates()
    candidates[0]["text"] = "The parties entered into the sale agreement."

    sources, _ = build_evidence_context(
        query, candidates, "matter-1", max_sources=12
    )

    answer = _build_explicit_chronology_answer(
        query, sources, {item["source_id"] for item in sources}
    )

    assert answer is None


def test_explicit_chronology_builder_refuses_ambiguous_event_date():
    query = _chronology_query()
    candidates = _chronology_candidates()
    candidates.append(
        candidate(
            "chron-agreement-conflict",
            document_title="Sale Agreement",
            source_filename="agreement_copy.pdf",
            text="The agreement is made on 11 January 2026.",
        )
    )

    sources, _ = build_evidence_context(
        query, candidates, "matter-1", max_sources=12
    )

    answer = _build_explicit_chronology_answer(
        query, sources, {item["source_id"] for item in sources}
    )

    assert answer is None


def test_local_generator_prefers_deterministic_chronology_without_llm():
    query = _chronology_query()
    opener = SequencedFakeOpener([])
    generator = LocalLegalAnswerGenerator(opener=opener)

    result = generator.generate(
        query, _chronology_candidates(), "matter-1"
    )

    assert [item["text"] for item in result["claims"]] == [
        "Agreement: 10 January 2026.",
        "Amendment: 10 March 2026.",
        "Final payment: 19 March 2026.",
        "Handover: 22 March 2026.",
        "Late-charge waiver: 24 March 2026.",
    ]
    assert result["answer_generation"] == "deterministic_chronology"
    assert result["model"] is None
    assert result["metrics"]["model_calls"] == 0
    assert result["external_api_used"] is False
    assert len(opener.requests) == 0


def test_chronology_validator_rejects_correct_pairs_in_wrong_order():
    query = _chronology_query()
    sources, _ = build_evidence_context(
        query, _chronology_candidates(), "matter-1", max_sources=12
    )

    wrong_order = {
        "claims": [{
            "text": (
                "Late-charge waiver: 24 March 2026; "
                "Handover: 22 March 2026; "
                "Final payment: 19 March 2026; "
                "Amendment: 10 March 2026; "
                "Agreement: 10 January 2026."
            ),
            "source_ids": [item["source_id"] for item in sources],
        }],
        "insufficient_evidence": False,
        "insufficiency_reason": "",
    }

    reasons = _reliability_retry_reasons(query, wrong_order, sources)

    assert any("chronological order" in reason for reason in reasons)
