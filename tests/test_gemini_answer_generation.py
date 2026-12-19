"""Focused unit tests for the EvidencePilot Legal Gemini answer provider.

Run from the EvidencePilot-Legal repository with:
    PYTHONPATH=src pytest -q tests/test_gemini_answer_generation.py

All Gemini interactions are mocked; these tests do not consume API quota.
"""
from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

from evidencepilot import gemini_answer_generation as gemini_module
from evidencepilot.gemini_answer_generation import (
    FREE_TIER_MODEL,
    GeminiAnswerError,
    GeminiLegalAnswerGenerator,
)


WORKSPACE_ID = "workspace-test"
API_KEY = "test-api-key-do-not-use"


def make_candidate(text: str = "The total consideration is INR 10,00,000.") -> dict[str, Any]:
    return {
        "chunk_id": "chunk-001",
        "workspace_id": WORKSPACE_ID,
        "source_filename": "agreement.pdf",
        "document_id": "document-001",
        "source_sha256": "a" * 64,
        "text": text,
        "page_start": 1,
        "page_end": 1,
    }


def answer_json(
    claim_text: str = "The total consideration is INR 10,00,000.",
    source_ids: list[str] | None = None,
) -> str:
    return json.dumps(
        {
            "claims": [{"text": claim_text, "source_ids": source_ids or ["S1"]}],
            "insufficient_evidence": False,
            "insufficiency_reason": "",
        }
    )


class FakeApiError(Exception):
    def __init__(self, message: str, code: int):
        super().__init__(message)
        self.code = code


class FakeInteractions:
    def __init__(self, responses: list[Any]):
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if not self.responses:
            raise AssertionError("Unexpected extra Gemini API call")
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response


class FakeClient:
    def __init__(self, responses: list[Any]):
        self.interactions = FakeInteractions(responses)


def fake_interaction(
    output_text: str | None,
    *,
    status: str = "completed",
    input_tokens: int = 100,
    output_tokens: int = 20,
) -> Any:
    usage = SimpleNamespace(
        total_input_tokens=input_tokens,
        total_output_tokens=output_tokens,
        total_tokens=input_tokens + output_tokens,
    )
    return SimpleNamespace(output_text=output_text, status=status, usage=usage)


def make_generator(responses: list[Any]) -> tuple[GeminiLegalAnswerGenerator, FakeClient]:
    client = FakeClient(responses)
    generator = GeminiLegalAnswerGenerator(api_key=API_KEY, client=client)
    return generator, client


def test_default_model_is_free_tier_hydrogen() -> None:
    generator, _ = make_generator([])
    assert generator.model == FREE_TIER_MODEL == "gemini-4-hydrogen"


def test_rejects_model_outside_free_tier_allowlist() -> None:
    with pytest.raises(ValueError, match="restricted to the Free Tier model"):
        GeminiLegalAnswerGenerator(model="gemini-4-neon", api_key=API_KEY, client=object())


def test_missing_api_key_fails_before_client_creation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(GeminiAnswerError, match="GEMINI_API_KEY is not configured"):
        GeminiLegalAnswerGenerator()


def test_client_configuration_disables_sdk_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}
    fake_client = FakeClient([])

    def fake_client_factory(**kwargs: Any) -> FakeClient:
        captured.update(kwargs)
        return fake_client

    monkeypatch.setenv("GEMINI_API_KEY", API_KEY)
    monkeypatch.setattr(gemini_module.genai, "Client", fake_client_factory)

    generator = GeminiLegalAnswerGenerator(timeout_seconds=180)

    assert generator.client is fake_client
    http_options = captured["http_options"]
    assert http_options.timeout == 190_000
    assert http_options.retry_options.attempts == 1


def test_valid_response_uses_structured_request_and_dynamic_citations() -> None:
    generator, client = make_generator([fake_interaction(answer_json())])

    result = generator.generate(
        "What is the total consideration?",
        [make_candidate()],
        WORKSPACE_ID,
    )

    assert len(client.interactions.calls) == 1
    request = client.interactions.calls[0]
    assert request["model"] == FREE_TIER_MODEL
    assert request["store"] is False
    assert request["automatic_continuation"] is False
    assert request["timeout"] == generator.timeout_seconds
    assert request["response_format"]["type"] == "text"
    assert request["response_format"]["mime_type"] == "application/json"
    citation_enum = request["response_format"]["schema"]["properties"]["claims"]["items"]["properties"]["source_ids"]["items"]["enum"]
    assert citation_enum == ["S1"]
    assert result["citation_id_validation"] == "PASS"
    assert result["semantic_support_checked"] is False
    assert result["answer_generation"] == "google_gemini_interactions"
    assert result["external_api_used"] is True
    assert result["metrics"]["prompt_tokens"] == 100
    assert result["metrics"]["generated_tokens"] == 20


def test_invalid_citation_is_rejected_without_retry() -> None:
    generator, client = make_generator([
        fake_interaction(answer_json(source_ids=["S99"]))
    ])

    with pytest.raises(GeminiAnswerError, match="unknown source IDs"):
        generator.generate("What is the total consideration?", [make_candidate()], WORKSPACE_ID)

    assert len(client.interactions.calls) == 1


def test_malformed_json_is_rejected() -> None:
    generator, client = make_generator([fake_interaction("not-json")])

    with pytest.raises(GeminiAnswerError, match="invalid JSON"):
        generator.generate("What is the total consideration?", [make_candidate()], WORKSPACE_ID)

    assert len(client.interactions.calls) == 1


def test_empty_model_output_is_rejected() -> None:
    generator, client = make_generator([fake_interaction("  ")])

    with pytest.raises(GeminiAnswerError, match="no final text response"):
        generator.generate("What is the total consideration?", [make_candidate()], WORKSPACE_ID)

    assert len(client.interactions.calls) == 1


def test_quota_error_is_reported_without_retry_and_redacts_api_key() -> None:
    generator, client = make_generator([
        FakeApiError(f"quota denied for credential {API_KEY}", 429)
    ])

    with pytest.raises(GeminiAnswerError) as error:
        generator.generate("What is the total consideration?", [make_candidate()], WORKSPACE_ID)

    assert "Free Tier quota or rate limit" in str(error.value)
    assert API_KEY not in str(error.value)
    assert len(client.interactions.calls) == 1


def test_deterministic_identifier_lookup_never_calls_gemini() -> None:
    generator, client = make_generator([])
    candidate = make_candidate("Agreement reference: AGR-2025-001")

    result = generator.generate(
        "What is the agreement reference?",
        [candidate],
        WORKSPACE_ID,
    )

    assert result["external_api_used"] is False
    assert result["answer_generation"] == "deterministic_identifier_check"
    assert "AGR-2025-001" in result["claims"][0]["text"]
    assert client.interactions.calls == []


def test_reliability_problem_triggers_exactly_one_corrective_generation() -> None:
    first = answer_json("The agreement was signed on 01 January 2020.")
    corrected = answer_json(
        "The agreement was signed on 01 January 2020; Amendment No. 1 was signed on 05 February 2021."
    )
    generator, client = make_generator([
        fake_interaction(first, input_tokens=100, output_tokens=25),
        fake_interaction(corrected, input_tokens=150, output_tokens=35),
    ])

    candidate = make_candidate(
        "The agreement was signed on 01 January 2020. "
        "Amendment No. 1 was signed on 05 February 2021."
    )
    result = generator.generate(
        "Put the agreement and amendment events in chronological order.",
        [candidate],
        WORKSPACE_ID,
    )

    assert len(client.interactions.calls) == 2
    assert all(call["store"] is False for call in client.interactions.calls)
    assert all(call["automatic_continuation"] is False for call in client.interactions.calls)
    assert "PREVIOUS_RESPONSE_JSON" in client.interactions.calls[1]["input"]
    assert "corrected in one retry" in " ".join(result["response_warnings"])
    assert result["metrics"]["prompt_tokens"] == 250
    assert result["metrics"]["generated_tokens"] == 60


def test_unresolved_reliability_problem_fails_after_one_correction() -> None:
    incomplete = answer_json("The agreement was signed on 01 January 2020.")
    generator, client = make_generator([
        fake_interaction(incomplete),
        fake_interaction(incomplete),
    ])

    candidate = make_candidate(
        "The agreement was signed on 01 January 2020. "
        "Amendment No. 1 was signed on 05 February 2021."
    )
    with pytest.raises(GeminiAnswerError, match="after one corrective generation"):
        generator.generate(
            "Put the agreement and amendment events in chronological order.",
            [candidate],
            WORKSPACE_ID,
        )

    assert len(client.interactions.calls) == 2


def test_outstanding_balance_fallback_is_used_after_unresolved_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wrong_answer = answer_json("The outstanding sale balance was INR 5,000.")
    generator, client = make_generator([
        fake_interaction(wrong_answer),
        fake_interaction(wrong_answer),
    ])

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
    monkeypatch.setattr(
        gemini_module,
        "build_evidence_context",
        lambda query, candidates, workspace_id, max_sources: (sources, {}),
    )

    result = generator.generate(
        "After the final receipt was issued, what sale balance remained outstanding?",
        [make_candidate()],
        WORKSPACE_ID,
    )

    claim = result["claims"][0]
    assert "INR 0" in claim["text"]
    assert claim["source_ids"] == ["S1", "S3"]
    assert result["insufficient_evidence"] is False
    assert any(
        "deterministic answer" in warning.lower()
        for warning in result["response_warnings"]
    )
    assert result["external_api_used"] is True
    assert len(client.interactions.calls) == 2


def test_unchanged_charge_fallback_is_used_after_unresolved_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wrong_answer = answer_json(
        "Amendment No. 1 changed the late-payment charge rate."
    )
    generator, client = make_generator([
        fake_interaction(wrong_answer),
        fake_interaction(wrong_answer),
    ])

    sources = [{
        "source_id": "S1",
        "text": (
            "The original late payment charge remains unchanged at "
            "0.05% of the overdue instalment per calendar day, "
            "subject to the original 10-day cap."
        ),
    }]
    monkeypatch.setattr(
        gemini_module,
        "build_evidence_context",
        lambda query, candidates, workspace_id, max_sources: (sources, {}),
    )

    result = generator.generate(
        "Did Amendment No. 1 change the late-payment charge rate?",
        [make_candidate()],
        WORKSPACE_ID,
    )

    claim = result["claims"][0]
    assert claim["text"].startswith("No.")
    assert "0.05%" in claim["text"]
    assert "per calendar day" in claim["text"]
    assert "10-day cap" in claim["text"]
    assert claim["source_ids"] == ["S1"]
    assert result["insufficient_evidence"] is False
    assert any(
        "deterministic answer" in warning.lower()
        for warning in result["response_warnings"]
    )
    assert result["external_api_used"] is True
    assert len(client.interactions.calls) == 2


def test_deadline_fallback_is_used_after_unresolved_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wrong_answer = answer_json(
        "The final balance was received by the amended deadline."
    )
    generator, client = make_generator([
        fake_interaction(wrong_answer),
        fake_interaction(wrong_answer),
    ])

    sources = [
        {
            "source_id": "S1",
            "document_title": "Amendment No. 1 to Sale and Purchase Agreement",
            "section_title": "1. Revised Dates",
            "text": "Amended final balance due date was 18 March 2026.",
        },
        {
            "source_id": "S2",
            "document_title": "Final Balance Payment Receipt",
            "source_filename": "04_final_payment_receipt.pdf",
            "text": (
                "Payment component: Final balance\n"
                "Date received: 19 March 2026."
            ),
        },
    ]
    monkeypatch.setattr(
        gemini_module,
        "build_evidence_context",
        lambda query, candidates, workspace_id, max_sources: (sources, {}),
    )

    result = generator.generate(
        "Was the final balance received by the amended deadline? "
        "Explain using the due date and receipt date.",
        [make_candidate()],
        WORKSPACE_ID,
    )

    claim = result["claims"][0]
    assert "18 March 2026" in claim["text"]
    assert "19 March 2026" in claim["text"]
    assert "one day" in claim["text"]
    assert claim["source_ids"] == ["S1", "S2"]
    assert result["insufficient_evidence"] is False
    assert result["external_api_used"] is True
    assert any(
        "deterministic answer" in warning.lower()
        for warning in result["response_warnings"]
    )
    assert len(client.interactions.calls) == 2


def test_partial_abstention_is_cleaned_by_shared_validator() -> None:
    abstention = json.dumps(
        {
            "claims": [{"text": "Unsupported guess", "source_ids": ["S1"]}],
            "insufficient_evidence": True,
            "insufficiency_reason": "The requested witness identity is not stated.",
        }
    )
    generator, client = make_generator([fake_interaction(abstention)])

    result = generator.generate(
        "Who was the witness?",
        [make_candidate("The agreement names a seller and a buyer but no witness.")],
        WORKSPACE_ID,
    )

    assert result["insufficient_evidence"] is True
    assert result["claims"] == []
    assert result["citation_ids_used"] == []
    assert client.interactions.calls and len(client.interactions.calls) == 1

@pytest.mark.parametrize(
    ("status", "expected_category"),
    [
        (429, "quota_exceeded"),
        (401, "authentication_error"),
        (403, "authentication_error"),
        (503, "provider_unavailable"),
    ],
)
def test_http_errors_have_specific_categories(
    status: int, expected_category: str
) -> None:
    generator, client = make_generator([
        FakeApiError("simulated provider failure", status)
    ])

    with pytest.raises(GeminiAnswerError) as error:
        generator.generate(
            "What is the total consideration?",
            [make_candidate()],
            WORKSPACE_ID,
        )

    assert error.value.category == expected_category
    assert len(client.interactions.calls) == 1


def test_timeout_has_provider_timeout_category() -> None:
    generator, client = make_generator([
        TimeoutError("request timed out")
    ])

    with pytest.raises(GeminiAnswerError) as error:
        generator.generate(
            "What is the total consideration?",
            [make_candidate()],
            WORKSPACE_ID,
        )

    assert error.value.category == "provider_timeout"
    assert len(client.interactions.calls) == 1


def test_empty_response_has_invalid_response_category() -> None:
    generator, client = make_generator([fake_interaction(None)])

    with pytest.raises(GeminiAnswerError) as error:
        generator.generate(
            "What is the total consideration?",
            [make_candidate()],
            WORKSPACE_ID,
        )

    assert error.value.category == "invalid_response"
    assert len(client.interactions.calls) == 1


def test_malformed_json_has_validation_category() -> None:
    generator, client = make_generator([fake_interaction("not-json")])

    with pytest.raises(GeminiAnswerError) as error:
        generator.generate(
            "What is the total consideration?",
            [make_candidate()],
            WORKSPACE_ID,
        )

    assert error.value.category == "rejected_by_validation"
    assert len(client.interactions.calls) == 1


def test_unknown_citation_has_validation_category() -> None:
    generator, client = make_generator([
        fake_interaction(answer_json(source_ids=["S99"]))
    ])

    with pytest.raises(GeminiAnswerError) as error:
        generator.generate(
            "What is the total consideration?",
            [make_candidate()],
            WORKSPACE_ID,
        )

    assert error.value.category == "rejected_by_validation"
    assert len(client.interactions.calls) == 1

def test_google_sdk_503_message_maps_to_provider_unavailable() -> None:
    # Mimic Google's SDK exception when the status is present in the
    # formatted message rather than an accessible numeric attribute.
    sdk_error = type("InternalServerError", (Exception,), {})(
        "503 service_unavailable Error code: 503"
    )

    generator, client = make_generator([sdk_error])

    with pytest.raises(GeminiAnswerError) as error:
        generator.generate(
            "What is the total consideration?",
            [make_candidate()],
            WORKSPACE_ID,
        )

    assert error.value.category == "provider_unavailable"
    assert len(client.interactions.calls) == 1

