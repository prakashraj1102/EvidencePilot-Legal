from __future__ import annotations

import json
import pytest

from evidencepilot.legal_answer_generation import (
    LocalAnswerError,
    LocalLegalAnswerGenerator,
    build_evidence_context,
    validate_model_output,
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
