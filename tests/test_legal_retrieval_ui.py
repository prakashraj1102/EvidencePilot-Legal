from __future__ import annotations

from evidencepilot.legal_retrieval_ui import _render_answer


class FakeStreamlit:
    def __init__(self):
        self.captions = []
        self.markdowns = []
        self.warnings = []
        self.infos = []

    def subheader(self, message):
        pass

    def caption(self, message):
        self.captions.append(str(message))

    def markdown(self, message):
        self.markdowns.append(str(message))

    def warning(self, message):
        self.warnings.append(str(message))

    def info(self, message):
        self.infos.append(str(message))

    def write(self, message):
        pass


def make_answer(answer_generation, metrics, model):
    return {
        "response_warnings": [],
        "insufficient_evidence": False,
        "insufficiency_reason": "",
        "claims": [{
            "text": "Agreement: 10 January 2026.",
            "source_ids": ["S1"],
        }],
        "citation_ids_used": ["S1"],
        "sources": [],
        "source_register": {
            "S1": {
                "source_filename": "01_sale_and_purchase_agreement.pdf",
                "page_start": 1,
                "page_end": 1,
                "chunk_id": "agreement-chunk-001",
            }
        },
        "metrics": metrics,
        "model": model,
        "answer_generation": answer_generation,
    }


def test_renders_deterministic_chronology_without_model_metrics():
    st = FakeStreamlit()
    answer = make_answer(
        "deterministic_chronology",
        {"mode": "deterministic", "model_calls": 0},
        None,
    )

    _render_answer(st, answer)

    assert "Agreement: 10 January 2026. **[S1]**" in st.markdowns
    assert any(
        "01_sale_and_purchase_agreement.pdf" in caption
        and "Page 1" in caption
        for caption in st.captions
    )
    assert any("No answer-generation model was used" in caption for caption in st.captions)
    assert not any("Model: None" in caption for caption in st.captions)
    assert not any("Generated tokens:" in caption for caption in st.captions)


def test_renders_ordinary_model_generation_metrics():
    st = FakeStreamlit()
    answer = make_answer(
        "local_ollama",
        {
            "wall_seconds": 1.25,
            "generated_tokens": 42,
            "generation_tokens_per_second": 33.6,
        },
        "phi4-mini:3.8b",
    )

    _render_answer(st, answer)

    assert any("Model: phi4-mini:3.8b" in caption for caption in st.captions)
    assert any("Generated tokens: 42" in caption for caption in st.captions)


def test_renders_deterministic_identifier_lookup_message():
    st = FakeStreamlit()
    answer = make_answer(
        "deterministic_identifier_check",
        {
            "wall_seconds": 0.0,
            "generated_tokens": 0,
            "generation_tokens_per_second": None,
        },
        "Not used (deterministic identifier check)",
    )

    _render_answer(st, answer)

    assert any(
        "Identifier lookup: deterministic local matching" in caption
        for caption in st.captions
    )
    assert not any("Generation time:" in caption for caption in st.captions)
