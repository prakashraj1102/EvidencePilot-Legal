from __future__ import annotations

from types import SimpleNamespace

import pytest

import evidencepilot.legal_retrieval as retrieval_module
from evidencepilot.legal_retrieval import LegalRetrievalService
from evidencepilot.library_retrieval import LibraryHybridRetriever


class FakeRegistry:
    def list_documents(self, limit=5000):
        assert limit == 5000
        return [{"document_id": "doc-1"}, {"document_id": "doc-not-indexed"}]


class FakeCorpusRetriever:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self._search_components_loaded = kwargs["load_search_components"]
        self.corpus_records = [{"document_id": "doc-1", "chunk_id": "c1", "text": "Document ID: D-1"}]
        self.registry = FakeRegistry()
        self.closed = False
        self.retrieve_calls = 0

    def retrieve(self, query, candidate_k=20):
        self.retrieve_calls += 1
        return [{"chunk_id": "c1", "text": "Document ID: D-1"}]

    def close(self):
        self.closed = True


class FakeReranker:
    def __init__(self, device="cpu"):
        self.calls = 0
        self.closed = False

    def rerank(self, query, rows, candidate_k):
        self.calls += 1
        return rows

    def close(self):
        self.closed = True


def test_identifier_lookup_initializes_corpus_only_and_skips_retrieval_and_reranker(monkeypatch, tmp_path):
    created = {}

    def make_retriever(**kwargs):
        created["retriever"] = FakeCorpusRetriever(**kwargs)
        return created["retriever"]

    def unexpected_reranker(*args, **kwargs):
        raise AssertionError("Cross-encoder must not initialize for identifier lookup")

    monkeypatch.setattr(retrieval_module, "LibraryHybridRetriever", make_retriever)
    monkeypatch.setattr(retrieval_module, "CrossEncoderReranker", unexpected_reranker)

    service = LegalRetrievalService(tmp_path, "matter-1")
    result = service.search(
        "What is the property reference number?",
        identifier_lookup_only=True,
    )

    assert created["retriever"].kwargs["load_search_components"] is False
    assert created["retriever"].retrieve_calls == 0
    assert service.reranker is None
    assert result["identifier_lookup_only"] is True
    assert result["hybrid_candidate_count"] == 0
    assert result["results"] == []

    corpus = service.indexed_corpus_for_identifier_lookup()
    assert corpus["workspace_id"] == "matter-1"
    assert len(corpus["records"]) == 1
    assert corpus["coverage"]["registered_documents_not_indexed_count"] == 1
    service.close()


def test_general_question_still_uses_hybrid_retrieval_and_cross_encoder(monkeypatch, tmp_path):
    created = {}

    def make_retriever(**kwargs):
        created["retriever"] = FakeCorpusRetriever(**kwargs)
        return created["retriever"]

    def make_reranker(device="cpu"):
        created["reranker"] = FakeReranker(device)
        return created["reranker"]

    monkeypatch.setattr(retrieval_module, "LibraryHybridRetriever", make_retriever)
    monkeypatch.setattr(retrieval_module, "CrossEncoderReranker", make_reranker)

    service = LegalRetrievalService(tmp_path, "matter-1")
    result = service.search("Explain the termination clause")

    assert created["retriever"].kwargs["load_search_components"] is True
    assert created["retriever"].retrieve_calls == 1
    assert created["reranker"].calls == 1
    assert result["identifier_lookup_only"] is False
    assert result["hybrid_candidate_count"] == 1
    assert len(result["results"]) == 1
    service.close()


def test_library_retriever_rejects_search_when_components_were_not_loaded():
    retriever = object.__new__(LibraryHybridRetriever)
    retriever._closed = False
    retriever._search_components_loaded = False
    with pytest.raises(RuntimeError, match="not loaded for identifier-only lookup"):
        retriever.retrieve("query")


def test_library_retriever_close_supports_corpus_only_mode():
    retriever = object.__new__(LibraryHybridRetriever)
    retriever._closed = False
    retriever.qdrant = None
    retriever.embedding_model = None
    retriever.close()
    assert retriever._closed is True
