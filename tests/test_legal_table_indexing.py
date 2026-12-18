from __future__ import annotations

import re

import pytest

from evidencepilot.document_indexing import DocumentIndexingService, IndexingError


class FakeTokenizer:
    def encode(self, text, add_special_tokens=True, truncation=False):
        tokens = re.findall(r"[A-Za-z0-9]+|[^\s]", str(text))
        return (["[CLS]", *tokens, "[SEP]"]) if add_special_tokens else tokens


class FakeModel:
    tokenizer = FakeTokenizer()
    max_seq_length = 64

    def get_sentence_embedding_dimension(self):
        return 3


def test_long_source_table_slice_is_allowed_when_labelled_embedding_context_fits():
    source_text = (
        "| Name | Role | Address |\\n"
        "|------|------|---------|\\n"
        "| Kavya Sharma | Seller | 14 Sample Garden Road, Patna, Bihar 800001 |"
    )
    embedding_text = (
        "Name: Kavya Sharma\\n"
        "Role: Seller\\n"
        "Address: 14 Sample Garden Road, Patna, Bihar 800001"
    )
    tokenizer = FakeTokenizer()
    source_count = len(tokenizer.encode(source_text))
    embedding_count = len(tokenizer.encode(embedding_text))
    assert source_count > 16
    assert embedding_count <= 26

    row = {
        "chunk_id": "table-chunk",
        "text": source_text,
        "token_count_exact": embedding_count,
        "source_text_token_count_exact": source_count,
        "embedding_text": embedding_text,
        "embedding_token_count_exact": embedding_count,
        "table_context_format": "column_labelled_cells_v2",
        "page_start": 1,
        "page_end": 1,
    }
    service = DocumentIndexingService.__new__(DocumentIndexingService)
    service.model_name = "fake-model"
    result = service._validate_with_model(
        {"approved_rows": [row], "metadata": {"target_tokens": 26, "source_page_count": 1}},
        FakeModel(),
    )
    assert result["approved_chunk_count"] == 1
    assert result["token_max"] == embedding_count


def test_long_non_table_source_chunk_still_obeys_target_limit():
    source_text = "This is a long source passage with more than sixteen tokens in it now."
    tokenizer = FakeTokenizer()
    source_count = len(tokenizer.encode(source_text))
    row = {
        "chunk_id": "text-chunk",
        "text": source_text,
        "token_count_exact": source_count,
        "page_start": 1,
        "page_end": 1,
    }
    service = DocumentIndexingService.__new__(DocumentIndexingService)
    with pytest.raises(IndexingError, match="Source chunk"):
        service._validate_with_model(
            {"approved_rows": [row], "metadata": {"target_tokens": 16, "source_page_count": 1}},
            FakeModel(),
        )
