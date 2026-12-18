from __future__ import annotations

import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from evidencepilot.legal_chunking import split_legal_page
from evidencepilot.document_review import _validate_column_labelled_table_context


class FakeTokenizer:
    pass


def count_tokens(_tokenizer, text: str) -> int:
    # Simulate token-heavy signature placeholders while treating ordinary
    # words as one token. The generated embedding context removes placeholders.
    expanded = re.sub(r"_{2,}", lambda match: " ".join("_" for _ in match.group()), text)
    return len(expanded.split()) + 2


def split_text_to_target(text: str, _tokenizer, target_tokens: int) -> list[str]:
    words = text.split()
    width = max(1, target_tokens - 2)
    return [" ".join(words[index:index + width]) for index in range(0, len(words), width)]


def test_two_column_signature_table_keeps_both_header_value_relationships():
    page = (
        "## 11. ACKNOWLEDGEMENT\n\n"
        "| For the fictional Seller | For the fictional Buyer |\n"
        "|--------------------------|-------------------------|\n"
        "| ____________________________ Name: Kavya Sharma Date: __________________ "
        "| ____________________________ Name: Arjun Mehta Date: __________________ |"
    )

    chunks = split_legal_page(page, FakeTokenizer(), 80, count_tokens, split_text_to_target)
    table_chunks = [chunk for chunk in chunks if chunk["structure_type"] == "table"]

    assert len(table_chunks) == 1
    chunk = table_chunks[0]
    assert chunk["text"] in page
    assert page[chunk["start"]:chunk["end"]] == chunk["text"]
    assert chunk["token_count_exact"] > 80
    assert chunk["embedding_token_count_exact"] <= 80
    assert "For the fictional Seller: Name: Kavya Sharma Date:" in chunk["embedding_text"]
    assert "For the fictional Buyer: Name: Arjun Mehta Date:" in chunk["embedding_text"]
    assert "oversized_table_row_split" not in chunk["chunk_warnings"]
    assert chunk["table_header_start_char_on_page"] < chunk["table_header_end_char_on_page"]
    assert page[
        chunk["table_header_start_char_on_page"]:chunk["table_header_end_char_on_page"]
    ].startswith("| For the fictional Seller")


def test_oversized_table_row_splits_between_cells_not_across_column_values():
    seller_value = "Name: Kavya Sharma " + "sellerdetail " * 35
    buyer_value = "Name: Arjun Mehta " + "buyerdetail " * 35
    page = (
        "| Seller | Buyer |\n"
        "|---|---|\n"
        f"| {seller_value} | {buyer_value} |"
    )

    chunks = split_legal_page(page, FakeTokenizer(), 25, count_tokens, split_text_to_target)
    table_chunks = [chunk for chunk in chunks if chunk["structure_type"] == "table"]

    assert len(table_chunks) > 2
    for chunk in table_chunks:
        assert page[chunk["start"]:chunk["end"]] == chunk["text"]
        assert chunk["embedding_token_count_exact"] <= 25
        if "sellerdetail" in chunk["text"] or "Kavya" in chunk["text"]:
            assert chunk["embedding_text"].startswith("Seller:")
            assert "Buyer:" not in chunk["embedding_text"]
        if "buyerdetail" in chunk["text"] or "Arjun" in chunk["text"]:
            assert chunk["embedding_text"].startswith("Buyer:")
            assert "Seller:" not in chunk["embedding_text"]


def test_table_continuation_context_uses_column_labels():
    page = (
        "| Party | Amount |\n"
        "|---|---|\n"
        "| Seller | INR 100 |\n"
        "| Buyer | INR 200 |\n"
    )
    chunks = split_legal_page(page, FakeTokenizer(), 16, count_tokens, split_text_to_target)
    table_chunks = [chunk for chunk in chunks if chunk["structure_type"] == "table"]

    assert table_chunks
    combined_context = "\n".join(chunk["embedding_text"] for chunk in table_chunks)
    assert "Party: Seller" in combined_context
    assert "Amount: INR 100" in combined_context
    assert "Party: Buyer" in combined_context
    assert "Amount: INR 200" in combined_context
    for chunk in table_chunks:
        assert page[chunk["start"]:chunk["end"]] == chunk["text"]


def test_blank_cell_does_not_shift_following_column_values():
    page = (
        "| Seller | Note | Buyer |\n"
        "|---|---|---|\n"
        "| Kavya |   | Arjun |"
    )
    chunks = split_legal_page(page, FakeTokenizer(), 40, count_tokens, split_text_to_target)
    table_chunks = [chunk for chunk in chunks if chunk["structure_type"] == "table"]
    assert len(table_chunks) == 1
    context = table_chunks[0]["embedding_text"]
    assert "Seller: Kavya" in context
    assert "Note: [blank]" in context
    assert "Buyer: Arjun" in context
    assert [cell["column_header"] for cell in table_chunks[0]["table_context_cells"]] == [
        "Seller", "Note", "Buyer"
    ]



def test_two_column_key_value_table_keeps_first_row_as_data_and_validates_provenance():
    page = (
        "## 1. Parties and Property\n\n"
        "| Agreement reference: | DEMO-AGR-2026-001 |\n"
        "|----------------------|--------------------|\n"
        "| Property reference:  | PROP-DEMO-042      |\n"
        "| Seller:              | Ms. Kavya Sharma   |\n"
        "| Buyer:               | Mr. Arjun Mehta    |\n"
        "| Property address:    | 42 River View Road  |\n"
    )

    chunks = split_legal_page(page, FakeTokenizer(), 200, count_tokens, split_text_to_target)
    table_chunks = [chunk for chunk in chunks if chunk["structure_type"] == "table"]

    assert len(table_chunks) == 1
    chunk = table_chunks[0]
    assert page[chunk["start"]:chunk["end"]] == chunk["text"]
    assert chunk["table_context_kind"] == "key_value_rows"
    assert "Field: Agreement reference" in chunk["embedding_text"]
    assert "Value: DEMO-AGR-2026-001" in chunk["embedding_text"]
    assert "Field: Seller\nValue: Ms. Kavya Sharma" in chunk["embedding_text"]
    assert "Field: Buyer\nValue: Mr. Arjun Mehta" in chunk["embedding_text"]
    assert "Agreement reference:: Seller:" not in chunk["embedding_text"]
    assert len(chunk["table_context_cells"]) == 10

    validation_chunk = dict(chunk)
    validation_chunk["token_count_exact"] = chunk["embedding_token_count_exact"]
    _validate_column_labelled_table_context(
        validation_chunk, page, chunk["start"], chunk["end"], 200, 256
    )
