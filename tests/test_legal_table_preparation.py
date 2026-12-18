from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

import pymupdf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from evidencepilot.document_preparation import DocumentPreparationService
from evidencepilot.document_registry import DocumentRegistry


class SignatureTableTokenizer:
    def encode(self, text: str, add_special_tokens: bool = True, truncation: bool = False):
        tokens = []
        for token in re.findall(r"_{2,}|[A-Za-z0-9]+|[^\s]", str(text)):
            if token.startswith("_"):
                tokens.extend("_" for _ in token)
            else:
                tokens.append(token)
        return (["[CLS]"] + tokens + ["[SEP]"]) if add_special_tokens else tokens


class LegalTablePreparationTests(unittest.TestCase):
    def test_long_source_table_is_preserved_when_labelled_embedding_context_fits(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            worker_dir = root / "workers"
            worker_dir.mkdir()
            (worker_dir / "prepare_indexable_chunks.py").write_text(
                '''
def count_tokens(tokenizer, text):
    return len(tokenizer.encode(text, add_special_tokens=True, truncation=False))

def split_text_to_target(text, tokenizer, target_tokens):
    words = text.split()
    width = max(1, target_tokens - 2)
    parts = []
    for index in range(0, len(words), width):
        parts.append(" ".join(words[index:index + width]))
    return parts
''',
                encoding="utf-8",
            )

            pdf = pymupdf.open()
            pdf.new_page()
            pdf_bytes = pdf.tobytes()
            pdf.close()
            registry = DocumentRegistry(root)
            document = registry.register_pdf(pdf_bytes, "signature_table_demo.pdf")["document"]
            document_id = document["document_id"]
            source_hash = document["source_sha256"]

            underline = "_" * 40
            page_text = (
                "## 11. ACKNOWLEDGEMENT\n\n"
                "| For the fictional Seller | For the fictional Buyer |\n"
                "|--------------------------|-------------------------|\n"
                f"| {underline} Name: Kavya Sharma Date: {underline} "
                f"| {underline} Name: Arjun Mehta Date: {underline} |"
            )
            extraction_run_id = "extract_table_test"
            extraction_dir = (
                root / "data" / "workspaces" / "local_default" / "extractions"
                / document_id / extraction_run_id
            )
            extraction_dir.mkdir(parents=True)
            pages = [{
                "document_id": document_id,
                "source_sha256": source_hash,
                "page_number_physical": 1,
                "normalized_text": page_text,
                "char_count": len(page_text),
            }]
            chunks = [{
                "chunk_id": "source-table-chunk",
                "document_id": document_id,
                "source_sha256": source_hash,
                "page_number_physical": 1,
                "start_char_on_page": 0,
                "end_char_on_page": len(page_text),
                "text": page_text,
            }]
            (extraction_dir / "pages.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in pages), encoding="utf-8"
            )
            (extraction_dir / "chunks.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in chunks), encoding="utf-8"
            )
            (extraction_dir / "extraction_report.json").write_text(json.dumps({
                "document_id": document_id,
                "source_sha256": source_hash,
                "page_count": 1,
                "chunk_count": 1,
                "pages_flagged_for_review": [],
                "extractor": "Docling",
            }), encoding="utf-8")
            (extraction_dir / "extraction_manifest.json").write_text(json.dumps({
                "document_id": document_id,
                "extraction_run_id": extraction_run_id,
                "source": {"source_sha256": source_hash},
                "status": "completed",
                "page_count": 1,
                "chunk_count": 1,
            }), encoding="utf-8")

            connection = sqlite3.connect(registry.database_path)
            try:
                connection.execute(
                    """CREATE TABLE IF NOT EXISTS document_extraction_runs (
                        extraction_run_id TEXT PRIMARY KEY,
                        workspace_id TEXT NOT NULL,
                        document_id TEXT NOT NULL,
                        source_sha256 TEXT NOT NULL,
                        status TEXT NOT NULL,
                        config_json TEXT NOT NULL,
                        started_at_utc TEXT NOT NULL,
                        completed_at_utc TEXT,
                        output_relpath TEXT NOT NULL,
                        pages_jsonl_relpath TEXT,
                        chunks_jsonl_relpath TEXT,
                        report_json_relpath TEXT,
                        page_count INTEGER,
                        chunk_count INTEGER,
                        total_extracted_characters INTEGER,
                        pages_flagged_json TEXT NOT NULL DEFAULT '[]',
                        error_type TEXT,
                        error_message TEXT
                    )"""
                )
                connection.execute(
                    """INSERT INTO document_extraction_runs (
                        extraction_run_id, workspace_id, document_id, source_sha256,
                        status, config_json, started_at_utc, completed_at_utc, output_relpath,
                        pages_jsonl_relpath, chunks_jsonl_relpath, report_json_relpath,
                        page_count, chunk_count, pages_flagged_json
                    ) VALUES (?, 'local_default', ?, ?, 'completed', '{}',
                        '2026-12-17T00:00:00Z', '2026-12-17T00:01:00Z', ?, ?, ?, ?, 1, 1, '[]')""",
                    (
                        extraction_run_id,
                        document_id,
                        source_hash,
                        extraction_dir.relative_to(root).as_posix(),
                        (extraction_dir / "pages.jsonl").relative_to(root).as_posix(),
                        (extraction_dir / "chunks.jsonl").relative_to(root).as_posix(),
                        (extraction_dir / "extraction_report.json").relative_to(root).as_posix(),
                    ),
                )
                connection.commit()
            finally:
                connection.close()

            service = DocumentPreparationService(
                root,
                chunking_strategy="legal_structure_aware_v1",
            )
            result = service.prepare_document(
                document_id,
                extraction_run_id=extraction_run_id,
                target_tokens=80,
                tokenizer=SignatureTableTokenizer(),
                model_max_seq_length=128,
            )

            table_chunks = [
                chunk for chunk in result["indexable_chunks"]
                if chunk.get("generated_kind") == "legal_table"
            ]
            self.assertEqual(len(table_chunks), 1)
            table_chunk = table_chunks[0]
            self.assertLessEqual(table_chunk["token_count_exact"], 80)
            self.assertGreater(table_chunk["source_text_token_count_exact"], 80)
            self.assertLessEqual(table_chunk["embedding_token_count_exact"], 80)
            self.assertEqual(
                page_text[table_chunk["start_char_on_page"]:table_chunk["end_char_on_page"]],
                table_chunk["text"],
            )
            self.assertIn("For the fictional Seller: Name: Kavya Sharma", table_chunk["embedding_text"])
            self.assertIn("For the fictional Buyer: Name: Arjun Mehta", table_chunk["embedding_text"])
            self.assertEqual(result["report"]["indexable_chunks_over_target"], 0)
            self.assertFalse(result["report"]["qdrant_indexing_performed"])


if __name__ == "__main__":
    unittest.main()
