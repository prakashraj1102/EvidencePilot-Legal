#!/usr/bin/env python3
"""Generate a small, deterministic synthetic legal PDF corpus for EvidencePilot evaluation.

Requires PyMuPDF (fitz), which is already used by the EvidencePilot environment.
The generated records are fictional and must not be treated as legal documents.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import fitz

GENERATOR_VERSION = "1.0.0"
CORPUS_ID = "evidencepilot_legal_synthetic_v1"
PAGE_WIDTH, PAGE_HEIGHT = 595, 842  # A4 points
LEFT, RIGHT = 58, 537
CONTENT_WIDTH = RIGHT - LEFT


def _wrap(text: str, font: str, size: float, width: float) -> list[str]:
    words = str(text).split()
    if not words:
        return [""]
    lines: list[str] = []
    current = ""
    for word in words:
        trial = f"{current} {word}".strip()
        if current and fitz.get_text_length(trial, fontname=font, fontsize=size) > width:
            lines.append(current)
            current = word
        else:
            current = trial
    if current:
        lines.append(current)
    return lines


def _draw_paragraph(page: fitz.Page, text: str, y: float, *, size: float = 10.2,
                    bold: bool = False, gap_after: float = 9) -> float:
    font = "hebo" if bold else "helv"
    lines = _wrap(text, font, size, CONTENT_WIDTH)
    line_height = size * 1.48
    for line in lines:
        page.insert_text((LEFT, y), line, fontname=font, fontsize=size, color=(0.12, 0.15, 0.19))
        y += line_height
    return y + gap_after


def _draw_fields(page: fitz.Page, rows: list[tuple[str, str]], y: float) -> float:
    label_x = LEFT + 4
    value_x = LEFT + 176
    row_height = 25
    for label, value in rows:
        page.draw_line((LEFT, y + 5), (RIGHT, y + 5), color=(0.86, 0.88, 0.90), width=0.45)
        page.insert_text((label_x, y + 20), f"{label}:", fontname="hebo", fontsize=9.4,
                         color=(0.17, 0.21, 0.27))
        lines = _wrap(value, "helv", 9.4, RIGHT - value_x - 4)
        for idx, line in enumerate(lines[:2]):
            page.insert_text((value_x, y + 20 + idx * 11.5), line, fontname="helv", fontsize=9.4,
                             color=(0.12, 0.15, 0.19))
        y += row_height + (8 if len(lines) > 1 else 0)
    page.draw_line((LEFT, y + 2), (RIGHT, y + 2), color=(0.86, 0.88, 0.90), width=0.45)
    return y + 13


def _draw_table(page: fitz.Page, headers: list[str], rows: list[list[str]], y: float,
                widths: list[float] | None = None) -> float:
    ncols = len(headers)
    if widths is None:
        widths = [CONTENT_WIDTH / ncols] * ncols
    if len(widths) != ncols or abs(sum(widths) - CONTENT_WIDTH) > 1:
        raise ValueError("Table widths must match the number of columns and sum to content width.")

    x_positions = [LEFT]
    for width in widths:
        x_positions.append(x_positions[-1] + width)

    def draw_row(values: list[str], *, header: bool) -> None:
        nonlocal y
        font = "hebo" if header else "helv"
        size = 8.6 if header else 8.5
        cell_lines = [
            _wrap(value, font, size, widths[i] - 12)
            for i, value in enumerate(values)
        ]
        max_lines = max(1, max(len(lines) for lines in cell_lines))
        row_height = max(28, max_lines * 11.4 + 12)
        fill = (0.91, 0.93, 0.95) if header else (1, 1, 1)
        for col in range(ncols):
            rect = fitz.Rect(x_positions[col], y, x_positions[col + 1], y + row_height)
            page.draw_rect(rect, color=(0.68, 0.72, 0.76), fill=fill, width=0.6)
            baseline = y + 16
            for line in cell_lines[col]:
                page.insert_text((x_positions[col] + 6, baseline), line, fontname=font,
                                 fontsize=size, color=(0.12, 0.15, 0.19))
                baseline += 11.4
        y += row_height

    draw_row(headers, header=True)
    for row in rows:
        if len(row) != ncols:
            raise ValueError("Every table row must have the same number of cells as the header.")
        draw_row([str(value) for value in row], header=False)
    return y + 14


def _draw_page(doc: fitz.Document, *, doc_key: str, doc_title: str,
               section_title: str, page_index: int, page_count: int,
               blocks: list[dict[str, Any]]) -> None:
    page = doc.new_page(width=PAGE_WIDTH, height=PAGE_HEIGHT)
    page.insert_text((LEFT, 31), "SYNTHETIC EVALUATION DOCUMENT - NOT FOR LEGAL USE",
                     fontname="hebo", fontsize=8, color=(0.56, 0.20, 0.16))
    page.draw_line((LEFT, 42), (RIGHT, 42), color=(0.72, 0.75, 0.78), width=0.7)
    page.insert_text((LEFT, 72), doc_title, fontname="hebo", fontsize=16,
                     color=(0.10, 0.16, 0.23))
    page.insert_text((LEFT, 96), section_title, fontname="heit", fontsize=10.5,
                     color=(0.28, 0.34, 0.40))
    y = 125

    for block in blocks:
        kind = block["type"]
        if kind == "paragraph":
            y = _draw_paragraph(page, block["text"], y, size=block.get("size", 10.2),
                                bold=block.get("bold", False), gap_after=block.get("gap_after", 9))
        elif kind == "fields":
            y = _draw_fields(page, block["rows"], y)
        elif kind == "table":
            if y + 175 > 760:
                raise ValueError(f"Page content too long in {doc_key}, page {page_index + 1}.")
            y = _draw_table(page, block["headers"], block["rows"], y, block.get("widths"))
        else:
            raise ValueError(f"Unknown page block type: {kind}")
        if y > 755:
            raise ValueError(f"Page content overflow in {doc_key}, page {page_index + 1} (y={y:.1f}).")

    page.draw_line((LEFT, 802), (RIGHT, 802), color=(0.78, 0.80, 0.82), width=0.5)
    page.insert_text((LEFT, 818), f"Document key: {doc_key}", fontname="helv", fontsize=7.5,
                     color=(0.38, 0.42, 0.46))
    page.insert_text((RIGHT - 83, 818), f"Page {page_index + 1} of {page_count}",
                     fontname="helv", fontsize=7.5, color=(0.38, 0.42, 0.46))


def _document_specs() -> list[dict[str, Any]]:
    return [
        {
            "document_key": "sale_agreement",
            "filename": "01_sale_and_purchase_agreement.pdf",
            "title": "Sale and Purchase Agreement",
            "description": "Original agreement for the fictional sale of property PROP-DEMO-042.",
            "pages": [
                {
                    "section": "1. Parties and Property",
                    "blocks": [
                        {"type": "paragraph", "text": "THIS SALE AND PURCHASE AGREEMENT is made on 10 January 2026 (the Agreement Date) by and between the Seller and the Buyer identified below. The parties agree to the sale of the property described on this page."},
                        {"type": "fields", "rows": [
                            ("Agreement reference", "DEMO-AGR-2026-001"),
                            ("Property reference", "PROP-DEMO-042"),
                            ("Seller", "Ms. Kavya Sharma"),
                            ("Seller address", "12 Lotus Lane, Patna, Bihar 800001"),
                            ("Buyer", "Mr. Arjun Mehta"),
                            ("Buyer address", "8 Lake Road, Muzaffarpur, Bihar 842001"),
                            ("Property address", "42 River View Road, Patna, Bihar 800001"),
                        ]},
                        {"type": "paragraph", "text": "The Seller agrees to transfer and the Buyer agrees to purchase the identified property on the terms recorded in this Agreement."},
                    ],
                },
                {
                    "section": "2. Consideration and Payment Schedule",
                    "blocks": [
                        {"type": "paragraph", "text": "The total sale consideration is INR 48,50,000 (Indian Rupees Forty-Eight Lakh Fifty Thousand only). The Buyer shall pay the consideration in the instalments set out below."},
                        {"type": "table", "headers": ["Payment stage", "Amount (INR)", "Contractual due date"],
                         "widths": [171, 132, 176], "rows": [
                            ["Booking advance", "5,00,000", "10 January 2026"],
                            ["Second instalment", "12,50,000", "20 February 2026"],
                            ["Final balance", "31,00,000", "15 March 2026"],
                         ]},
                        {"type": "paragraph", "text": "The booking advance and second instalment together equal INR 17,50,000. The remaining balance under the original schedule is INR 31,00,000."},
                    ],
                },
                {
                    "section": "3. Handover and Late Payment",
                    "blocks": [
                        {"type": "paragraph", "text": "The original expected handover date is 20 March 2026. Handover is conditional on the Buyer tendering the final balance and the parties completing the handover record."},
                        {"type": "paragraph", "text": "A late payment charge of 0.05% of the overdue instalment applies for each calendar day of delay, beginning on the day after its due date. The late payment charge is capped at 10 calendar days."},
                        {"type": "paragraph", "text": "The Seller may waive a late payment charge by a separate written instrument signed by the Seller. A waiver must identify the charge being waived."},
                    ],
                },
                {
                    "section": "4. Disputes and Notices",
                    "blocks": [
                        {"type": "paragraph", "text": "The parties shall first attempt in good faith to resolve a dispute through mediation in Patna, Bihar. If the dispute remains unresolved 30 days after mediation is requested, either party may seek remedies before a competent court in Patna, Bihar."},
                        {"type": "paragraph", "text": "A notice under this Agreement must be in writing and delivered to the postal address recorded for the receiving party on page 1, unless the parties later agree in writing to another address."},
                        {"type": "paragraph", "text": "This document is a fictional evaluation record. It does not create rights or obligations and must not be used as a real agreement."},
                    ],
                },
            ],
        },
        {
            "document_key": "amendment_no_1",
            "filename": "02_amendment_no_1.pdf",
            "title": "Amendment No. 1 to Sale and Purchase Agreement",
            "description": "Amendment changing the final payment deadline and expected handover date.",
            "pages": [
                {
                    "section": "1. Revised Dates",
                    "blocks": [
                        {"type": "paragraph", "text": "This Amendment No. 1 is executed on 10 March 2026 by Ms. Kavya Sharma (Seller) and Mr. Arjun Mehta (Buyer) in relation to Agreement DEMO-AGR-2026-001 and property reference PROP-DEMO-042."},
                        {"type": "table", "headers": ["Provision", "Original term", "Revised term"],
                         "widths": [156, 147, 176], "rows": [
                            ["Final balance due date", "15 March 2026", "18 March 2026"],
                            ["Expected handover date", "20 March 2026", "21 March 2026"],
                         ]},
                        {"type": "paragraph", "text": "The revised final balance due date is 18 March 2026. The revised expected handover date is 21 March 2026."},
                    ],
                },
                {
                    "section": "2. Effect and Continuing Terms",
                    "blocks": [
                        {"type": "paragraph", "text": "This amendment takes effect on 10 March 2026. The revised dates above replace the corresponding dates in the original Agreement. If an original term conflicts with this Amendment No. 1, this Amendment No. 1 prevails."},
                        {"type": "paragraph", "text": "The total sale consideration remains INR 48,50,000. The Seller remains Ms. Kavya Sharma, the Buyer remains Mr. Arjun Mehta, and the property reference remains PROP-DEMO-042."},
                        {"type": "paragraph", "text": "The original late payment charge remains unchanged at 0.05% of the overdue instalment per calendar day, subject to the original 10-day cap. The Seller may waive the charge through a separate signed written instrument."},
                        {"type": "fields", "rows": [
                            ("Amendment reference", "AMEND-2026-001"),
                            ("Original agreement reference", "DEMO-AGR-2026-001"),
                            ("Effective date", "10 March 2026"),
                            ("Property reference", "PROP-DEMO-042"),
                        ]},
                    ],
                },
            ],
        },
        {
            "document_key": "initial_payment_receipt",
            "filename": "03_initial_payment_receipt.pdf",
            "title": "Initial Payment Receipt and Account Summary",
            "description": "Receipt confirming the first two instalments and the outstanding balance as at 20 February 2026.",
            "pages": [
                {
                    "section": "Receipt RCP-2026-0220",
                    "blocks": [
                        {"type": "paragraph", "text": "This receipt is issued on 20 February 2026 by Ms. Kavya Sharma (Seller) to Mr. Arjun Mehta (Buyer) for payments received under Agreement DEMO-AGR-2026-001."},
                        {"type": "fields", "rows": [
                            ("Receipt number", "RCP-2026-0220"),
                            ("Agreement reference", "DEMO-AGR-2026-001"),
                            ("Property reference", "PROP-DEMO-042"),
                        ]},
                        {"type": "table", "headers": ["Payment component", "Date received", "Amount (INR)"],
                         "widths": [190, 145, 144], "rows": [
                            ["Booking advance", "10 January 2026", "5,00,000"],
                            ["Second instalment", "20 February 2026", "12,50,000"],
                            ["Total received", "As at 20 February 2026", "17,50,000"],
                         ]},
                        {"type": "paragraph", "text": "The outstanding balance after this receipt is INR 31,00,000. This receipt records receipt of INR 17,50,000 in total; it does not record payment of the final balance."},
                    ],
                },
            ],
        },
        {
            "document_key": "final_payment_receipt",
            "filename": "04_final_payment_receipt.pdf",
            "title": "Final Balance Payment Receipt",
            "description": "Receipt confirming payment of the final INR 31,00,000 on 19 March 2026.",
            "pages": [
                {
                    "section": "Receipt RCP-2026-0319",
                    "blocks": [
                        {"type": "paragraph", "text": "This receipt is issued on 19 March 2026 by Ms. Kavya Sharma (Seller) to Mr. Arjun Mehta (Buyer). The Seller acknowledges receipt of the final balance under Agreement DEMO-AGR-2026-001."},
                        {"type": "fields", "rows": [
                            ("Receipt number", "RCP-2026-0319"),
                            ("Agreement reference", "DEMO-AGR-2026-001"),
                            ("Property reference", "PROP-DEMO-042"),
                        ]},
                        {"type": "table", "headers": ["Description", "Date received", "Amount (INR)"],
                         "widths": [190, 145, 144], "rows": [
                            ["Final balance payment", "19 March 2026", "31,00,000"],
                            ["Cumulative payments received", "As at 19 March 2026", "48,50,000"],
                            ["Outstanding sale balance", "As at 19 March 2026", "0"],
                         ]},
                        {"type": "paragraph", "text": "The Seller confirms that the final balance payment has been received and that the outstanding sale balance is INR 0 as at 19 March 2026."},
                    ],
                },
            ],
        },
        {
            "document_key": "late_charge_waiver",
            "filename": "05_late_charge_waiver_letter.pdf",
            "title": "Written Waiver of Late Payment Charge",
            "description": "Seller's written waiver of the calculated one-day late payment charge.",
            "pages": [
                {
                    "section": "Waiver Letter WVR-2026-0324",
                    "blocks": [
                        {"type": "paragraph", "text": "Dated 24 March 2026. Ms. Kavya Sharma (Seller) issues this written waiver to Mr. Arjun Mehta (Buyer) under Agreement DEMO-AGR-2026-001 for property reference PROP-DEMO-042."},
                        {"type": "paragraph", "text": "The amended final balance due date was 18 March 2026. The final balance of INR 31,00,000 was received on 19 March 2026, resulting in a delay of one calendar day."},
                        {"type": "table", "headers": ["Calculation item", "Value"],
                         "widths": [260, 219], "rows": [
                            ["Overdue amount", "INR 31,00,000"],
                            ["Daily late charge rate", "0.05%"],
                            ["Delay period", "1 calendar day"],
                            ["Calculated late payment charge", "INR 1,550"],
                            ["Amount waived", "INR 1,550"],
                         ]},
                        {"type": "paragraph", "text": "The Seller expressly waives the full calculated late payment charge of INR 1,550. After this written waiver, the late payment charge payable is INR 0. The waiver does not change the sale consideration."},
                        {"type": "fields", "rows": [
                            ("Waiver reference", "WVR-2026-0324"),
                            ("Waiver date", "24 March 2026"),
                            ("Agreement reference", "DEMO-AGR-2026-001"),
                        ]},
                    ],
                },
            ],
        },
        {
            "document_key": "handover_certificate",
            "filename": "06_property_handover_certificate.pdf",
            "title": "Property Handover Certificate",
            "description": "Certificate recording actual handover on 22 March 2026, one day after the revised expected date.",
            "pages": [
                {
                    "section": "Certificate HOC-2026-0322",
                    "blocks": [
                        {"type": "paragraph", "text": "This Property Handover Certificate is executed on 22 March 2026 by Ms. Kavya Sharma (Seller) and Mr. Arjun Mehta (Buyer) for property reference PROP-DEMO-042 under Agreement DEMO-AGR-2026-001."},
                        {"type": "table", "headers": ["Handover detail", "Recorded value"],
                         "widths": [230, 249], "rows": [
                            ["Actual handover date", "22 March 2026"],
                            ["Actual handover time", "11:00 AM"],
                            ["Keys delivered", "3"],
                            ["Electricity meter reading", "1842.6 kWh"],
                            ["Revised expected handover date", "21 March 2026"],
                         ]},
                        {"type": "paragraph", "text": "The parties confirm that physical possession and three keys were delivered on 22 March 2026 at 11:00 AM. The actual handover took place one calendar day after the revised expected handover date of 21 March 2026."},
                        {"type": "fields", "rows": [
                            ("Certificate reference", "HOC-2026-0322"),
                            ("Property address", "42 River View Road, Patna, Bihar 800001"),
                        ]},
                    ],
                },
            ],
        },
    ]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def generate(output_dir: Path, *, force: bool = False) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    specs = _document_specs()
    existing = [output_dir / spec["filename"] for spec in specs]
    manifest_path = output_dir / "corpus_manifest.json"
    collisions = [path for path in [*existing, manifest_path] if path.exists()]
    if collisions and not force:
        names = ", ".join(path.name for path in collisions)
        raise FileExistsError(f"Refusing to overwrite existing corpus files: {names}. Use --force to replace them.")

    document_rows = []
    for spec in specs:
        pdf_path = output_dir / spec["filename"]
        pdf = fitz.open()
        pdf.set_metadata({
            "title": spec["title"],
            "author": "EvidencePilot Synthetic Evaluation Generator",
            "subject": "Fictional legal evaluation document; not for legal use",
            "keywords": "synthetic, evaluation, fictional, EvidencePilot",
            "creator": f"generate_synthetic_corpus.py {GENERATOR_VERSION}",
            "producer": f"PyMuPDF {fitz.VersionBind}",
            "creationDate": "D:20261218000000Z",
            "modDate": "D:20261218000000Z",
        })
        page_count = len(spec["pages"])
        for page_index, page_spec in enumerate(spec["pages"]):
            _draw_page(
                pdf,
                doc_key=spec["document_key"],
                doc_title=spec["title"],
                section_title=page_spec["section"],
                page_index=page_index,
                page_count=page_count,
                blocks=page_spec["blocks"],
            )
        pdf.save(pdf_path, garbage=4, deflate=True)
        pdf.close()

        # Reopen and validate the generated artifact before recording it.
        check = fitz.open(pdf_path)
        extracted_pages = [page.get_text("text") for page in check]
        if len(extracted_pages) != page_count or any(len(text.strip()) < 80 for text in extracted_pages):
            check.close()
            raise RuntimeError(f"Generated PDF failed page/text validation: {pdf_path}")
        check.close()
        document_rows.append({
            "document_key": spec["document_key"],
            "filename": spec["filename"],
            "title": spec["title"],
            "description": spec["description"],
            "page_count": page_count,
            "sha256": _sha256(pdf_path),
            "byte_size": pdf_path.stat().st_size,
            "synthetic": True,
        })

    manifest = {
        "schema_version": "1.0",
        "corpus_id": CORPUS_ID,
        "generator_version": GENERATOR_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "generator_runtime": {"pymupdf": fitz.VersionBind},
        "purpose": "Isolated EvidencePilot legal retrieval and answer-generation evaluation",
        "synthetic_only": True,
        "not_for_legal_use": True,
        "document_count": len(document_rows),
        "total_page_count": sum(row["page_count"] for row in document_rows),
        "documents": document_rows,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path(__file__).resolve().parent / "generated_v1",
        help="Directory for the generated PDFs and corpus manifest.",
    )
    parser.add_argument("--force", action="store_true", help="Overwrite generated corpus files.")
    args = parser.parse_args()
    manifest = generate(args.output_dir.expanduser().resolve(), force=args.force)
    print(f"Corpus: {manifest['corpus_id']}")
    print(f"Documents: {manifest['document_count']}")
    print(f"Pages: {manifest['total_page_count']}")
    print(f"Output: {args.output_dir.expanduser().resolve()}")
    for row in manifest["documents"]:
        print(f"- {row['document_key']}: {row['page_count']} pages, {row['sha256'][:16]}... {row['filename']}")


if __name__ == "__main__":
    main()
