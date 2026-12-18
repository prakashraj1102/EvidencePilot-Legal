#!/usr/bin/env python3
"""Validate benchmark_v1 evidence anchors against the generated PDF corpus."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import fitz


def normalize(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip().casefold()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    here = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-dir", type=Path, default=here / "corpus" / "generated_v1")
    parser.add_argument("--ground-truth", type=Path, default=here / "ground_truth" / "benchmark_v1.json")
    args = parser.parse_args()

    manifest = json.loads((args.corpus_dir / "corpus_manifest.json").read_text(encoding="utf-8"))
    truth = json.loads(args.ground_truth.read_text(encoding="utf-8"))
    if manifest["corpus_id"] != truth["corpus_id"]:
        raise SystemExit("Corpus ID mismatch between PDF manifest and ground truth.")
    if len(truth["questions"]) != truth["question_count"]:
        raise SystemExit("Question count does not match the ground-truth manifest.")

    page_text: dict[str, list[str]] = {}
    errors: list[str] = []
    for document in manifest["documents"]:
        path = args.corpus_dir / document["filename"]
        if not path.is_file():
            errors.append(f"Missing PDF: {document['filename']}")
            continue
        actual_hash = sha256(path)
        if actual_hash != document["sha256"]:
            errors.append(f"SHA-256 mismatch: {document['filename']}")
        pdf = fitz.open(path)
        if len(pdf) != int(document["page_count"]):
            errors.append(f"Page count mismatch: {document['filename']}")
        page_text[document["document_key"]] = [normalize(page.get_text("text")) for page in pdf]
        pdf.close()

    evidence_anchor_count = 0
    for question in truth["questions"]:
        if question["answerable"] and not question["evidence"]:
            errors.append(f"{question['id']}: answerable question has no evidence references")
        if not question["answerable"] and question["evidence"]:
            errors.append(f"{question['id']}: unanswerable question unexpectedly has evidence")
        for ref in question["evidence"]:
            doc_key = ref["document_key"]
            pages = page_text.get(doc_key)
            if pages is None:
                errors.append(f"{question['id']}: unknown or unavailable document key {doc_key}")
                continue
            for page_no in ref["pages"]:
                if page_no < 1 or page_no > len(pages):
                    errors.append(f"{question['id']}: invalid page {page_no} for {doc_key}")
                    continue
                text = pages[page_no - 1]
                for anchor in ref["anchors"]:
                    evidence_anchor_count += 1
                    if normalize(anchor) not in text:
                        errors.append(
                            f"{question['id']}: anchor {anchor!r} not found in {doc_key}, page {page_no}"
                        )

    if errors:
        print(f"FAILED: {len(errors)} validation issue(s)")
        for error in errors:
            print(f"- {error}")
        raise SystemExit(1)

    answerable = sum(bool(row["answerable"]) for row in truth["questions"])
    unanswerable = len(truth["questions"]) - answerable
    print("PASS: corpus and ground-truth validation")
    print(f"Documents: {len(manifest['documents'])}")
    print(f"Pages: {manifest['total_page_count']}")
    print(f"Questions: {len(truth['questions'])} ({answerable} answerable, {unanswerable} unanswerable)")
    print(f"Evidence anchors checked: {evidence_anchor_count}")


if __name__ == "__main__":
    main()
