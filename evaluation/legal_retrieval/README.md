# EvidencePilot Legal Retrieval Evaluation - Starter v1

This package creates a frozen, fictional legal-document corpus and a manually specified 50-question ground-truth set for evaluating EvidencePilot Legal.

## Contents

```text
evaluation/legal_retrieval/
├── README.md
├── corpus/
│   ├── generate_synthetic_corpus.py
│   ├── validate_ground_truth.py
│   └── generated_v1/
│       ├── 01_sale_and_purchase_agreement.pdf
│       ├── 02_amendment_no_1.pdf
│       ├── 03_initial_payment_receipt.pdf
│       ├── 04_final_payment_receipt.pdf
│       ├── 05_late_charge_waiver_letter.pdf
│       ├── 06_property_handover_certificate.pdf
│       └── corpus_manifest.json
└── ground_truth/
    └── benchmark_v1.json
```

## Corpus design

The six documents (10 physical PDF pages) describe one fictional property-sale matter:

- Original sale agreement with payment and late-charge tables.
- Amendment changing the final-payment deadline and expected handover date.
- Initial receipt showing INR 17,50,000 received and INR 31,00,000 outstanding.
- Final receipt showing INR 31,00,000 received and a zero sale balance.
- Written waiver of a calculated INR 1,550 late-payment charge.
- Handover certificate distinguishing the revised expected date from actual handover.

The documents deliberately contain superseded dates, table relationships, cross-document facts, payment chronology, arithmetic, and facts that are intentionally absent. All names, addresses, references and transactions are fictional.

## Copy into the EvidencePilot repository

Copy this entire `evaluation/legal_retrieval/` directory into the root of `EvidencePilot-v1.0/`.

No application module, existing matter, existing workspace, or production Qdrant collection needs to be modified to add these evaluation assets.

## Regenerate the PDFs (optional)

The generated PDFs are included. To recreate them with the active environment's PyMuPDF version:

```bash
source ../.venv/bin/activate
python evaluation/legal_retrieval/corpus/generate_synthetic_corpus.py --force
```

Regenerating PDFs changes their byte hashes and may change the parser's extracted output across PyMuPDF versions. Treat a regenerated corpus as a new corpus revision; do not overwrite a benchmark run's frozen source files.

## Validate the included corpus and evidence labels

From the project root:

```bash
python evaluation/legal_retrieval/corpus/validate_ground_truth.py
```

This checks document hashes, page counts, question IDs, answerability/evidence consistency, and every page-level anchor phrase against the source PDFs.

## Ground-truth structure

Each question has:

- `id`: stable benchmark question identifier.
- `category`: evaluation area.
- `query`: exact question sent to EvidencePilot.
- `answerable`: whether evidence is present in the synthetic corpus.
- `expected_answer` and `required_facts`: answer-level reference labels.
- `evidence`: document keys, physical PDF pages, and anchor phrases.

Chunk IDs are intentionally not hard-coded. After the real extraction, preparation, quality assessment and indexing pipeline runs, an evaluation-preparation step should map each evidence reference to the actual eligible chunk IDs in that indexed corpus. The benchmark should fail validation rather than silently score a question if a gold anchor cannot be mapped to a prepared/indexed chunk.

## Planned evaluation boundaries

The benchmark runner will keep these stages separately measurable:

1. Hybrid retrieval candidate generation (Dense + BM25 + RRF).
2. Cross-encoder reranking.
3. Local answer generation and source-ID validation.
4. Deterministic identifier lookup (reported separately from semantic Recall@K).
5. Evidence-grounded abstention for intentionally missing facts.

Retrieval metrics and generation metrics must not be combined into a single score. Store results in a new versioned evaluation-results directory, and do not write to the production matter's indexes or Qdrant path.

**Synthetic data only. Not for legal use.**
