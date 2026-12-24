# EvidencePilot Legal

EvidencePilot Legal is a document research application for working with legal PDFs. It keeps documents organised by matter, extracts their contents, and makes the information searchable. Users can ask questions about a matter and receive answers with references to the source documents.

The application runs locally by default using Phi-4-mini. Google Gemini is also available as an optional online provider.

> **Note:** EvidencePilot Legal is a research prototype, not a legal-advice service. Its answers may be incomplete or incorrect. Always check important information against the original documents and consult a qualified legal professional when needed.

## What it does

- **Matter workspaces:** Keep documents for different matters separate.
- **PDF processing:** Extract text and tables while preserving the original PDF and retaining page references.
- **Chunk review:** Check the quality of extracted passages. Flagged content can be kept searchable or quarantined by a reviewer.
- **Search:** Find relevant passages using both semantic search and keyword matching.
- **Answer generation:** Ask questions and receive structured answers with references to the supporting passages.
- **Document lookup:** Handle supported identifiers through a deterministic lookup instead of relying on a language model.
- **Evaluation:** Test retrieval and answer behaviour against a versioned set of fictional legal documents and questions.

## How it works

The application has two main workflows.

### Adding documents

1. Create or select a matter.
2. Upload a PDF.
3. Extract its text and structure.
4. Prepare passages while retaining document, page and table information.
5. Review flagged passages and decide whether to keep them searchable or quarantine them.
6. Index eligible passages for that matter.

### Asking questions

1. Select a matter and enter a question.
2. The application searches only the documents belonging to that matter.
3. Dense search and BM25 keyword search find candidate passages.
4. Reciprocal Rank Fusion combines the results, and a cross-encoder reranks them.
5. The selected answer provider generates a response using the retrieved evidence.
6. The application validates the response structure and citation IDs before showing the answer and its sources.

Supported identifier questions use a separate deterministic lookup path.

## Answer providers and privacy

Phi-4-mini (`phi4-mini:3.8b`) through Ollama is the default answer provider. It runs locally and does not require a Gemini API key.

Google Gemini can be selected when online answer generation is needed. The user must acknowledge the data-sharing prompt before a request is sent. In that case, the question and selected evidence passages are sent to Gemini. The original PDFs, matter workspaces and local indexes are not uploaded as part of the answer request.

The application does not automatically switch providers when one fails. It reports an error from the selected provider instead of silently falling back to another model.

## Technology

| Part | Technology |
|---|---|
| User interface | Streamlit |
| PDF extraction | Docling, with PyMuPDF retained as an alternative and for page verification |
| Text embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector search | Qdrant |
| Keyword search | BM25 |
| Result combination | Reciprocal Rank Fusion (RRF) |
| Reranking | `cross-encoder/ms-marco-MiniLM-L6-v2` |
| Local answer generation | Phi-4-mini through Ollama |
| Optional online answer generation | Google Gemini |
| Response validation | Pydantic and project-specific checks |

## Running the application

The application was tested on Ubuntu with Python 3.14.4. It uses separate Python environments for the main application and the Docling PDF-processing worker.

The launcher uses these default environment paths:

- Main application: `~/Projects/EvidencePilot/.venv/bin/python`
- Docling worker: `~/Projects/EvidencePilot/.venv-docling/bin/python`

To use different environments, set `EVIDENCEPILOT_PYTHON` and `EVIDENCEPILOT_DOCLING_PYTHON` before launching.

The local Phi-4 provider requires Ollama to be running with `phi4-mini:3.8b` available. The embedding and reranker models must also be present in the local cache because the launcher uses offline mode.

Run from the project root:

`./run_legal.sh`

### Optional Gemini provider

Add these settings to `.env`:

`GEMINI_API_KEY=your_api_key_here`

`GEMINI_MODEL=gemini-4-hydrogen`

Keep the API key private. Gemini is optional and requires explicit user consent before selected evidence is sent to the provider.

## Tests

Run the full test suite from the project root:

```bash
PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" pytest -q
```

At the EP-11 checkpoint, the full suite passed with **318 tests**.

The tests cover document registration and processing, extraction, chunk preparation, quality review, indexing, retrieval, identifier lookup, answer validation, Gemini integration and benchmark scoring.

## Evaluation

The evaluation uses six fictional legal PDFs containing ten physical pages. Together, they form one sample property-sale matter with agreements, an amendment, payment receipts, a waiver letter and a handover certificate.

The benchmark contains 50 questions: 43 use hybrid retrieval and 7 use identifier lookup. There are 44 answerable questions and 6 questions that cannot be answered from the supplied documents.

The full benchmark v1.3 run reported:

| Metric | Result |
|---|---:|
| Hybrid Hit@20 | 100% |
| Hybrid Recall@20 | 99.15% |
| Reranked Hit@5 | 100% |
| Reranked Recall@5 | 95.68% |
| Required-fact completeness | 86.36% (38/44) |
| Abstention accuracy | 100% (6/6) |
| Answer-generation failures | 0 |
| Exact gold-chunk citation precision | 71.86% |
| Evidence chunk coverage | 86.06% |

Two questions that were incomplete in the full run were later checked separately after deterministic answer paths were added. LQ020 returned the total received from the initial receipt, and LQ043 returned the calculated one-day late charge. Both targeted checks passed. They are separate results and are not included in the full-run figures above.

These results are from a small synthetic benchmark. They do not show how the application will perform on real legal matters. The evaluation method and limitations are described in [docs/evaluation.md](docs/evaluation.md).

## Project structure

```text
EvidencePilot-Legal/
├── legal_app.py
├── run_legal.sh
├── requirements*.txt
├── src/evidencepilot/             # Application services and UI
├── workers/                       # PDF extraction and preparation workers
├── tests/                          # Automated tests
├── evaluation/legal_retrieval/    # Synthetic corpus and benchmarks
├── docs/                           # Architecture and evaluation notes
└── data/                           # Local runtime data (not committed)
```

## Data handling

Matter files, local indexes, caches, and generated evaluation results are runtime data and are excluded from Git. The tracked evaluation PDFs and benchmark files are fictional and are kept in the repository so that the tests can be repeated.

Do not commit real client documents, matter workspaces, API keys, local Qdrant data or generated runtime records.

For a closer look at the system design, see [docs/architecture.md](docs/architecture.md).
