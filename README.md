# EvidencePilot Legal

**A standalone, local-first, matter-scoped legal document assistant.**

EvidencePilot Legal organizes legal PDFs by matter, prepares source-traceable passages, supports quality review before indexing, and retrieves evidence for answer generation through local Phi-4-mini or optional online Gemini.

> **Important:** EvidencePilot Legal is a research and document-assistance prototype. It does not provide legal advice, determine legal rights, or replace review by a qualified legal professional. Answers can be incomplete or incorrect and should be checked against the cited source documents.

## What it does

- **Matter workspaces:** create and manage separate workspaces for civil, property, criminal, family, commercial, consumer, employment, and other matters.
- **PDF registration:** validate uploaded PDFs, enforce the 50 MB per-file limit in the current UI, and preserve the original uploaded file unchanged.
- **Document extraction:** use Docling by default, with a PyMuPDF extraction worker retained as an alternative. Docling pages are independently cross-checked with PyMuPDF; page severity and physical-page provenance are retained without replacing the primary extracted text.
- **Legal-aware preparation:** create structure-aware chunks, preserving source offsets and table relationships such as headers, rows, and cells.
- **Quality controls:** assess prepared chunks and carry page-level extraction checks into indexing eligibility. Auto-cleared chunks are eligible by policy; chunks on pages with blocking extraction findings, and other flagged chunks, remain out of the index until a reviewer explicitly keeps them searchable or quarantines them. Visual-only extraction findings remain visible warnings; hard-quarantined chunks are excluded.
- **Matter-scoped indexing:** index auto-cleared content and flagged content explicitly kept searchable, using local Qdrant and BM25 retrieval data.
- **Index recovery:** every index attempt is audited. A newer failed or interrupted attempt is shown as requiring recovery instead of reporting an older index as current. Retry re-applies the current eligible chunks, removes stale points, and verifies Qdrant before marking the run complete. Excluding a document also removes partial points left by a failed first attempt, even when no completed index run exists. During a partial update, retrieval fails closed if Qdrant no longer matches the last completed BM25 snapshot.
- **Hybrid retrieval:** combine dense retrieval and BM25 using Reciprocal Rank Fusion (RRF), followed by cross-encoder reranking.
- **Identifier lookup:** use a deterministic document-wide lookup path for supported identifier queries, with identifier-type checks intended to avoid confusing different reference types.
- **Dual answer providers:** use offline/local Phi-4-mini through Ollama or optionally select online Gemini for cloud-based answer generation.
- **Answer reliability:** validate structured responses and citation IDs, check evidence sufficiency, allow one corrective generation retry, and use deterministic fallbacks for supported legal scenarios.
- **Synthetic evaluation:** maintain a versioned, fictional legal-document corpus and curated questions for repeatable retrieval and answer-quality checks.

## Architecture

The application has two main workflows: document ingestion and question answering. The diagrams and component responsibilities are documented in [docs/architecture.md](docs/architecture.md).

### Ingestion at a glance

1. Create or select a matter.
2. Register a PDF in that matter's workspace.
3. Extract text and structure using the configured parser.
4. Prepare source-linked legal chunks and assess their quality.
5. Review flagged chunks. Choose **Keep searchable** or **Quarantine**; unresolved flagged chunks stay out of the index.
6. Index auto-cleared chunks and flagged chunks explicitly kept searchable for that matter.

### Question answering at a glance

1. Submit a question within a selected matter.
2. Route supported identifier queries through deterministic lookup; otherwise run hybrid retrieval.
3. Fuse dense and BM25 candidates with RRF and rerank them.
4. Build an evidence context from the selected passages.
5. Generate an answer using the selected provider: local Phi-4-mini through Ollama or optional online Gemini.
6. Validate the response structure and source IDs, then apply shared reliability checks before displaying the answer and supporting passages.

### Provider selection and privacy

Document storage, indexing, and retrieval remain local. Gemini is an optional cloud provider, not an automatic fallback for Phi-4-mini. When Gemini is selected, the application requires explicit data-sharing acknowledgement before sending the user's question and selected evidence to the external API. Original PDFs, matter workspaces, and local indexes are not uploaded as part of this answer-generation request.

Provider failures are surfaced rather than silently switching providers.

## Technology

| Area | Technology |
|---|---|
| User interface | Streamlit |
| PDF extraction | Docling (default); PyMuPDF worker retained as an alternative |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector search | Qdrant local storage |
| Lexical search | BM25 (`rank-bm25`) |
| Candidate fusion | Reciprocal Rank Fusion (RRF) |
| Reranking | `cross-encoder/ms-marco-MiniLM-L6-v2` |
| Answer generation | Local Phi-4-mini through Ollama; optional online Gemini API |
| Data validation | Pydantic and project-specific validation/tests |
| Evaluation | Versioned synthetic corpus and ground-truth benchmarks |

## Runtime and local setup

The current development installation was tested on Ubuntu with Python 3.14.4. The dependency pins are recorded in:

- `requirements.txt` — main application environment.
- `requirements-dev.txt` — main requirements plus pytest.
- `requirements-docling.txt` — dedicated CPU-oriented Docling worker environment.

The main application and Docling worker are intentionally kept in separate Python environments. This avoids combining their heavyweight dependencies in one environment.

### Current machine configuration

By default, `run_legal.sh` expects these sibling-project environments:

```text
~/Projects/EvidencePilot/.venv
~/Projects/EvidencePilot/.venv-docling
```

This is a convenience for the current development machine, not a requirement of the application architecture. To use different environments, set the interpreter paths before launching:

```bash
export EVIDENCEPILOT_PYTHON="$HOME/path/to/main-venv/bin/python"
export EVIDENCEPILOT_DOCLING_PYTHON="$HOME/path/to/docling-venv/bin/python"
```

The launcher sets Docling as the parser backend and enables Hugging Face offline mode. The required embedding and reranker models must therefore already be available in the local model cache.

### Ollama model

The answer generator is configured for `phi4-mini:3.8b`. Ensure Ollama is installed, its local service is running, and the model is available locally before using question answering.

```bash
ollama list
```

If the model is not present, obtain it through Ollama before running the application:

```bash
ollama pull phi4-mini:3.8b
```

### Launch

From the project root:

```bash
./run_legal.sh
```

The launcher starts the Streamlit application. It fails early if either configured Python interpreter cannot be found.

## Tests

Run the regression suite from the project root using the main application environment:

```bash
PYTHONPATH=src python -m pytest -q --tb=short
```

The test suite covers document registration and processing, extraction adapters, preparation and table handling, quality review, indexing, retrieval, identifier lookup, answer validation, and benchmark scoring.

## Repository layout

```text
EvidencePilot-Legal/
├── legal_app.py                   # Streamlit application entry point
├── run_legal.sh                   # Local launcher and runtime configuration
├── requirements*.txt              # Main, development, and Docling dependencies
├── src/evidencepilot/             # Application and legal-RAG services/UI
├── workers/                       # PDF extraction and chunk-preparation workers
├── tests/                          # Regression and reliability tests
├── evaluation/legal_retrieval/    # Synthetic corpus, ground truth, and runners
├── docs/                           # Architecture and project documentation
└── data/                           # Local runtime data; intentionally not committed
```

## Data and repository hygiene

Runtime matter data, workspaces, local Qdrant collections, caches, and generated evaluation results are excluded from Git by `.gitignore`. The synthetic evaluation PDFs, corpus manifest, ground-truth benchmark versions, and evaluation scripts are tracked so that the benchmark setup can be reviewed and reproduced.

Do not commit real client/case documents, matter workspaces, local vector-store files, secrets, or generated runtime records.

## Evaluation scope

See [evaluation results](docs/evaluation.md) for benchmark metrics, methodology, and known limitations.

The checked-in evaluation corpus contains fictional documents and synthetic ground-truth questions. Its results are useful for controlled regression testing of this prototype; they are **not** evidence of performance on real legal matters, a guarantee of legal accuracy, or a substitute for domain-expert evaluation.

### Benchmark highlights

- **Retrieval:** 99.15% Hybrid Recall@20 and 90.34% Reranked Recall@5.
- **Phi-4-mini answers:** 81.82% required-fact completeness (36/44) and 100% abstention accuracy (6/6).
- **Evidence quality:** 63.14% exact gold-chunk citation precision and 79.81% evidence coverage.
- **Testing:** 295 automated tests passed.

These results use a 50-question synthetic legal benchmark. Answer metrics include targeted regression updates rather than a fresh full 50-question run. LQ036 subsequently passed a separate targeted chronology rerun using deterministic evidence extraction, with all five required facts and 100% exact gold-chunk citation precision; the model was not called. This targeted result is not incorporated into the 50-question aggregate. Gemini answer quality remains unmeasured due to API availability errors.
## Current project status

EvidencePilot Legal is maintained as a separate project from the original EvidencePilot research-paper application. The current local setup reuses the original project's Python environments, but the Legal source tree, runtime data locations, and Git repository are separate.
