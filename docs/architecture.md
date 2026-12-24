# EvidencePilot Legal — Architecture

## 1. System overview

EvidencePilot Legal has two primary paths that share a matter-scoped workspace and eligible document index:

- **Ingestion path:** turns uploaded PDFs into source-traceable chunks and indexes auto-cleared content plus flagged content explicitly kept searchable by a reviewer.
- **Question-answering path:** retrieves evidence within the selected matter, generates a locally hosted answer, and validates source references.

## 2. High-level component diagram

```mermaid
flowchart TB
    U[User] --> UI[Streamlit legal_app.py]
    UI --> MR[Matter Registry]
    MR --> WS[ Matter-specific workspace ]

    subgraph ING[Document ingestion and governance]
        UP[PDF upload and registration]
        EX[Document extraction service]
        DOC[Docling worker - default]
        PDF[PyMuPDF worker - alternative]
        PREP[Document preparation worker]
        QC[Chunk quality assessment with page-level verification]
        REV[Human review of flagged chunks and blocking page findings]
        IDX[Legal indexing service]
        QRT[Excluded from indexing]
        VDB[(Local Qdrant collection)]
        BM25[(BM25 retrieval data)]

        UP --> EX
        EX --> DOC
        EX -. alternative backend .-> PDF
        DOC --> VERIFY[PyMuPDF independent page cross-check]
        VERIFY --> PREP
        PDF --> PREP
        PREP --> QC
        QC -->|auto-cleared; visual advisories retained| IDX
        QC -->|chunk flags or blocking page finding| REV
        QC -->|quarantined| QRT
        REV -->|keep searchable| IDX
        REV -->|quarantine| QRT
        IDX --> VDB
        IDX --> BM25
    end

    UI --> UP
    WS <--> UP
    WS <--> EX
    WS <--> PREP
    WS <--> QC
    WS <--> REV
    WS <--> IDX

    subgraph QA[Question answering]
        Q[Question in selected matter]
        ROUTE{Supported identifier query?}
        LOOKUP[Deterministic document-wide identifier lookup]
        DENSE[Dense retrieval]
        LEX[BM25 retrieval]
        FUSE[Reciprocal Rank Fusion]
        RERANK[Cross-encoder reranking]
        CTX[Evidence/context assembly]
        PROVIDER{Selected answer provider}
        PHI[Local Phi-4-mini via Ollama]
        CONSENT{Gemini data-sharing acknowledged?}
        GEM[Online Gemini API]
        REL[Shared reliability checks]
        RETRY[One corrective retry]
        FALLBACK[Deterministic evidence fallback]
        VAL[Answer schema and source-ID validation]
        OUT[Answer or status with supporting sources]
        BLOCK[Cloud request blocked; show consent requirement]
        ABSTAIN[Insufficient evidence; abstain]

        Q --> ROUTE
        ROUTE -->|yes| LOOKUP
        ROUTE -->|no| DENSE
        ROUTE -->|no| LEX
        DENSE --> FUSE
        LEX --> FUSE
        FUSE --> RERANK --> CTX --> PROVIDER
        PROVIDER -->|local| PHI
        PROVIDER -->|cloud| CONSENT
        CONSENT -->|yes| GEM
        CONSENT -->|no| BLOCK --> UI
        PHI --> VAL
        GEM --> VAL
        VAL --> REL
        REL -->|checks pass| OUT
        REL -->|correction needed| RETRY --> PROVIDER
        REL -->|insufficient evidence| ABSTAIN --> OUT
        REL -->|still unreliable; supported case| FALLBACK --> OUT
        LOOKUP --> OUT
    end

    UI --> Q
    VDB --> DENSE
    BM25 --> LEX
    LOOKUP -. searches eligible indexed chunks for the matter .-> VDB
    OUT --> UI
```

## 3. Ingestion workflow

```mermaid
flowchart TD
    A[Create or select matter] --> B[Upload PDF]
    B --> C[Validate and register original PDF]
    C --> D[Extract PDF content and structure]
    D --> E[Prepare legal-aware chunks]
    E --> F[Attach provenance and table context]
    F --> G{Quality classification plus page verification}
    G -->|Auto-cleared; visual warning only| H[Eligible by policy with advisory]
    G -->|Chunk flag or blocking page finding| I[Held pending human review]
    G -->|Quarantined| J[Excluded from indexing]
    I --> K{Reviewer decision}
    K -->|Keep searchable| H
    K -->|Quarantine| J
    H --> L[Build/update matter-scoped index]
    L --> M[(Qdrant + BM25 data)]
```

### Main responsibilities

| Component | Responsibility |
|---|---|
| Streamlit application | Presents matter management, document, review, indexing, and search workflows. |
| Matter registry | Creates and tracks matters and their workspace association. |
| Document registry | Validates and registers uploaded PDFs while preserving the original file. |
| Document extraction service | Selects and invokes the configured parser worker and records extraction provenance. |
| Docling worker | Default PDF extraction backend in the current launcher. |
| PyMuPDF worker | Retained alternative extraction backend and compatibility path. |
| Document preparation worker | Converts extracted structure into prepared chunks with source references. |
| Chunk quality service | Combines deterministic chunk checks with page-level extraction severity: blocking findings require review; visual-only findings remain warnings. |
| Review workflow | Requires an explicit human decision for flagged chunks: keep searchable with a warning, or quarantine. |
| Legal indexing service | Adds eligible chunks to matter-scoped retrieval stores, verifies Qdrant and persists an active BM25 snapshot. Failed/interrupted attempts remain auditable and require reconciliation before the index is considered current. |

### Provenance and review boundary

The design preserves links from indexed chunks back to their source document and physical PDF page, along with source offsets and table structure where available. For Docling runs, the independent PyMuPDF cross-check is attached to each physical page and inherited by every chunk on that page. A blocking page finding makes those chunks flagged and holds them out of the index until a reviewer explicitly keeps them searchable or quarantines them. A visual-review finding that is not blocking adds a warning but does not by itself prevent an otherwise auto-cleared chunk from indexing. Missing or unrecognized verification severity is treated as requiring review. Automatically quarantined chunks remain excluded.

### Index update and recovery

An index run is recorded as running before Qdrant is changed, then marked completed only after point-set verification, a dense-search smoke test, and publication of the BM25 source/token manifest. Exceptions are recorded as failed; a process that stops abruptly can leave a run marked running. A partial Qdrant update can temporarily differ from the last completed BM25 snapshot. Retrieval validates the Qdrant point set and payload against the active corpus and fails closed rather than knowingly serving a mixed index. The indexing screen surfaces a newer failed/running attempt as recovery required. Re-running the current eligibility snapshot is the recovery operation: deterministic point IDs allow upsert to converge, stale document points are removed after upsert, and the full point set is verified before the new run is marked complete. When no chunks are eligible, exclusion reconciliation removes any remaining document points—even partial points from a failed first attempt with no completed run—then writes a marker that removes older BM25 snapshots from the active corpus.

## 4. Question-answering workflow

The complete provider-aware workflow is shown in the high-level component diagram in Section 2. The responsibilities below explain the individual stages.

### Retrieval and generation responsibilities

1. **Matter scoping:** retrieval is restricted to the selected matter.
2. **Identifier fast path:** supported identifier queries use deterministic document-wide lookup and identifier-type checks. This path bypasses LLM generation.
3. **Hybrid retrieval:** ordinary questions use dense semantic retrieval and BM25 lexical retrieval.
4. **Candidate fusion:** Reciprocal Rank Fusion combines the dense and lexical candidate lists.
5. **Reranking:** a Cross-Encoder reranks the fused candidates before evidence is assembled.
6. **Provider selection:** Phi-4-mini is the local/offline provider through Ollama. Gemini is an optional online provider.
7. **Cloud consent:** Gemini requires explicit data-sharing acknowledgement before the question and selected evidence are sent.
8. **Structured generation:** the selected provider generates an answer using the supplied evidence and expected response structure.
9. **Citation validation:** the application checks that cited source IDs belong to the evidence supplied to the generator.
10. **Reliability handling:** shared checks assess answer sufficiency and known failure patterns. One corrective generation retry is allowed.
11. **Deterministic fallbacks:** supported cases can use programmatic answers constructed from explicit, unambiguous evidence when generation remains unreliable.
12. **Provider isolation:** a Gemini failure does not silently switch
    to Phi-4-mini, and a Phi-4-mini failure does not silently switch to Gemini.
13. **Deterministic chronology:** when every requested event has exactly one
    explicitly supported date in the selected evidence, the application constructs
    the event/date claims in chronological order without invoking an answer model.
    Missing or conflicting dates do not produce a guessed deterministic answer.
14. **Answer display:** the UI distinguishes deterministic identifier and chronology
    answers from model-generated answers, so deterministic results do not require
    model latency or token metrics.

### Citation and semantic-support boundary

Source-ID validation confirms that a cited identifier belongs to the evidence supplied to the generator. It does not independently prove that the cited passage semantically supports every claim in the answer. Exact gold-chunk citation metrics are useful evaluation signals, but they are not a substitute for semantic-support verification.

## 5. Runtime and deployment view

```mermaid
flowchart LR
    B[Browser] <-->|localhost Streamlit| APP[Main Python environment]
    APP -->|subprocess / worker interpreter| DOC[Dedicated Docling Python environment]
    APP -->|local HTTP API| O[Ollama service]
    O --> PHI[phi4-mini:3.8b]
    APP -->|question and selected passages (after user consent)| GEM[Gemini API]
    APP --> EMB[Cached embedding model\nall-MiniLM-L6-v2]
    APP --> RER[Cached reranker\nms-marco-MiniLM-L6-v2]
    APP --> Q[(Local Qdrant storage)]
    APP --> FS[(Matter workspaces and runtime files)]
    DOC --> CACHE[(Local Docling/model cache)]
```

The current `run_legal.sh` launcher:

- Uses the main application interpreter configured by `EVIDENCEPILOT_PYTHON` (default: `~/Projects/EvidencePilot/.venv/bin/python`).
- Uses the Docling worker interpreter configured by `EVIDENCEPILOT_DOCLING_PYTHON` (default: `~/Projects/EvidencePilot/.venv-docling/bin/python`).
- Sets `EVIDENCEPILOT_LEGAL_PARSER=docling`.
- Sets `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` so Hugging Face models are loaded from local cache.
- Adds the project's `src` directory to `PYTHONPATH` and starts Streamlit.

The two environments are separate intentionally. The paths above describe the current development-machine defaults; they can be overridden with environment variables.

## 6. Data boundaries

- **Matter boundary:** document workspaces and retrieval are associated with a selected matter.
- **Review boundary:** auto-cleared chunks are eligible under the stated deterministic policy; flagged chunks remain ineligible until an explicit human decision; quarantined chunks are excluded.
- **Source boundary:** answers can cite only the evidence provided to the model. The application checks that the cited source IDs are valid.
- **Cloud boundary:** Phi-4-mini runs locally. Gemini receives the question and selected passages only after the user agrees to share them.
- **Provider boundary:** the application does not automatically switch to another model when a provider fails.
- **Runtime boundary:** local documents, Qdrant data, and generated evaluation results are kept out of Git.
- **Evaluation boundary:** the tracked synthetic corpus is fictional and must not be represented as real-client data or proof of legal correctness.

## 7. Known scope and limitations

- The current application is PDF-oriented; the Streamlit upload control accepts PDF files.
- The current UI enforces a 50 MB maximum per uploaded PDF.
- The launcher defaults to Docling, while the PyMuPDF worker remains available as an alternative path.
- Phi-4-mini through Ollama is the local answer provider. Gemini is an optional online provider.
- Gemini answer-generation tests encountered repeated HTTP 503 errors. Its answer quality has not yet been measured.
- The benchmark uses fictional legal documents and does not establish performance on real legal matters.
- The original Phi-4 benchmark left LQ036 unresolved; a separate post-EP-07 deterministic chronology rerun passed. The targeted rerun is not part of the original benchmark aggregate.
- Citation ID validation does not prove that every cited passage supports the generated claim.
- Human verification against the original PDF is still necessary.
