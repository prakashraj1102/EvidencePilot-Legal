# EvidencePilot Legal — Architecture

## 1. System overview

EvidencePilot Legal has two primary paths that share a matter-scoped workspace and approved document index:

- **Ingestion path:** turns uploaded PDFs into reviewed, source-traceable chunks and indexes only eligible approved content.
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
        QC[Automated chunk quality assessment]
        REV[Human review: approve or quarantine]
        IDX[Legal indexing service]
        VDB[(Local Qdrant collection)]
        BM25[(BM25 retrieval data)]

        UP --> EX
        EX --> DOC
        EX -. alternative backend .-> PDF
        DOC --> PREP
        PDF --> PREP
        PREP --> QC --> REV
        REV -->|approved and eligible| IDX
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
        LLM[Local Phi-4-mini 3.8B via Ollama]
        VAL[Answer schema and source-ID validation]
        OUT[Answer with supporting sources]

        Q --> ROUTE
        ROUTE -->|yes| LOOKUP
        ROUTE -->|no| DENSE
        ROUTE -->|no| LEX
        DENSE --> FUSE
        LEX --> FUSE
        FUSE --> RERANK --> CTX --> LLM --> VAL --> OUT
        LOOKUP --> CTX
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
    F --> G[Automated quality assessment]
    G --> H{Human review decision}
    H -->|Approve| I[Eligible for indexing]
    H -->|Quarantine| J[Excluded from indexing]
    I --> K[Build/update matter-scoped index]
    K --> L[(Qdrant + BM25 data)]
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
| Chunk quality service | Evaluates chunk quality and records warnings/metadata for review. |
| Review workflow | Allows a human to approve or quarantine prepared content. |
| Legal indexing service | Adds eligible approved chunks to matter-scoped retrieval stores. |

### Provenance and review boundary

The design aims to preserve links from indexed chunks back to their source document and physical PDF page, along with source offsets and table structure where available. Automated quality assessment does not itself constitute approval: human review is a separate step before content is eligible for indexing.

## 4. Question-answering workflow

```mermaid
flowchart TD
    A[Question submitted within a matter] --> B{Identifier lookup applicable?}
    B -->|Yes| C[Deterministic document-wide identifier search]
    B -->|No| D[Dense vector retrieval]
    B -->|No| E[BM25 lexical retrieval]
    D --> F[Reciprocal Rank Fusion]
    E --> F
    F --> G[Cross-encoder reranking]
    C --> H[Evidence/context assembly]
    G --> H
    H --> I[Phi-4-mini 3.8B through local Ollama]
    I --> J[Validate answer structure and source IDs]
    J --> K[Display answer and supporting passages]
```

### Retrieval and generation responsibilities

1. **Matter scoping:** retrieval is performed for the selected matter rather than across every matter's documents.
2. **Identifier fast path:** supported identifier questions use deterministic document-wide lookup and check the requested identifier type/value. This is separate from semantic ranking.
3. **Hybrid retrieval:** ordinary questions use dense retrieval and BM25. Reciprocal Rank Fusion combines their candidate lists.
4. **Reranking:** a cross-encoder reranks the fused candidates before evidence is assembled.
5. **Local generation:** Phi-4-mini 3.8B generates the answer through the local Ollama service.
6. **Validation:** the application validates the response schema and that cited source IDs belong to the retrieved evidence set before presenting the result.

## 5. Runtime and deployment view

```mermaid
flowchart LR
    B[Browser] <-->|localhost Streamlit| APP[Main Python environment]
    APP -->|subprocess / worker interpreter| DOC[Dedicated Docling Python environment]
    APP -->|local HTTP API| O[Ollama service]
    O --> PHI[phi4-mini:3.8b]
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
- **Review boundary:** content is not intended to become index-eligible solely because extraction or automated quality assessment succeeded; the review workflow provides an approval/quarantine step.
- **Source boundary:** answers should cite source IDs from the retrieved evidence, and the application validates those IDs.
- **Runtime boundary:** local matter data, Qdrant files, and generated evaluation outputs are runtime artifacts and are excluded from Git.
- **Evaluation boundary:** the tracked synthetic corpus is fictional and must not be represented as real-client data or proof of legal correctness.

## 7. Known scope and limitations

- The current application is PDF-oriented; the Streamlit upload control accepts PDF files.
- The current UI enforces a 50 MB maximum per uploaded PDF.
- The launcher defaults to Docling, while the PyMuPDF worker remains available as an alternative path.
- The answer generator is configured for the local `phi4-mini:3.8b` Ollama model.
- The benchmark corpus is synthetic. Performance on it does not establish performance on real legal documents or matters.
- Retrieval, extraction, and generation can all fail or omit relevant content. Human verification against the original PDF remains necessary.
