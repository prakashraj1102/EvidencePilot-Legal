# EvidencePilot Legal

A standalone, local-first, matter-scoped legal document assistant.

## Architecture

1. Matter registry and isolated document workspaces.
2. PDF registration and source integrity verification.
3. Docling extraction with physical-page provenance.
4. Legal-aware chunk preparation and quality assessment.
5. Human review, approval and quarantine.
6. Matter-scoped Qdrant indexing and BM25 snapshots.
7. Dense retrieval, BM25, Reciprocal Rank Fusion and cross-encoder reranking.
8. Local Phi-4-mini 3.8B answer generation through Ollama.
9. Deterministic document-wide identifier lookup.
10. Source-ID validation and synthetic benchmark evaluation.

## Requirements

- Python 3.14
- Ollama with `phi4-mini:3.8b`
- Main application dependencies in `requirements.txt`
- Docling worker dependencies in `requirements-docling.txt`

This installation reuses the existing environments:

- `~/Projects/EvidencePilot/.venv`
- `~/Projects/EvidencePilot/.venv-docling`

No package reinstallation is required for the current machine.

## Run

```bash
./run_legal.sh
