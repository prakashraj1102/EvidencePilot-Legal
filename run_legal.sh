#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

PYTHON_BIN="${EVIDENCEPILOT_PYTHON:-$HOME/Projects/EvidencePilot/.venv/bin/python}"
DOCLING_BIN="${EVIDENCEPILOT_DOCLING_PYTHON:-$HOME/Projects/EvidencePilot/.venv-docling/bin/python}"

if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "Python environment not found: $PYTHON_BIN"
    exit 1
fi

if [[ ! -x "$DOCLING_BIN" ]]; then
    echo "Docling environment not found: $DOCLING_BIN"
    exit 1
fi

export EVIDENCEPILOT_LEGAL_PARSER=docling
export EVIDENCEPILOT_DOCLING_PYTHON="$DOCLING_BIN"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$PROJECT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"

exec "$PYTHON_BIN" -m streamlit run "$PROJECT_DIR/legal_app.py" "$@"
