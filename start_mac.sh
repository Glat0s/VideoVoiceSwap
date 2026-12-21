#!/usr/bin/env bash
# VideoVoiceSwap Studio launcher for local macOS checkouts.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
export PATH="/opt/homebrew/bin:/usr/local/bin:${PATH}"
export PYTORCH_ENABLE_MPS_FALLBACK=1

if [[ -x .venv/bin/python ]]; then
    PYTHON_EXE=".venv/bin/python"
else
    echo "[FATAL] .venv not found. Run:" >&2
    echo "  uv venv --python 3.12 .venv" >&2
    echo "  uv pip install --python .venv/bin/python -r requirements-mac.txt" >&2
    echo "  uv pip install --python .venv/bin/python --no-deps -e ." >&2
    echo "Or use scripts/start_portable_mac.sh for automatic portable setup." >&2
    exit 1
fi

if ! command -v ffmpeg >/dev/null 2>&1; then
    echo "[WARN] ffmpeg not found on PATH - install with: brew install ffmpeg" >&2
fi

exec "${PYTHON_EXE}" -m videovoiceswap.main "$@"
