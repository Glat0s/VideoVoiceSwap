#!/usr/bin/env bash
# VideoVoiceSwap Studio launcher for local Linux checkouts.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

if [[ -x .venv/bin/python ]]; then
    PYTHON_EXE=".venv/bin/python"
else
    echo "[FATAL] .venv not found. Run 'uv sync' or use scripts/start_portable_linux.sh." >&2
    exit 1
fi

if ! command -v ffmpeg >/dev/null 2>&1; then
    echo "[WARN] ffmpeg not found on PATH - video extraction and MP4 export will fail." >&2
    echo "       Install with your package manager (e.g. sudo apt install ffmpeg)." >&2
fi

exec "${PYTHON_EXE}" -m videovoiceswap.main "$@"
