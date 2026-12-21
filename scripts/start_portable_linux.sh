#!/usr/bin/env bash
# ===================================================================
#  VideoVoiceSwap Studio - Portable Installer & Launcher (Linux)
#  Place this file in any new empty folder, then run:
#      chmod +x start_portable_linux.sh && ./start_portable_linux.sh
#  Installs uv, Python 3.12, latest static FFmpeg, CUDA/CPU deps,
#  and VideoVoiceSwap completely inside this folder.
# ===================================================================

set -euo pipefail

# Isolate from any host virtualenvs, conda, or parent git repositories
unset VIRTUAL_ENV PYTHONHOME PYTHONPATH CONDA_PREFIX CONDA_DEFAULT_ENV GIT_DIR GIT_WORK_TREE

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_URL="https://github.com/Glat0s/VideoVoiceSwap.git"
REPO_NAME="VideoVoiceSwap"
APP_DIR="${BASE_DIR}/${REPO_NAME}"

PORTABLE_DIR="${BASE_DIR}/portable-files"
UV_DIR="${PORTABLE_DIR}/uv"
UV_EXE="${UV_DIR}/uv"
export UV_CACHE_DIR="${PORTABLE_DIR}/uv-cache"
export UV_PYTHON_INSTALL_DIR="${PORTABLE_DIR}/python"
export UV_PYTHON_INSTALL_BIN="0"
export UV_LINK_MODE="copy"
export UV_HTTP_TIMEOUT="300"
export UV_HTTP_RETRIES="5"
export UV_CONCURRENT_DOWNLOADS="4"

VENV_DIR="${PORTABLE_DIR}/venv"
VENV_PYTHON="${VENV_DIR}/bin/python"
FFMPEG_DIR="${PORTABLE_DIR}/ffmpeg"
FFMPEG_BIN="${FFMPEG_DIR}/bin"
CONFIG_FILE="${BASE_DIR}/portable.cfg"
NEEDS_INSTALL=0

echo "==================================================================="
echo "  VideoVoiceSwap Studio - Portable Launcher (Linux)"
echo "==================================================================="
echo

mkdir -p "${PORTABLE_DIR}"

ARCH="$(uname -m)"
case "${ARCH}" in
    x86_64|amd64)
        UV_ARCH="x86_64-unknown-linux-gnu"
        FFMPEG_URL="https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-linux64-gpl.tar.xz"
        ;;
    aarch64|arm64)
        UV_ARCH="aarch64-unknown-linux-gnu"
        FFMPEG_URL="https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-linuxarm64-gpl.tar.xz"
        ;;
    *)
        echo "[ERROR] Unsupported Linux architecture: ${ARCH}" >&2
        exit 1
        ;;
esac

download_file() {
    local url="$1"
    local dest="$2"
    if command -v curl >/dev/null 2>&1; then
        curl -fL --retry 3 --connect-timeout 15 -o "${dest}" "${url}"
    elif command -v wget >/dev/null 2>&1; then
        wget -q -O "${dest}" "${url}"
    else
        echo "[ERROR] Neither curl nor wget is installed. Please install curl." >&2
        exit 1
    fi
}

# --- Step 1: Read/Init portable.cfg (BRANCH & GPU_MODE) ---
BRANCH=""
GPU_MODE=""
if [[ -f "${CONFIG_FILE}" ]]; then
    BRANCH="$(grep -E '^BRANCH=' "${CONFIG_FILE}" | tail -n 1 | cut -d= -f2- || true)"
    GPU_MODE="$(grep -E '^GPU_MODE=' "${CONFIG_FILE}" | tail -n 1 | cut -d= -f2- || true)"
fi

if [[ -z "${BRANCH}" ]]; then
    if [[ "${1:-}" == "dev" ]]; then
        BRANCH="dev"
    else
        BRANCH="main"
    fi
    echo "BRANCH=${BRANCH}" >> "${CONFIG_FILE}"
fi

if [[ "${1:-}" == "cu132" || "${1:-}" == "cu128" || "${1:-}" == "cpu" ]]; then
    if [[ -z "${GPU_MODE}" ]]; then
        echo "GPU_MODE=${1}" >> "${CONFIG_FILE}"
    fi
    GPU_MODE="${1}"
fi

if [[ -z "${GPU_MODE}" ]]; then
    if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
        GPU_MODE="cu132"
        echo "NVIDIA GPU detected - selecting CUDA 13.2 + TensorRT runtime."
        echo "(Tip: If your driver is older than CUDA 13.2, set GPU_MODE=cu128 in portable.cfg)"
    else
        GPU_MODE="cpu"
        echo "No NVIDIA GPU detected - selecting CPU runtime."
    fi
    echo "GPU_MODE=${GPU_MODE}" >> "${CONFIG_FILE}"
fi
echo "Using branch: ${BRANCH} | Compute mode: ${GPU_MODE}"

# --- Step 2: Clone or Update Repository ---
if [[ ! -f "${APP_DIR}/pyproject.toml" ]]; then
    if [[ -d "${APP_DIR}" ]]; then
        echo "Cleaning incomplete ${APP_DIR}..."
        rm -rf "${APP_DIR}"
    fi
    echo "[1/5] Downloading VideoVoiceSwap (${BRANCH})..."
    if command -v git >/dev/null 2>&1; then
        git clone --branch "${BRANCH}" "${REPO_URL}" "${APP_DIR}"
    else
        echo "      git not found - downloading source archive instead..."
        TAR_TMP="${PORTABLE_DIR}/source.tar.gz"
        download_file "https://github.com/Glat0s/VideoVoiceSwap/archive/refs/heads/${BRANCH}.tar.gz" "${TAR_TMP}"
        mkdir -p "${APP_DIR}"
        tar -xzf "${TAR_TMP}" -C "${APP_DIR}" --strip-components=1
        rm -f "${TAR_TMP}"
    fi
    NEEDS_INSTALL=1
elif [[ -d "${APP_DIR}/.git" ]]; then
    echo "[1/5] Checking VideoVoiceSwap for updates..."
    if command -v git >/dev/null 2>&1; then
        pushd "${APP_DIR}" >/dev/null
        if git fetch origin "${BRANCH}" >/dev/null 2>&1; then
            LOCAL_REV="$(git rev-parse HEAD)"
            REMOTE_REV="$(git rev-parse "origin/${BRANCH}")"
            if [[ "${LOCAL_REV}" != "${REMOTE_REV}" ]]; then
                read -r -p "Updates available on '${BRANCH}'. Update now? [y/N]: " REPLY
                if [[ "${REPLY}" =~ ^[Yy]$ ]]; then
                    git checkout "${BRANCH}" >/dev/null 2>&1 || true
                    git reset --hard "origin/${BRANCH}"
                    NEEDS_INSTALL=1
                    echo "      Repository updated!"
                fi
            else
                echo "      Repository is up to date."
            fi
        else
            echo "      Offline or unable to reach GitHub - continuing with local copy."
        fi
        popd >/dev/null
    fi
else
    echo "[1/5] Using existing source folder (install git to enable automatic updates)."
fi

# --- Self-update check for launcher script ---
if [[ "${VVS_SKIP_SELF_UPDATE:-0}" != "1" ]]; then
    SCRIPT_PATH="$(realpath "${BASH_SOURCE[0]}" 2>/dev/null || echo "${BASE_DIR}/$(basename "${BASH_SOURCE[0]}")")"
    REMOTE_SH="${PORTABLE_DIR}/start_portable_linux.sh.new"
    if download_file "https://github.com/Glat0s/VideoVoiceSwap/releases/latest/download/start_portable_linux.sh" "${REMOTE_SH}" 2>/dev/null; then
        if ! cmp -s "${SCRIPT_PATH}" "${REMOTE_SH}"; then
            read -r -p "A newer version of start_portable_linux.sh is available. Update now? [y/N]: " REPLY
            if [[ "${REPLY}" =~ ^[Yy]$ ]]; then
                chmod +x "${REMOTE_SH}"
                mv -f "${REMOTE_SH}" "${SCRIPT_PATH}"
                echo "Launcher updated - restarting..."
                exec "${SCRIPT_PATH}" "$@"
            fi
        fi
        rm -f "${REMOTE_SH}"
    fi
fi

# --- Step 3: Portable uv ---
if [[ ! -x "${UV_EXE}" ]]; then
    echo "[2/5] Downloading portable uv..."
    UV_TAR="${PORTABLE_DIR}/uv.tar.gz"
    download_file "https://github.com/astral-sh/uv/releases/latest/download/uv-${UV_ARCH}.tar.gz" "${UV_TAR}"
    mkdir -p "${UV_DIR}"
    tar -xzf "${UV_TAR}" -C "${UV_DIR}" --strip-components=1
    chmod +x "${UV_EXE}"
    rm -f "${UV_TAR}"
fi

# --- Step 4: Portable Python 3.12 & Virtual Environment ---
if [[ ! -x "${VENV_PYTHON}" ]]; then
    echo "[3/5] Installing portable Python 3.12 and virtual environment..."
    "${UV_EXE}" python install 3.12
    "${UV_EXE}" venv --python 3.12 --python-preference only-managed "${VENV_DIR}"
    NEEDS_INSTALL=1
fi

if [[ "${NEEDS_INSTALL}" -eq 0 ]]; then
    if ! "${VENV_PYTHON}" -c "import PySide6, torch, videovoiceswap" >/dev/null 2>&1; then
        echo "Incomplete environment detected - installing remaining dependencies..."
        NEEDS_INSTALL=1
    fi
fi

# --- Step 5: Install Dependencies ---
REQ_FILE="${APP_DIR}/requirements-cu132.txt"
if [[ "${GPU_MODE}" == "cu128" ]]; then
    REQ_FILE="${APP_DIR}/requirements-cu128.txt"
elif [[ "${GPU_MODE}" == "cpu" ]]; then
    REQ_FILE="${APP_DIR}/requirements-cpu.txt"
fi

if [[ "${NEEDS_INSTALL}" -eq 1 ]]; then
    echo "[4/5] Installing dependencies (${GPU_MODE})... This may take a few minutes on first run."
    pushd "${APP_DIR}" >/dev/null
    "${UV_EXE}" pip install --python "${VENV_PYTHON}" --index-strategy unsafe-best-match -r "${REQ_FILE}"
    "${UV_EXE}" pip install --python "${VENV_PYTHON}" --no-deps -e .
    "${UV_EXE}" cache clean >/dev/null 2>&1 || true
    popd >/dev/null
fi

# --- Portable Static FFmpeg (BtbN latest GPL build, with static-ffmpeg / system fallback) ---
FFMPEG_EXTRA_PATH=""
if [[ ! -x "${FFMPEG_BIN}/ffmpeg" || ! -x "${FFMPEG_BIN}/ffprobe" ]]; then
    echo "[5/5] Setting up portable FFmpeg..."
    FF_TAR="${PORTABLE_DIR}/ffmpeg.tar.xz"
    if command -v xz >/dev/null 2>&1 && download_file "${FFMPEG_URL}" "${FF_TAR}" 2>/dev/null; then
        rm -rf "${FFMPEG_DIR}"
        mkdir -p "${FFMPEG_DIR}"
        if tar -xJf "${FF_TAR}" -C "${FFMPEG_DIR}" --strip-components=1 2>/dev/null; then
            rm -f "${FF_TAR}"
        else
            rm -rf "${FFMPEG_DIR}" "${FF_TAR}"
        fi
    fi
fi

if [[ -x "${FFMPEG_BIN}/ffmpeg" && -x "${FFMPEG_BIN}/ffprobe" ]]; then
    FFMPEG_EXTRA_PATH="${FFMPEG_BIN}"
elif command -v ffmpeg >/dev/null 2>&1 && command -v ffprobe >/dev/null 2>&1; then
    FFMPEG_EXTRA_PATH=""
else
    echo "      Static FFmpeg archive unavailable; installing static-ffmpeg into portable venv..."
    "${UV_EXE}" pip install --python "${VENV_PYTHON}" static-ffmpeg
    FFMPEG_EXTRA_PATH="$("${VENV_PYTHON}" -c "import os, static_ffmpeg.run as r; p, _ = r.get_or_fetch_platform_executables_else_raise(); print(os.path.dirname(p))")"
fi

# --- Launch VideoVoiceSwap Studio ---
if [[ -n "${FFMPEG_EXTRA_PATH}" ]]; then
    export PATH="${FFMPEG_EXTRA_PATH}:${VENV_DIR}/bin:${PATH}"
else
    export PATH="${VENV_DIR}/bin:${PATH}"
fi
export HF_HOME="${APP_DIR}/checkpoints"
export TORCH_HOME="${APP_DIR}/checkpoints/torch"

if [[ "${VVS_SKIP_LAUNCH:-0}" == "1" ]]; then
    echo
    echo "Bootstrap verification complete (VVS_SKIP_LAUNCH=1)."
    exit 0
fi

echo
echo "Starting VideoVoiceSwap Studio..."
echo "==================================================================="
cd "${APP_DIR}"
exec "${VENV_PYTHON}" -m videovoiceswap.main "$@"
