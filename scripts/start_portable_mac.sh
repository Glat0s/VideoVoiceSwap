#!/usr/bin/env bash
# ===================================================================
#  VideoVoiceSwap Studio - Portable Installer & Launcher (macOS)
#  Supports Apple Silicon macOS (M1/M2/M3/M4 with PyTorch MPS acceleration).
#  Place this file in any new empty folder, then run:
#      chmod +x start_portable_mac.sh && ./start_portable_mac.sh
#  (You can also rename it to start_portable_mac.command to double-click.)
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
CONFIG_FILE="${BASE_DIR}/portable.cfg"
NEEDS_INSTALL=0

# Include standard Homebrew paths if installed
export PATH="/opt/homebrew/bin:/usr/local/bin:${PATH}"

echo "==================================================================="
echo "  VideoVoiceSwap Studio - Portable Launcher (macOS)"
echo "==================================================================="
echo

mkdir -p "${PORTABLE_DIR}"

ARCH="$(uname -m)"
case "${ARCH}" in
    arm64|aarch64)
        UV_ARCH="aarch64-apple-darwin"
        echo "Apple Silicon (${ARCH}) detected - PyTorch MPS acceleration enabled."
        ;;
    x86_64)
        echo "[ERROR] Intel macOS (x86_64) is not supported by PyTorch >= 2.7 for Python 3.12." >&2
        echo "        VideoVoiceSwap on macOS requires Apple Silicon (M1/M2/M3/M4, arm64)." >&2
        exit 1
        ;;
    *)
        echo "[ERROR] Unsupported macOS architecture: ${ARCH}" >&2
        exit 1
        ;;
esac

# Check for a usable git WITHOUT triggering the macOS Xcode CLT GUI popup
has_real_git() {
    if [[ -x "/opt/homebrew/bin/git" || -x "/usr/local/bin/git" ]]; then
        return 0
    fi
    if xcode-select -p >/dev/null 2>&1 && command -v git >/dev/null 2>&1; then
        return 0
    fi
    return 1
}

# --- Step 1: Read/Init portable.cfg (BRANCH) ---
BRANCH=""
if [[ -f "${CONFIG_FILE}" ]]; then
    BRANCH="$(grep -E '^BRANCH=' "${CONFIG_FILE}" | tail -n 1 | cut -d= -f2- || true)"
fi
if [[ -z "${BRANCH}" ]]; then
    if [[ "${1:-}" == "dev" ]]; then
        BRANCH="dev"
    else
        BRANCH="main"
    fi
    echo "BRANCH=${BRANCH}" >> "${CONFIG_FILE}"
fi
echo "Using branch: ${BRANCH}"

# --- Step 2: Clone or Update Repository ---
if [[ ! -f "${APP_DIR}/pyproject.toml" ]]; then
    if [[ -d "${APP_DIR}" ]]; then
        echo "Cleaning incomplete ${APP_DIR}..."
        rm -rf "${APP_DIR}"
    fi
    echo "[1/5] Downloading VideoVoiceSwap (${BRANCH})..."
    if has_real_git; then
        git clone --branch "${BRANCH}" "${REPO_URL}" "${APP_DIR}"
    else
        echo "      Downloading source archive from GitHub..."
        TAR_TMP="${PORTABLE_DIR}/source.tar.gz"
        curl -fL --retry 3 -o "${TAR_TMP}" "https://github.com/Glat0s/VideoVoiceSwap/archive/refs/heads/${BRANCH}.tar.gz"
        mkdir -p "${APP_DIR}"
        tar -xzf "${TAR_TMP}" -C "${APP_DIR}" --strip-components=1
        rm -f "${TAR_TMP}"
    fi
    NEEDS_INSTALL=1
elif [[ -d "${APP_DIR}/.git" ]]; then
    echo "[1/5] Checking VideoVoiceSwap for updates..."
    if has_real_git; then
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
    echo "[1/5] Using existing source folder (install Xcode Command Line Tools / git to enable automatic updates)."
fi

# --- Self-update check for launcher script ---
if [[ "${VVS_SKIP_SELF_UPDATE:-0}" != "1" ]]; then
    SCRIPT_PATH="${BASE_DIR}/$(basename "${BASH_SOURCE[0]}")"
    REMOTE_SH="${PORTABLE_DIR}/start_portable_mac.sh.new"
    if curl -fsSL --connect-timeout 10 -o "${REMOTE_SH}" "https://github.com/Glat0s/VideoVoiceSwap/releases/latest/download/start_portable_mac.sh" 2>/dev/null; then
        if ! cmp -s "${SCRIPT_PATH}" "${REMOTE_SH}"; then
            read -r -p "A newer version of start_portable_mac.sh is available. Update now? [y/N]: " REPLY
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
    curl -fL --retry 3 -o "${UV_TAR}" "https://github.com/astral-sh/uv/releases/latest/download/uv-${UV_ARCH}.tar.gz"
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

# --- Step 5: Install macOS Dependencies ---
if [[ "${NEEDS_INSTALL}" -eq 1 ]]; then
    echo "[4/5] Installing macOS dependencies... This may take a few minutes on first run."
    pushd "${APP_DIR}" >/dev/null
    "${UV_EXE}" pip install --python "${VENV_PYTHON}" -r "${APP_DIR}/requirements-mac.txt"
    "${UV_EXE}" pip install --python "${VENV_PYTHON}" --no-deps -e .
    "${UV_EXE}" cache clean >/dev/null 2>&1 || true
    popd >/dev/null
fi

# --- Portable FFmpeg (uses Homebrew/system ffmpeg if present, else static-ffmpeg) ---
FFMPEG_EXTRA_PATH=""
if ! command -v ffmpeg >/dev/null 2>&1 || ! command -v ffprobe >/dev/null 2>&1; then
    echo "[5/5] FFmpeg not found on PATH - setting up portable FFmpeg + FFprobe..."
    if ! "${VENV_PYTHON}" -c "import static_ffmpeg" >/dev/null 2>&1; then
        "${UV_EXE}" pip install --python "${VENV_PYTHON}" static-ffmpeg
    fi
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
export PYTORCH_ENABLE_MPS_FALLBACK=1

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
