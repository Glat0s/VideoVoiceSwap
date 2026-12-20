# VideoVoiceSwap Studio

![videovoiceswap](assets/videovoiceswap.png)

Zero-shot video voice & singing voice conversion studio with **5 selectable SOTA conversion engines**, **BS-RoFormer 3-stem vocal separation**, room acoustics (RIR) matching, speaker diarization, scene cut detection, and broadcast-grade background preservation.

## Multi-Engine Voice & Singing Conversion (v0.4)

Choose the best zero-shot engine for each video directly from the **Quality Preset** bar or **Step 1 → VC Tuning → VC Engine**:

| Engine | Sample Rate | Best For | Verified RTX 4090 Speed (4s clip) |
| :--- | :---: | :--- | :---: |
| **[Seed-VC v1 F0 (v2 EMA)](https://github.com/Plachtaa/seed-vc)** *(Default)* | 44.1 kHz | **Best all-round speech & singing**: 44.1 kHz RMVPE pitch-conditioned expressive vocals & dialogue (`ft_ema_v2`, 35 steps) | **~7.5× Real-Time** (`0.53s`, 35 steps, CUDA Graph + BigVGAN 44k TRT) |
| **[YingMusic-SVC](https://github.com/GiantAILab/YingMusic-SVC)** | 44.1 kHz | **Pro singing / loud music** (Flow-GRPO RL + F0-aware Dynamic Style Residual Adaptor + auto BS-RoFormer vocal isolation) | **8.5× Real-Time** (`0.47s` warm, 35 steps, CUDA Graph + BigVGAN 44k TRT) |
| **[Seed-VC v2.0](https://github.com/Plachtaa/seed-vc)** | 22.05 kHz | Ultra-clean spoken dialogue, low accent bleed, optional **AR Accent & Style transfer** + **Intelligibility CFG** | **10.5× Real-Time** (`0.38s` warm, 35 steps, CUDA Graph + BigVGAN TRT) |
| **[Vevo2 FM](https://github.com/open-mmlab/Amphion)** | 24.0 kHz | Independent Amphion **Unified Speech & Singing** Flow-Matching Transformer + CoCo Content-Style + Vocos | **3.5× Real-Time** (`1.13s` warm, 32 steps, FlashAttention-2 DiffLlama) |
| **[Seed-VC v1 Speech](https://github.com/Plachtaa/seed-vc)** | 22.05 kHz | Rapid previews & fast dialogue drafts (18 steps) | **Up to 13.5× Real-Time** |

> All checkpoints download automatically on first use from public Hugging Face repositories — **zero extra pip dependencies** or manual model downloads required.

## Features

- **Studio Dark UI, 1080p Responsive Layout & One-Click Auto Pipeline:** Guided step-by-step workflow (`Load Files → Voice Swap → Match Acoustics → Export`), rich hover tooltips, live timecodes, zoomable/pannable waveforms, A/B comparison, draggable splitters with scrollable panels (`minHint <= 680 px` for 1080p/HiDPI), on-demand **Automation & Workflow Preferences** (`Auto Options...`), and **One-Click Auto Swap, Match Acoustics & Export**.
- **5 Curated Quality & Speed Presets:**
  - *Recommended: Seed-VC v1 Singing (44.1 kHz F0)* — Default for balanced quality, singing/expressive pitch accuracy, and fast GPU throughput (35 steps + auto pitch match).
  - *Pro Singing / Loud Music (YingMusic-SVC 44.1 kHz)* — Flow-GRPO singing VC + automatic BS-RoFormer lead-vocal isolation.
  - *Clean Dialogue Speech (Seed-VC v2.0 22 kHz)* — Ultra-clean spoken dialogue with optional AR style conversion.
  - *Unified Speech & Singing (Vevo2 FM 24 kHz)* — Amphion Vevo2 Flow-Matching + automatic RMVPE pitch range alignment.
  - *Fast Draft Preview (Seed-VC v1 22 kHz)* — 18-step quick drafts.
- **BS-RoFormer 3-Stem Studio Vocal Separation (`4.4× Real-Time` on RTX 4090) & Demucs Fallback:**
  - Separates 44.1 kHz stereo audio into **`vocals` (lead)**, **`backing_vocal` (harmonies)**, and **`instrumental`** with near-lossless residual reconstruction (`6.1e-5` max error).
  - **Optional Pre-VC Lead-Vocal Isolation (`Isolate Lead Vocals Before VC`)**: Strips music and backing harmonies *before* voice conversion so accompaniment never bleeds into the converted voice — and automatically caches the background stem (`backing_vocal + instrumental`) for **zero-cost reuse** during Final Export!
  - Selectable between **BS-RoFormer 3-Stem (Recommended)** and **Demucs (`htdemucs`)** in Step 3.
- **CUDA 13.2 + TensorRT 10 + Native CUDA Graphs:** Batched CFG, native `torch.cuda.CUDAGraph` step replay across Seed-VC v1, Seed-VC v2.0, and YingMusic-SVC, fused `F.rms_norm`, FlashAttention-2 SDPA across all transformer backbones (including Vevo2 DiffLlama and BS-RoFormer), BF16/TF32, and permanent `checkpoints/tensorrt_engines/` BigVGAN 22k/44k TensorRT 10 cache with zero-copy GPU IOBinding.
- **Automatic VRAM Lifecycle:** Switching VC engines automatically unloads previous engine weights so VRAM never accumulates across experiments.
- **Effortless Step 2 Room Acoustics & Adaptive Tracking (`RT60(t)` + `DRR(t)`):**
  - Automatically matches room acoustics right after Step 1 finishes (toggleable in `Auto Options...`), presenting a plain-English acoustic summary (*Dry / Close Studio*, *Normal Room*, *Live Room*, *Large Hall*), a single **Acoustics Mode** selector (*Auto Track Speaker Movement*, *Single Static Room*, *Outdoor / Dry*, *Manual*), a live **Reverb Strength** master slider (`0%–150%`), and automatic PySceneDetect camera-cut splitting — with expert RT60/Room/Scene controls cleanly tucked into *Manual & Advanced*.
  - Powered by vectorized GPU/CPU Löllmann MLE RT60 (`>100×` faster than legacy CPU `BlindRT60`) + pause-invariant 40 ms offset-drop DRR tracking, calibrated [Speech2RIR](https://github.com/anton-jeran/Speech2RIR), live amber `RT60(t)` waveform curve & hover readout, and seamless 400 ms equal-power overlap-add reverb morphing. Reuses pre-separated BS-RoFormer lead vocals when available.
- **[PySceneDetect](https://github.com/Breakthrough/PySceneDetect):** Automatic scene cut detection for per-scene room acoustic matching.
- **[ClearVoice](https://github.com/modelscope/ClearerVoice-Studio) (~8.5× Faster):** In-memory GPU `MossFormer2_SE_48K` speech enhancement for auto-cleaning noisy reference voices and reducing heavy source reverberation.
- **[pyannote.audio 3.1](https://huggingface.co/pyannote/speaker-diarization-3.1):** Automatic speaker diarization (reads `HF_TOKEN` from `.env` or UI; includes `torchaudio >= 2.9` compatibility shim).
- **Broadcast Mastering & Lossless Video Muxing:** Multi-core Pedalboard EQ/Compressor/RIR rendering, `-1 dBFS` true-peak limiting, and 256k AAC FFmpeg muxing without re-encoding video.

## Requirements

- **Python 3.12**
- **CUDA 13.2** (NVIDIA GPU recommended; CPU fallback supported)
- **FFmpeg** installed and available on `PATH`

## Installation

### Option A: Using `uv` (Recommended)

```bash
git clone https://github.com/Glat0s/VideoVoiceSwap.git
cd VideoVoiceSwap
uv sync --extra dev
```

Run the app:

```bash
uv run videovoiceswap
# or: uv run python main_app.py
```

### Option B: Using `pip` / Conda

```bash
conda create -n VideoVoiceSwap python=3.12 -y
conda activate VideoVoiceSwap
pip install -r requirements-cu132.txt
pip install -e .
python main_app.py
```

> **Note on CUDA Drivers:** `requirements-cu132.txt` and `pyproject.toml` target PyTorch `cu132` wheels. If your NVIDIA driver is older than CUDA 13.2 requires, switch the index URL to `https://download.pytorch.org/whl/cu128` or `cpu`.

### Hugging Face Token (Optional — for Speaker Diarization & Faster Downloads)

Copy `.env.example` to `.env` and set `HF_TOKEN=...` (required for gated [pyannote/speaker-diarization-3.1](https://hf.co/pyannote/speaker-diarization-3.1) / [pyannote/segmentation-3.0](https://hf.co/pyannote/segmentation-3.0), and recommended for higher Hugging Face Hub download speeds):

![hf-accept](assets/hf-accept.png)

## Architecture

```text
src/videovoiceswap/
├── config.py        # App paths, model configs, .env loading, temp session lifecycle
├── domain/          # Pure dataclasses (VCEngine, SeparatorEngine, QualityPreset, markers, .vvs.json state)
├── audio/           # FFmpeg/soundfile I/O, crossfade stitching, Pedalboard DSP, waveform bins
├── models/          # Thread-safe ModelManager, Seed-VC v1/v2, YingMusic-SVC, Vevo2 FM, BS-RoFormer/Demucs, Speech2RIR, RT60, ClearVoice
├── pipelines/       # Cancellable, Qt-free multi-engine voice swap, auto-RIR, preview, and export pipelines
└── ui/              # Thin PySide6 views, QPixmap-cached WaveformWidget, AudioPlayerController
modules/             # Vendored inference-only backbones (seed-vc v1/v2, astral_quantization, yingmusic, vevo2, bs_roformer, bigvgan, rmvpe)
```

## Development & Testing

```bash
# Install pre-commit hooks
uv run pre-commit install

# Lint & format check
uv run ruff check src tests
uv run ruff format --check src tests

# Type check
uv run mypy src/videovoiceswap

# Run unit & headless UI tests
uv run pytest -m "not gpu and not slow"
```
