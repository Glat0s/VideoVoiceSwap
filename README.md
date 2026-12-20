# VideoVoiceSwap Studio

![videovoiceswap](assets/videovoiceswap.png)

Zero-shot video voice & singing voice conversion studio with **5 selectable SOTA conversion engines**, **BS-RoFormer 3-stem vocal separation**, room acoustics (RIR) matching, speaker diarization, scene cut detection, and broadcast-grade background preservation.

## Multi-Engine Voice & Singing Conversion (v0.4)

Choose the best zero-shot engine for each video directly from the **Quality Preset** bar or **Step 1 → VC Tuning → VC Engine**:

| Engine | Sample Rate | Best For | Verified RTX 4090 Speed (4s clip) |
| :--- | :---: | :--- | :---: |
| **[Seed-VC v2.0](https://github.com/Plachtaa/seed-vc)** *(Default)* | 22.05 kHz | Ultra-clean spoken dialogue, low accent bleed, optional **AR Accent & Style transfer** + **Intelligibility CFG** | **10.5× Real-Time** (`0.38s` warm, 35 steps, CUDA Graph + BigVGAN TRT) |
| **[YingMusic-SVC](https://github.com/GiantAILab/YingMusic-SVC)** | 44.1 kHz | **Pro singing & expressive vocals** (Flow-GRPO RL + F0-aware Dynamic Style Residual Adaptor) | **8.5× Real-Time** (`0.47s` warm, 35 steps, CUDA Graph + BigVGAN 44k TRT) |
| **[Seed-VC v1 F0 (v2 EMA)](https://github.com/Plachtaa/seed-vc)** | 44.1 kHz | Classic 44.1 kHz RMVPE pitch-conditioned singing & cross-gender conversion (upgraded `ft_ema_v2` weights) | **6.0× Real-Time** (`0.67s`, 45 steps, CUDA Graph + BigVGAN 44k TRT) |
| **[Vevo2 FM](https://github.com/open-mmlab/Amphion)** | 24.0 kHz | Independent Amphion **Unified Speech & Singing** Flow-Matching Transformer + CoCo Content-Style + Vocos | **3.5× Real-Time** (`1.13s` warm, 32 steps, FlashAttention-2 DiffLlama) |
| **[Seed-VC v1 Speech](https://github.com/Plachtaa/seed-vc)** | 22.05 kHz | Rapid previews & fast dialogue drafts (18 steps) | **Up to 13.5× Real-Time** |

> All checkpoints download automatically on first use from public Hugging Face repositories — **zero extra pip dependencies** or manual model downloads required.

## Features

- **Studio Dark UI, 1080p Responsive Layout & One-Click Auto Pipeline:** Guided step-by-step workflow (`Load Files → Voice Swap → Match Acoustics → Export`), rich hover tooltips, live timecodes, zoomable/pannable waveforms, A/B comparison, draggable splitters with scrollable panels (`minHint <= 680 px` for 1080p/HiDPI), on-demand **Automation & Workflow Preferences** (`Auto Options...`), and **One-Click Auto Swap, Match Acoustics & Export**.
- **5 Curated Quality Presets:**
  - *High Quality Speech (Seed-VC v2.0)* — Default for ultra-clean spoken dialogue.
  - *Pro Singing / Vocals (YingMusic-SVC 44.1 kHz)* — Flow-GRPO singing VC + automatic BS-RoFormer lead-vocal isolation.
  - *Studio / Singing (Seed-VC v1 44.1 kHz F0)* — 45-step v2 EMA pitch-conditioned singing + automatic BS-RoFormer isolation.
  - *Unified Speech & Singing (Vevo2 24 kHz)* — Amphion Vevo2 Flow-Matching + automatic RMVPE pitch range alignment.
  - *Fast Preview (Seed-VC v1 22 kHz)* — 18-step quick drafts.
- **BS-RoFormer 3-Stem Studio Vocal Separation (`4.4× Real-Time` on RTX 4090) & Demucs Fallback:**
  - Separates 44.1 kHz stereo audio into **`vocals` (lead)**, **`backing_vocal` (harmonies)**, and **`instrumental`** with near-lossless residual reconstruction (`6.1e-5` max error).
  - **Optional Pre-VC Lead-Vocal Isolation (`Isolate Lead Vocals Before VC`)**: Strips music and backing harmonies *before* voice conversion so accompaniment never bleeds into the converted voice — and automatically caches the background stem (`backing_vocal + instrumental`) for **zero-cost reuse** during Final Export!
  - Selectable between **BS-RoFormer 3-Stem (Recommended)** and **Demucs (`htdemucs`)** in Step 3.
- **CUDA 13.2 + TensorRT 10 + Native CUDA Graphs:** Batched CFG, native `torch.cuda.CUDAGraph` step replay across Seed-VC v1, Seed-VC v2.0, and YingMusic-SVC, fused `F.rms_norm`, FlashAttention-2 SDPA across all transformer backbones (including Vevo2 DiffLlama and BS-RoFormer), BF16/TF32, and permanent `checkpoints/tensorrt_engines/` BigVGAN 22k/44k TensorRT 10 cache with zero-copy GPU IOBinding.
- **Automatic VRAM Lifecycle:** Switching VC engines automatically unloads previous engine weights so VRAM never accumulates across experiments.
- **Adaptive Room Acoustics Tracking (`RT60(t)` + `DRR(t)`) & Smooth Reverb Morphing ([Speech2RIR](https://github.com/anton-jeran/Speech2RIR) & [BlindRT60](https://github.com/nuniz/blind_rt60)):** Fast RMS-VAD-gated batched GPU Speech2RIR scanning detects both room changes and in-room speaker distance shifts (Direct-to-Reverberant Ratio), automatically adapts per-segment wet/dry reverb blend, plots a live interactive `RT60(t)` curve & hover readout on the Step 2 waveform, and transitions across segments via warm-up context + equal-power 400 ms overlap-add reverb morphing (zero abrupt tail cuts). Reuses pre-separated BS-RoFormer lead vocals when available.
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
