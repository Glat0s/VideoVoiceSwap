# VideoVoiceSwap

![videovoiceswap](assets/videovoiceswap.png)

Zero-shot video voice conversion with room acoustics (RIR) matching, speaker diarization, scene cut detection, and original background preservation.

## Features

- **Studio Dark UI, 1080p Responsive Layout & One-Click Auto Pipeline:** Guided step-by-step workflow (`Load Files → Voice Swap → Match Acoustics → Export`), rich hover tooltips, live timecodes, zoomable/pannable waveforms, A/B comparison, draggable splitters with scrollable panels (`minHint 559 px` for 1080p/HiDPI), on-demand **Automation & Workflow Preferences** (`Auto Options...`), and **One-Click Auto Swap, Match Acoustics & Export**.
- **[Seed-VC](https://github.com/Plachtaa/seed-vc) (CUDA 13.2 + TensorRT 10 + CUDA Graphs — up to 13.5× Real-Time on RTX 4090):** Zero-shot speech & singing voice conversion with **Batched CFG**, **native `torch.cuda.CUDAGraph` DiT step replay**, **fused `F.rms_norm`**, **FlashAttention-2 SDPA**, **BF16/TF32**, **zero-copy TensorRT / ONNX GPU IOBinding** with permanent `checkpoints/tensorrt_engines/` caching, **smart 12s active-speech prompt selection + 25s CAMPPlus embedding**, **batched Whisper**, **vectorized 60s-chunked RMVPE**, **370 ms Hann crossfade**, and **automatic RMS loudness matching**.
- **[Speech2RIR](https://github.com/anton-jeran/Speech2RIR) (Optimized):** Stripped inference-only architecture, 2-second active-speech windowing, GPU-batched BF16/FP16 inference, optional ONNX Runtime / TensorRT EP acceleration, and instant `<1 ms` Schroeder RT60 computation.
- **[BlindRT60](https://github.com/nuniz/blind_rt60) (Optimized):** 16 kHz downsampling + active-speech windowing (auto-computed on video load).
- **[PySceneDetect](https://github.com/Breakthrough/PySceneDetect):** Automatic scene cut detection for per-scene room acoustic matching.
- **[ClearVoice](https://github.com/modelscope/ClearerVoice-Studio) (~8.5× Faster):** In-memory GPU `MossFormer2_SE_48K` speech enhancement (`@torch.inference_mode()` + BF16 autocast + smooth window crossfading) for auto-cleaning target voices and reducing heavy source echo.
- **[pyannote.audio 3.1](https://huggingface.co/pyannote/speaker-diarization-3.1):** Automatic speaker diarization (reads `HF_TOKEN` from `.env` or UI; includes `torchaudio >= 2.9` compatibility shim).
- **[Demucs](https://github.com/facebookresearch/demucs) + Broadcast Mastering:** Preserves original video music & ambience by default (`45%` balanced mix), paired with multi-core Pedalboard EQ/Compressor/RIR rendering, `-1 dBFS` true-peak limiting, and 256k AAC FFmpeg muxing.
- **Studio Settings (`GPU / Engine...` & `Auto Options...`):** Live GPU/VRAM/TensorRT monitor, permanent **TRT Engine Cache** (`checkpoints/tensorrt_engines/`) with Open/Clear controls, selectable PyTorch Fast, `torch.compile`, ONNX Runtime (CUDA / TensorRT 10 EP), BigVGAN fused CUDA kernel, and individual toggles for every automatic feature (including disabling Auto RT60 on video load).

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

### Hugging Face Token (Optional — for Speaker Diarization)

Copy `.env.example` to `.env` and set `HF_TOKEN=...` (after accepting terms on [pyannote/speaker-diarization-3.1](https://hf.co/pyannote/speaker-diarization-3.1) and [pyannote/segmentation-3.0](https://hf.co/pyannote/segmentation-3.0)):

![hf-accept](assets/hf-accept.png)

## Architecture

```text
src/videovoiceswap/
├── config.py        # App paths, .env loading, temp session lifecycle
├── domain/          # Pure dataclasses (markers, params, .vvs.json project state)
├── audio/           # FFmpeg/soundfile I/O, crossfade stitching, Pedalboard DSP, waveform bins
├── models/          # Thread-safe ModelManager, Seed-VC, optimized Speech2RIR & RT60, ClearVoice, Demucs
├── pipelines/       # Cancellable, Qt-free voice swap, auto-RIR, preview, and export pipelines
└── ui/              # Thin PySide6 views, QPixmap-cached WaveformWidget, AudioPlayerController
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
