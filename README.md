# VideoVoiceSwap Studio

![videovoiceswap](assets/videovoiceswap.png)

Replace spoken voices and singing vocals in any video using just a short reference voice clip — while preserving the original background music, room acoustics, stereo ambience, and original video quality without re-encoding.

## How It Works

1. **Load Video & Reference Voice:** Pick a source video and a short sample (5–30 s) of the target voice. Choose a preset or let the default **Seed-VC v1 Singing (44.1 kHz)** handle speech and expressive vocals out of the box.
2. **Swap Voice (Step 1):** Convert the whole video, drag-select specific sections, or automatically isolate a single speaker with speaker diarization. Background music and harmonies can be separated before conversion so accompaniment never bleeds into the new voice.
3. **Match Room Acoustics & Export (Steps 2–3):** Automatically analyzes the original video's room reverberation, brightness, stereo width, and speaker movement, blends the converted voice back with the original background music/ambience, and exports an MP4 with lossless video pass-through.

> Prefer zero tweaking? Click **One-Click Auto Export** after loading your files to run the entire pipeline automatically.

## Voice & Singing Conversion Engines

Choose the best zero-shot model for your video from the **Quality Preset** menu or **Step 1 → VC Tuning**:

| Engine | Sample Rate | Best For | RTX 4090 Speed (4 s clip) |
| :--- | :---: | :--- | :---: |
| **[Seed-VC v1 F0](https://github.com/Plachtaa/seed-vc)** *(Default)* | 44.1 kHz | All-round speech, expressive dialogue, and singing with automatic pitch matching | ~7.5× Real-Time |
| **[YingMusic-SVC](https://github.com/GiantAILab/YingMusic-SVC)** | 44.1 kHz | Dedicated singing and loud music tracks (auto-isolates lead vocals first) | ~8.5× Real-Time |
| **[Seed-VC v2.0](https://github.com/Plachtaa/seed-vc)** | 22.05 kHz | Clean spoken dialogue with optional accent & speaking-style transfer | ~10.5× Real-Time |
| **[Vevo2 FM](https://github.com/open-mmlab/Amphion)** | 24.0 kHz | Unified speech & singing conversion with natural prosody | ~3.5× Real-Time |
| **[Seed-VC v1 Speech](https://github.com/Plachtaa/seed-vc)** | 22.05 kHz | Natural classic spoken dialogue (no F0 pitch warping) & fast draft previews | Up to 13.5× Real-Time |

All model weights download automatically from Hugging Face on first use.

## Key Features

- **Clean Music & Harmony Preservation:** Uses **BS-RoFormer 3-stem separation** (with Demucs as an alternative) to split lead vocals, backing harmonies, and instrumental music cleanly — keeping original music and ambience intact in the final mix.
- **Automatic Room Acoustics & Movement Tracking:**
  - Measures time-varying reverberation (`RT60`), room brightness/warmth across low/mid/high frequency bands, speaker distance (`DRR`), and stereo ambience directly from the source video.
  - Detects when a speaker moves closer/farther or when a scene changes (via **PySceneDetect**), smoothly crossfading room acoustics without abrupt cuts.
  - Renders true **stereo decorrelated room reverb** and speaker L/R balance while compensating for any ambience already present in the converted voice so results never sound overly echoey.
- **Singing-Safe Echo Cleanup & Denoising:** Automatically reduces heavy source reverberation before voice conversion using **WPE linear-prediction dereverberation** for singing/expressive modes (preserving harmonics and vibrato without neural artifacts) and **ClearVoice SE** for noisy spoken dialogue.
- **Synced Video Preview & Marker Playback:** Collapsible/pop-out video player stays locked to the waveforms and A/B audio controls across all 3 steps (plus in-app playback of the exported MP4). Double-clicking any marker or detected speaker plays strictly that clip in sync with the video.
- **Multi-Speaker Diarization:** Optional **pyannote.audio** integration with BS-RoFormer vocal pre-cleaning, speaker-count bounds, ResNet34-LM cluster consolidation, speaker clip auditioning, and multi-speaker merging.
- **Fast GPU Acceleration:** Uses CUDA 13.2, high-precision FP16/TF32, CUDA Graphs, FlashAttention SDPA, FP32 BigVGAN vocoders (avoiding FP16 quantization distortion), and persistent TensorRT 10 caching (`checkpoints/tensorrt_engines/`) for rapid conversions, with automatic VRAM cleanup when switching engines.
- **Broadcast-Ready Export:** Per-segment EQ/compression/reverb tuning, `-1 dBFS` true-peak master limiting, and 256 kbps AAC audio muxed cleanly into the original video stream via FFmpeg.

## Requirements

- **OS:** Windows 10/11 (x64), Linux (x64/ARM64), or macOS Apple Silicon (M1–M4)
- **GPU:** NVIDIA GPU with CUDA 13.2 recommended (CUDA 12.8, Apple Silicon MPS, and CPU fallback also supported)
- **Manual install only:** Python 3.12 and FFmpeg on `PATH` *(not needed for the Portable Installers — everything is bundled automatically)*

## Installation

### Portable One-Click Install (Recommended — Windows, Linux & macOS)

No manual Python, Git, or FFmpeg setup required. Everything installs self-contained inside a single folder and automatically checks for updates on launch:

| Platform | Download | How to Run |
| :--- | :--- | :--- |
| **Windows (x64)** | [**Start_Portable.bat**](https://github.com/Glat0s/VideoVoiceSwap/releases/latest/download/Start_Portable.bat) | Place in an empty folder and double-click `Start_Portable.bat` |
| **Linux (x64 / ARM64)** | [**start_portable_linux.sh**](https://github.com/Glat0s/VideoVoiceSwap/releases/latest/download/start_portable_linux.sh) | Place in an empty folder, then run `chmod +x start_portable_linux.sh && ./start_portable_linux.sh` |
| **macOS (Apple Silicon)** | [**start_portable_mac.sh**](https://github.com/Glat0s/VideoVoiceSwap/releases/latest/download/start_portable_mac.sh) | Place in an empty folder, then run `chmod +x start_portable_mac.sh && ./start_portable_mac.sh` |

> **GPU Mode Selection (Windows & Linux Portable):** The portable installer automatically detects NVIDIA GPUs (`GPU_MODE=cu132`) or falls back to `cpu`, and saves your choice in `portable.cfg`. If your NVIDIA driver is older than CUDA 13.2, set `GPU_MODE=cu128` in `portable.cfg` (or launch with `Start_Portable.bat cu128`).

### Manual Install with `uv`

```bash
git clone https://github.com/Glat0s/VideoVoiceSwap.git
cd VideoVoiceSwap
uv sync --extra dev
uv run videovoiceswap
```

Or use the included launchers (`Start.bat`, `./start_linux.sh`, or `./start_mac.sh`) from the cloned repository folder.

### Manual Install with `pip` / Conda

```bash
conda create -n VideoVoiceSwap python=3.12 -y
conda activate VideoVoiceSwap
pip install -r requirements-cu132.txt   # or requirements-cu128.txt / requirements-cpu.txt / requirements-mac.txt
pip install --no-deps -e .
python main_app.py
```

### Optional: Hugging Face Token (Speaker Diarization)

Paste your token directly inside **Step 1 → Auto Speakers** (it is saved automatically across restarts and immediately cleared from the input box so it stays hidden on screen) — or copy `.env.example` to `.env` and set `HF_TOKEN=...`. For `pyannote/speaker-diarization-3.1`, accept the terms on **all three** gated Hugging Face repositories first:

1. [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)
2. [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0)
3. [pyannote/wespeaker-voxceleb-resnet34-LM](https://huggingface.co/pyannote/wespeaker-voxceleb-resnet34-LM)

*(If using `pyannote.audio 4.x` with `community-1`, accept [pyannote/speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1).)* Setting a free Read token from [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) also enables faster model downloads.

![hf-accept](assets/hf-accept.png)

## Scientific References

VideoVoiceSwap builds on signal processing algorithms and open research models from the following publications:

### Room Acoustics, Blind RT60/DRR & Dereverberation
- **Closed-Form Subband Blind RT60 Estimation:** H. W. Löllmann, A. Brendel, and W. Kellermann, *"Efficient ML-Estimator for Blind Reverberation Time Estimation,"* Proc. 26th European Signal Processing Conference (**EUSIPCO 2018**), Rome, Italy, pp. 2195–2199. `DOI: 10.23919/EUSIPCO.2018.8553001`
- **Subband Speech-Decay DRR Estimation:** T. de M. Prego, A. A. de Lima, R. Zambrano-López, and S. L. Netto, *"Blind Estimators for Reverberation Time and Direct-to-Reverberant Energy Ratio Using Subband Speech Decomposition,"* IEEE WASPAA, 2015.
- **Stereo Coherent-to-Diffuse Power Ratio (CDR):** A. Schwarz and W. Kellermann, *"Coherent-to-Diffuse Power Ratio Estimation for Dereverberation,"* IEEE/ACM Trans. Audio, Speech, and Language Processing, vol. 23, no. 6, pp. 1006–1018, 2015; C. Zheng, A. Schwarz, W. Kellermann, and X. Li, *"Binaural Coherent-to-Diffuse-Ratio Estimation for Dereverberation Using an ITD Model,"* Proc. **EUSIPCO**.
- **WPE Linear-Prediction Dereverberation:** T. Nakatani, T. Yoshioka, K. Kinoshita, M. Miyoshi, and B.-H. Juang, *"Speech Dereverberation Based on Variance-Normalized Delayed Linear Prediction,"* IEEE Trans. Audio, Speech, and Language Processing, vol. 18, no. 7, pp. 1717–1731, 2010; L. Drude et al., *"NARA-WPE: A Python Package for Weighted Prediction Error Dereverberation,"* ITG Speech Communication, 2018.
- **Hallucination-Aware Enhancement Gating:** G. Close, T. Hain, and S. Goetze, *"Hallucination in Perceptual Metric-Driven Speech Enhancement Networks,"* Proc. 32nd European Signal Processing Conference (**EUSIPCO 2024**), Lyon, France.
- **Neural Room Impulse Response Estimation:** A. Ratnarajah, I. An, Z. Tang, and D. Manocha, *"Speech2RIR: Estimating Room Impulse Responses from Reverberant Speech,"* ([anton-jeran/Speech2RIR](https://github.com/anton-jeran/Speech2RIR)).
- **Energy Decay Integration:** M. R. Schroeder, *"New Method of Measuring Reverberation Time,"* Journal of the Acoustical Society of America, vol. 37, pp. 409–412, 1965.

### Voice Conversion, Vocal Separation & Speech Processing
- **Seed-VC (v1 & v2.0):** S. Liu, *"Zero-Shot Voice Conversion with Diffusion Transformers,"* ([Plachtaa/seed-vc](https://github.com/Plachtaa/seed-vc)).
- **YingMusic-SVC:** GiantAILab, *"YingMusic-SVC: Zero-Shot Singing Voice Conversion,"* ([GiantAILab/YingMusic-SVC](https://github.com/GiantAILab/YingMusic-SVC)).
- **Vevo2:** X. Zhang et al. (Amphion / OpenMMLab), *"Vevo2: Unified Zero-Shot Speech and Singing Voice Conversion,"* ([open-mmlab/Amphion](https://github.com/open-mmlab/Amphion)).
- **BS-RoFormer:** W.-T. Lu, J.-C. Wang, Q. Kong, and Y.-N. Hung, *"Music Source Separation with Band-Split RoPE Transformer,"* IEEE ICASSP, 2024.
- **ClearVoice SE (MossFormer2):** S. Zhao et al., *"MossFormer2: Combining Transformer and RNN-Free Recurrent Network for Enhanced Time-Domain Monaural Speech Separation,"* IEEE ICASSP, 2024 ([ClearerVoice-Studio](https://github.com/modelscope/ClearerVoice-Studio)).
- **Speaker Diarization:** H. Bredin, *"pyannote.audio 2.1 Speaker Diarization Pipeline: Principle, Benchmark, and Recipe,"* INTERSPEECH, 2023.

## Development & Testing

```bash
uv run pre-commit install
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy src/videovoiceswap
uv run pytest -m "not gpu and not slow"
```
