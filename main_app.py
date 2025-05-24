import sys
import os
from pathlib import Path
import shutil
import time
import numpy as np
import librosa
from pydub import AudioSegment, silence # Keep for merging/exporting, not for VC pre-chunking
from moviepy.editor import VideoFileClip # AudioFileClip, CompositeAudioClip, concatenate_audioclips # Not used directly for now
import soundfile as sf
import yaml
import torch
import torchaudio
from tqdm import tqdm # For console progress during dev, GUI will use progress bar
import ffmpeg 
from huggingface_hub import hf_hub_download
import gc #For garbage collection

# --- Gdown Import for Google Drive downloads ---
try:
    import gdown
    GDOWN_AVAILABLE = True
except ImportError:
    GDOWN_AVAILABLE = False
    print("Warning: gdown library not found. Automatic download of Speech2RIR model will be disabled.")
    print("Install with: pip install gdown")

try:
    from scenedetect import open_video, SceneManager
    # Import the detectors
    from scenedetect.detectors import ContentDetector, HashDetector, AdaptiveDetector, ThresholdDetector, HistogramDetector 
    SCENEDETECT_AVAILABLE = True
except ImportError:
    SCENEDETECT_AVAILABLE = False
    print("Warning: PySceneDetect not found. Scene cut detection will be disabled.")
    print("Install with: pip install scenedetect[opencv]")

try:
    from modules.commons import build_model, load_checkpoint, recursive_munch
    from modules.campplus.DTDNN import CAMPPlus
    from modules.bigvgan import bigvgan
    from modules.rmvpe import RMVPE
    from modules.audio import mel_spectrogram
except ImportError as e:
    print(f"Error importing from 'modules': {e}. Ensure 'modules' directory is accessible.")
    raise

from transformers import AutoFeatureExtractor, WhisperModel

# --- HF_HOME Setup ---
APP_ROOT = Path(__file__).resolve().parent
HF_MODELS_DIR = APP_ROOT / "checkpoints"
HF_MODELS_DIR.mkdir(parents=True, exist_ok=True)
os.environ['HF_HOME'] = str(HF_MODELS_DIR)
print(f"Hugging Face home directory set to: {os.environ['HF_HOME']}")

# --- Speech2RIR Setup ---
S2R_PROJECT_ROOT = HF_MODELS_DIR / "speech2rir"
# Ensure the Speech2RIR project directory exists
S2R_PROJECT_ROOT.mkdir(parents=True, exist_ok=True)
S2R_MODEL_CACHE = None 
if S2R_PROJECT_ROOT.is_dir():
    sys.path.insert(0, str(S2R_PROJECT_ROOT))
    print(f"Added Speech2RIR project root to sys.path: {S2R_PROJECT_ROOT}")
    try:
        from models.autoencoder.AudioDec import Generator as S2R_Generator
        print("Successfully imported Speech2RIR_Generator.")
    except ImportError as e:
        S2R_Generator = None
        print(f"Failed to import s2r_Generator from speech2rir: {e}. Speech2RIR features will be unavailable.")
else:
    S2R_Generator = None
    print(f"Warning: Speech2RIR project directory not found at {S2R_PROJECT_ROOT}. Speech2RIR features will be unavailable.")

# --- Imports for align-voice-rt60.py ---
try:
    from blind_rt60 import BlindRT60
except ImportError:
    print("Warning: 'blind_rt60' not found. Please install it (`pip install blind-rt60`) or place 'blind_rt60.py' in the path.")
    class BlindRT60: 
        def __init__(self, *args, **kwargs): pass
        def estimate(self, *args, **kwargs): return 0.5

import pyroomacoustics as pra
from pedalboard import Convolution, Pedalboard

# --- PySide6 Imports ---
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QLineEdit, QFileDialog, QSlider, QCheckBox,
    QProgressBar, QTextEdit, QGroupBox, QScrollArea, QComboBox, QListWidget, 
    QListWidgetItem, QMessageBox, QSplitter
)
from PySide6.QtCore import Qt, QThread, Signal, Slot, QUrl, QTimer, QRectF, QPointF
from PySide6.QtGui import QIcon, QPainter, QPen, QColor, QBrush, QPolygonF
from PySide6.QtMultimedia import QMediaPlayer, QAudioOutput
from PySide6.QtWidgets import QWidget

try:
    from pyannote.audio import Pipeline as PyannotePipeline
    PYANNOTE_AVAILABLE = True
except ImportError:
    PYANNOTE_AVAILABLE = False
    print("Warning: pyannote.audio not found. Speaker diarization will be disabled.")
    print("Install with: pip install pyannote.audio")

# --- ClearVoice Imports ---
import modules.clearvoice.networks
try:
    from modules.clearvoice.clearvoice import ClearVoice
    CLEARVOICE_AVAILABLE = True
except ImportError as e:
    CLEARVOICE_AVAILABLE = False
    print(f"Warning: ClearVoice library not found or import error: {e}. Target voice cleaning will be disabled.")

# --- Global Variables & Configuration ---
TMP_DIR = Path("./tmp_processing")
VOICE_MODELS_CACHE = None
CLEARVOICE_MODEL_CACHE = None
HUGGING_FACE_TOKEN_PLACEHOLDER = "YOUR_HUGGING_FACE_ACCESS_TOKEN_HERE"

def load_custom_model_from_hf(repo_id, model_filename="pytorch_model.bin", config_filename="config.yml"):

    os.makedirs("./checkpoints", exist_ok=True)
    model_path = hf_hub_download(repo_id=repo_id, filename=model_filename, cache_dir="./checkpoints")
    if config_filename is None:
        return model_path
    config_path = hf_hub_download(repo_id=repo_id, filename=config_filename, cache_dir="./checkpoints")
    return model_path, config_path

# --- Robust Whisper Feature Extractor (Standalone Function) ---
def _process_whisper_features_robust(audio_16k_tensor, whisper_model, whisper_feature_extractor, device):
    """
    Process audio through Whisper model to extract features, handling long audio.
    audio_16k_tensor: [1, num_samples] tensor on the correct device.
    """
    d_model = whisper_model.config.d_model if hasattr(whisper_model, 'config') else whisper_model.encoder.conv1.out_channels # Use out_channels for conv1
    audio_16k_tensor = audio_16k_tensor.to(device) # Ensure input tensor is on the correct device

    if audio_16k_tensor.size(-1) <= 16000 * 30:  # Max 30s for single pass
        audio_list_for_extractor = [audio_16k_tensor.squeeze(0).cpu().numpy()]
        inputs = whisper_feature_extractor(
            audio_list_for_extractor,
            return_tensors="pt", return_attention_mask=True, sampling_rate=16000
        )
        input_features_masked = whisper_model._mask_input_features(
            inputs.input_features, attention_mask=inputs.attention_mask
        ).to(device)
        
        with torch.no_grad(): # Ensure no_grad for inference parts
            outputs = whisper_model.encoder(
                input_features_masked.to(whisper_model.encoder.dtype),
                head_mask=None, output_attentions=False, output_hidden_states=False, return_dict=True,
            )
        features = outputs.last_hidden_state.to(torch.float32)
        features = features[:, :audio_16k_tensor.size(-1) // 320 + 1]
    else:
        overlapping_time_sec = 5
        chunk_duration_sec = 30
        features_list = []
        
        chunk_duration_samples = 16000 * chunk_duration_sec
        overlap_samples = 16000 * overlapping_time_sec

        current_original_start_sample = 0
        idx = 0
        while current_original_start_sample < audio_16k_tensor.size(-1):
            idx += 1
            
            conceptual_chunk_start_original = current_original_start_sample
            conceptual_chunk_end_original = min(current_original_start_sample + chunk_duration_samples, audio_16k_tensor.size(-1))

            whisper_feed_start = max(0, conceptual_chunk_start_original - (overlap_samples if idx > 1 else 0))
            whisper_feed_end = conceptual_chunk_end_original
            
            current_whisper_input_chunk = audio_16k_tensor[:, whisper_feed_start:whisper_feed_end]

            if current_whisper_input_chunk.size(-1) < (16000 * 0.1): # Min 100ms
                if current_original_start_sample >= audio_16k_tensor.size(-1): break
                current_original_start_sample = conceptual_chunk_end_original
                continue

            current_whisper_input_list = [current_whisper_input_chunk.squeeze(0).cpu().numpy()]
            inputs = whisper_feature_extractor(
                current_whisper_input_list,
                return_tensors="pt", return_attention_mask=True, sampling_rate=16000
            )
            input_features_masked = whisper_model._mask_input_features(
                inputs.input_features, attention_mask=inputs.attention_mask
            ).to(device)
            with torch.no_grad(): # Ensure no_grad for inference parts
                outputs = whisper_model.encoder(
                    input_features_masked.to(whisper_model.encoder.dtype),
                    head_mask=None, output_attentions=False, output_hidden_states=False, return_dict=True,
                )
            chunk_features_full = outputs.last_hidden_state.to(torch.float32)
            chunk_features_full = chunk_features_full[:, :current_whisper_input_chunk.size(-1) // 320 + 1]

            if idx == 1:
                features_to_append = chunk_features_full
            else:
                overlap_feature_frames_to_discard = overlap_samples // 320
                if chunk_features_full.size(1) > overlap_feature_frames_to_discard:
                    features_to_append = chunk_features_full[:, overlap_feature_frames_to_discard:, :]
                else:
                    features_to_append = torch.empty((1, 0, d_model), device=device, dtype=torch.float32)
            
            if features_to_append.size(1) > 0:
                features_list.append(features_to_append)
            
            current_original_start_sample = conceptual_chunk_end_original

        if not features_list:
            print("Warning: Whisper feature list is empty after chunking. Input audio might be too short or all chunks were skipped.")
            # If original audio was very short but still processed by the first 'if' block, this won't be hit.
            # This case is for when long audio processing yields no usable features.
            return torch.empty((1,0,d_model), device=device, dtype=torch.float32)

        features = torch.cat(features_list, dim=1)
    return features

# --- Voice Conversion (Adapted from main_app.py) ---
def adjust_f0_semitones_vp2(f0_sequence, n_semitones):

    factor = 2 ** (n_semitones / 12)
    return f0_sequence * factor

def crossfade_vp2(chunk1, chunk2, overlap):

    fade_out = np.cos(np.linspace(0, np.pi / 2, overlap)) ** 2
    fade_in = np.cos(np.linspace(np.pi / 2, 0, overlap)) ** 2
    if len(chunk2) < overlap: # Handle cases where chunk2 is shorter than overlap
        overlap_actual = len(chunk2)
        chunk2[:overlap_actual] = chunk2[:overlap_actual] * fade_in[:overlap_actual] + \
                                  chunk1[-overlap_actual:] * fade_out[:overlap_actual]
    else:
        chunk2[:overlap] = chunk2[:overlap] * fade_in + chunk1[-overlap:] * fade_out
    return chunk2


def setup_models_vp2(f0_condition, progress_callback):

    progress_callback(0, "Setting up models...")
    print("Setting up voice conversion models...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    progress_callback(10, "Loading main DiT model...")
    dit_checkpoint_path, dit_config_path = load_custom_model_from_hf(
        "Plachta/Seed-VC",
        "DiT_seed_v2_uvit_whisper_small_wavenet_bigvgan_pruned.pth",
        "config_dit_mel_seed_uvit_whisper_small_wavenet.yml"
    )
    config = yaml.safe_load(open(dit_config_path, 'r'))
    model_params = recursive_munch(config['model_params'])
    model = build_model(model_params, stage='DiT')
    hop_length = config['preprocess_params']['spect_params']['hop_length']
    sr = config['preprocess_params']['sr']

    model, _, _, _ = load_checkpoint(model, None, dit_checkpoint_path,
                                    load_only_params=True, ignore_modules=[], is_distributed=False)
    for key in model:
        model[key].eval()
        model[key].to(device)
    model.cfm.estimator.setup_caches(max_batch_size=1, max_seq_length=8192)

    progress_callback(30, "Loading CAMPPlus model...")
    campplus_ckpt_path = load_custom_model_from_hf("funasr/campplus", "campplus_cn_common.bin", config_filename=None)
    campplus_model = CAMPPlus(feat_dim=80, embedding_size=192)
    campplus_model.load_state_dict(torch.load(campplus_ckpt_path, map_location="cpu"))
    campplus_model.eval()
    campplus_model.to(device)

    progress_callback(50, "Loading BigVGAN model...")
    bigvgan_model_instance = bigvgan.BigVGAN.from_pretrained('nvidia/bigvgan_v2_22khz_80band_256x', use_cuda_kernel=False)
    bigvgan_model_instance.remove_weight_norm()
    bigvgan_model_instance = bigvgan_model_instance.eval().to(device)
    
    progress_callback(70, "Loading Whisper model...")
    whisper_name = model_params.speech_tokenizer.whisper_name if hasattr(model_params.speech_tokenizer,
                                                                        'whisper_name') else "openai/whisper-small"
    whisper_model_instance = WhisperModel.from_pretrained(whisper_name, torch_dtype=torch.float16 if device.type == 'cuda' else torch.float32)
    # Move to device *after* potential deletion of decoder
    if hasattr(whisper_model_instance, 'decoder'): del whisper_model_instance.decoder
    whisper_model_instance = whisper_model_instance.to(device) # Ensure it's on device

    whisper_feature_extractor_instance = AutoFeatureExtractor.from_pretrained(whisper_name)

    mel_fn_args = {
        "n_fft": config['preprocess_params']['spect_params']['n_fft'],
        "win_size": config['preprocess_params']['spect_params']['win_length'],
        "hop_size": config['preprocess_params']['spect_params']['hop_length'],
        "num_mels": config['preprocess_params']['spect_params']['n_mels'],
        "sampling_rate": sr, "fmin": 0, "fmax": None, "center": False
    }
    to_mel_instance = lambda x: mel_spectrogram(x, **mel_fn_args)
    
    model_f0_instance, rmvpe_instance, to_mel_f0_instance, bigvgan_44k_model_instance, sr_f0, hop_length_f0 = None, None, None, None, None, None
    if f0_condition:
        progress_callback(80, "Loading F0 models...")
        dit_f0_ckpt_path, dit_f0_config_path = load_custom_model_from_hf(
            "Plachta/Seed-VC",
            "DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema.pth",
            "config_dit_mel_seed_uvit_whisper_base_f0_44k.yml"
        )
        config_f0 = yaml.safe_load(open(dit_f0_config_path, 'r'))
        model_params_f0 = recursive_munch(config_f0['model_params'])
        model_f0_instance = build_model(model_params_f0, stage='DiT')
        hop_length_f0 = config_f0['preprocess_params']['spect_params']['hop_length']
        sr_f0 = config_f0['preprocess_params']['sr']

        model_f0_instance, _, _, _ = load_checkpoint(model_f0_instance, None, dit_f0_ckpt_path,
                                        load_only_params=True, ignore_modules=[], is_distributed=False)
        for key in model_f0_instance: model_f0_instance[key].eval(); model_f0_instance[key].to(device)
        model_f0_instance.cfm.estimator.setup_caches(max_batch_size=1, max_seq_length=8192)

        rmvpe_model_path = load_custom_model_from_hf("lj1995/VoiceConversionWebUI", "rmvpe.pt", config_filename=None)
        rmvpe_instance = RMVPE(rmvpe_model_path, is_half=False, device=device)

        mel_fn_args_f0 = {
            "n_fft": config_f0['preprocess_params']['spect_params']['n_fft'],
            "win_size": config_f0['preprocess_params']['spect_params']['win_length'],
            "hop_size": hop_length_f0, "num_mels": config_f0['preprocess_params']['spect_params']['n_mels'],
            "sampling_rate": sr_f0, "fmin": 0, "fmax": None, "center": False
        }
        to_mel_f0_instance = lambda x: mel_spectrogram(x, **mel_fn_args_f0)
        
        bigvgan_44k_model_instance = bigvgan.BigVGAN.from_pretrained('nvidia/bigvgan_v2_44khz_128band_512x', use_cuda_kernel=False)
        bigvgan_44k_model_instance.remove_weight_norm()
        bigvgan_44k_model_instance = bigvgan_44k_model_instance.eval().to(device)
    
    progress_callback(100, "Models ready.")
    models_pack = {
        'device': device, 'model': model, 'model_f0': model_f0_instance, 'campplus_model': campplus_model,
        'bigvgan_model': bigvgan_model_instance, 'bigvgan_44k_model': bigvgan_44k_model_instance,
        'whisper_model': whisper_model_instance, 'whisper_feature_extractor': whisper_feature_extractor_instance,
        'rmvpe': rmvpe_instance, 'to_mel': to_mel_instance, 'to_mel_f0': to_mel_f0_instance,
        'sr': sr if not f0_condition else sr_f0,
        'hop_length': hop_length if not f0_condition else hop_length_f0,
        'f0_condition_state': f0_condition 
    }
    print("Voice conversion models set up successfully.")
    return models_pack


@torch.no_grad()
@torch.inference_mode()
def voice_conversion_vp2(source_path, target_path, diffusion_steps, length_adjust, 
                         inference_cfg_rate, f0_condition, auto_f0_adjust, pitch_shift, models,
                         progress_callback=None): # Removed chunk_idx, total_chunks as they are now internal

    device = models['device']
    inference_module = models['model'] if not f0_condition else models['model_f0']
    mel_fn = models['to_mel'] if not f0_condition else models['to_mel_f0']
    bigvgan_fn = models['bigvgan_model'] if not f0_condition else models['bigvgan_44k_model']
    # Whisper models are passed directly to _process_whisper_features_robust
    campplus_model = models['campplus_model']
    rmvpe = models['rmvpe']
    
    sr_vc = models['sr'] 
    hop_length = models['hop_length']
    
    max_context_window = sr_vc // hop_length * 30 # For DiT/CFM processing
    overlap_frame_len = 16 
    overlap_wave_len = overlap_frame_len * hop_length
    
    source_audio_orig, sr_orig = librosa.load(source_path, sr=None)
    if sr_orig != sr_vc:
        source_audio_orig = librosa.resample(source_audio_orig, orig_sr=sr_orig, target_sr=sr_vc)
    
    ref_audio_orig, sr_ref_orig = librosa.load(target_path, sr=None)
    if sr_ref_orig != sr_vc:
        ref_audio_orig = librosa.resample(ref_audio_orig, orig_sr=sr_ref_orig, target_sr=sr_vc)

    if len(ref_audio_orig) > sr_vc * 25:
        ref_audio_orig = ref_audio_orig[:sr_vc * 25]

    source_audio = torch.tensor(source_audio_orig).unsqueeze(0).float().to(device)
    ref_audio = torch.tensor(ref_audio_orig).unsqueeze(0).float().to(device)

    # --- Resample for Whisper ---
    converted_waves_16k = torchaudio.functional.resample(source_audio, sr_vc, 16000)
    ori_waves_16k = torchaudio.functional.resample(ref_audio, sr_vc, 16000)
    
    # --- ROBUST Whisper Feature Extraction ---
    models['whisper_model'].to(device) # Ensure on correct device
    S_alt = _process_whisper_features_robust(converted_waves_16k, models['whisper_model'], models['whisper_feature_extractor'], device)
    S_ori = _process_whisper_features_robust(ori_waves_16k, models['whisper_model'], models['whisper_feature_extractor'], device)

    # --- Mel Spectrograms and Style ---
    mel = mel_fn(source_audio.float())
    mel2 = mel_fn(ref_audio.float())

    target_lengths = torch.LongTensor([int(mel.size(2) * length_adjust)]).to(mel.device)
    target2_lengths = torch.LongTensor([mel2.size(2)]).to(mel2.device)

    feat2 = torchaudio.compliance.kaldi.fbank(ori_waves_16k, num_mel_bins=80, dither=0, sample_frequency=16000)
    feat2 = feat2 - feat2.mean(dim=0, keepdim=True)
    style2 = campplus_model(feat2.unsqueeze(0))

    # --- F0 Processing ---
    F0_ori, F0_alt, shifted_f0_alt = None, None, None
    if f0_condition and rmvpe:
        F0_ori_np = rmvpe.infer_from_audio(ori_waves_16k[0].cpu().numpy(), thred=0.03) # rmvpe expects numpy
        F0_alt_np = rmvpe.infer_from_audio(converted_waves_16k[0].cpu().numpy(), thred=0.03)
        F0_ori = torch.from_numpy(F0_ori_np).to(device)[None]
        F0_alt = torch.from_numpy(F0_alt_np).to(device)[None]
        
        log_f0_alt = torch.log(F0_alt + 1e-5)
        if auto_f0_adjust:
            voiced_F0_ori = F0_ori[F0_ori > 1]; voiced_F0_alt = F0_alt[F0_alt > 1]
            if len(voiced_F0_ori) > 0 and len(voiced_F0_alt) > 0:
                median_log_f0_ori = torch.median(torch.log(voiced_F0_ori + 1e-5))
                median_log_f0_alt = torch.median(torch.log(voiced_F0_alt + 1e-5))
                log_f0_alt[F0_alt > 1] = log_f0_alt[F0_alt > 1] - median_log_f0_alt + median_log_f0_ori
        shifted_f0_alt = torch.exp(log_f0_alt)
        if pitch_shift != 0:
            shifted_f0_alt[F0_alt > 1] = adjust_f0_semitones_vp2(shifted_f0_alt[F0_alt > 1], pitch_shift)
    
    # --- Length Regulation ---
    cond, _, _, _, _ = inference_module.length_regulator(S_alt, ylens=target_lengths, n_quantizers=3, f0=shifted_f0_alt)
    prompt_condition, _, _, _, _ = inference_module.length_regulator(S_ori, ylens=target2_lengths, n_quantizers=3, f0=F0_ori)
    
    # --- DiT/CFM Processing Loop (Handles its own chunking for acoustic model features) ---
    max_source_window_dit = max_context_window - mel2.size(2) 
    if max_source_window_dit <= 0: 
        max_source_window_dit = cond.size(1) 
        print(f"Warning: Reference audio (mel length {mel2.size(2)}) is long. Processing source in one go for DiT/CFM.")

    processed_frames_dit = 0 
    generated_wave_chunks_for_segment = [] 
    previous_vocoder_output_overlap_chunk = None 
    
    total_dit_frames = cond.size(1)
    num_dit_chunks_for_progress = (total_dit_frames + max_source_window_dit -1) // max_source_window_dit if max_source_window_dit > 0 else 1
    
    current_dit_chunk_idx = 0
    while processed_frames_dit < total_dit_frames:
        current_dit_chunk_idx += 1
        chunk_cond_dit = cond[:, processed_frames_dit : processed_frames_dit + max_source_window_dit] 
        is_last_dit_chunk = (processed_frames_dit + max_source_window_dit) >= total_dit_frames
        
        cat_condition = torch.cat([prompt_condition, chunk_cond_dit], dim=1)
        
        with torch.autocast(device_type=device.type, dtype=torch.float16 if device.type == 'cuda' else torch.float32):
            vc_target_mel = inference_module.cfm.inference(cat_condition,
                                                    torch.LongTensor([cat_condition.size(1)]).to(mel2.device),
                                                    mel2, style2, None, diffusion_steps,
                                                    inference_cfg_rate=inference_cfg_rate)
            vc_target_mel = vc_target_mel[:, :, mel2.size(-1):] 
            
        vc_wave_chunk = bigvgan_fn(vc_target_mel.float())[0]
        
        if progress_callback:
            # Progress is now relative to the DiT loop within this segment
            progress_within_segment = (current_dit_chunk_idx / num_dit_chunks_for_progress) * 100
            progress_callback(int(progress_within_segment), 
                              f"VC DiT {current_dit_chunk_idx}/{num_dit_chunks_for_progress}: {min(processed_frames_dit + vc_target_mel.size(2), total_dit_frames)}/{total_dit_frames} frames")

        if not generated_wave_chunks_for_segment: 
            if is_last_dit_chunk or overlap_wave_len == 0:
                output_wave_for_stitch = vc_wave_chunk[0].cpu().numpy()
            else:
                output_wave_for_stitch = vc_wave_chunk[0, :-overlap_wave_len].cpu().numpy()
            generated_wave_chunks_for_segment.append(output_wave_for_stitch)
            previous_vocoder_output_overlap_chunk = vc_wave_chunk[0, -overlap_wave_len:] if overlap_wave_len > 0 else None
        elif is_last_dit_chunk or overlap_wave_len == 0:
            if previous_vocoder_output_overlap_chunk is not None and overlap_wave_len > 0:
                 output_wave_for_stitch = crossfade_vp2(previous_vocoder_output_overlap_chunk.cpu().numpy(), vc_wave_chunk[0].cpu().numpy(), overlap_wave_len)
            else:
                output_wave_for_stitch = vc_wave_chunk[0].cpu().numpy()
            generated_wave_chunks_for_segment.append(output_wave_for_stitch)
        else: 
            output_wave_for_stitch = crossfade_vp2(previous_vocoder_output_overlap_chunk.cpu().numpy(), vc_wave_chunk[0, :-overlap_wave_len].cpu().numpy(), overlap_wave_len)
            generated_wave_chunks_for_segment.append(output_wave_for_stitch)
            previous_vocoder_output_overlap_chunk = vc_wave_chunk[0, -overlap_wave_len:]

        if is_last_dit_chunk: break
        processed_frames_dit += vc_target_mel.size(2) - (overlap_frame_len if overlap_wave_len > 0 else 0)
        if processed_frames_dit >= total_dit_frames: break 

    final_output_for_segment = np.concatenate(generated_wave_chunks_for_segment) if generated_wave_chunks_for_segment else np.array([], dtype=np.float32)
    return sr_vc, final_output_for_segment

# --- RIR Application (Original and New for S2R) ---
def apply_reverb_to_audio_segment( # For simulated RIR
    input_audio_path_str: str, 
    output_audio_path_str: str, 
    target_sr: int, 
    room_dim_list: list, 
    rt60_target: float, 
    progress_callback=None):

    if progress_callback: progress_callback(0, f"Applying reverb: Loading segment {Path(input_audio_path_str).name}")
    studio_audio, studio_fs_orig = librosa.load(input_audio_path_str, sr=None, mono=True)
    if studio_fs_orig != target_sr:
        studio_audio = librosa.resample(studio_audio, orig_sr=studio_fs_orig, target_sr=target_sr)
    
    if studio_audio.ndim == 1:
        studio_audio = studio_audio[:, np.newaxis] 
        studio_audio_pb = studio_audio 
    elif studio_audio.shape[0] < studio_audio.shape[1]: 
        studio_audio_pb = studio_audio.T 
    else: 
        studio_audio_pb = studio_audio

    fs = target_sr 

    V = np.prod(room_dim_list)
    Sx, Sy, Sz = room_dim_list
    S_total = 2 * (Sx*Sy + Sx*Sz + Sy*Sz)
    
    if rt60_target <= 0: rt60_target = 0.01 
    alpha = 0.161 * V / (rt60_target * S_total) if S_total > 0 else 0.5
    alpha = np.clip(alpha, 0.01, 0.99) 

    if progress_callback: progress_callback(30, f"Simulating room (dim: {room_dim_list}, RT60: {rt60_target:.2f}s, alpha: {alpha:.2f})")
    try:
        room = pra.ShoeBox(room_dim_list, fs=fs, materials=pra.Material(alpha), max_order=15)
    except Exception as e:
        print(f"Error creating ShoeBox room (dims: {room_dim_list}, alpha: {alpha:.2f}): {e}")
        sf.write(output_audio_path_str, studio_audio.squeeze(), fs)
        if progress_callback: progress_callback(100, "Room sim failed.")
        return
    
    source_pos = [room_dim_list[0]/2, room_dim_list[1]/2, room_dim_list[2]/2]
    mic_pos = [source_pos[0] + 1, source_pos[1], source_pos[2]] 
    mic_pos = [min(max(mic_pos[i], 0.1), room_dim_list[i]-0.1) for i in range(3)] 

    room.add_source(source_pos)
    room.add_microphone_array(pra.MicrophoneArray(np.array([mic_pos]).T, fs=fs)) 
    
    if progress_callback: progress_callback(60, "Computing RIR...")
    try:
        room.compute_rir()
        if not room.rir or not room.rir[0] or room.rir[0][0] is None or len(room.rir[0][0]) == 0:
            raise ValueError("RIR computation failed or resulted in empty RIR.")
        rir = room.rir[0][0].astype(np.float32)
    except Exception as e:
        print(f"RIR computation error: {e}. Skipping reverb.")
        sf.write(output_audio_path_str, studio_audio.squeeze(), fs)
        if progress_callback: progress_callback(100, "RIR computation failed.")
        return
        
    if progress_callback: progress_callback(80, "Applying RIR via Pedalboard...")
    convolution = Convolution(rir, sample_rate=fs) 
    board = Pedalboard([convolution])
    output_audio_aligned = board(studio_audio_pb, sample_rate=fs) 
    sf.write(output_audio_path_str, output_audio_aligned, fs)
    if progress_callback: progress_callback(100, "Reverb application complete.")
    print(f"Reverberated audio saved to {output_audio_path_str}")

# --- RT60 Estimation Helper ---
def estimate_rt60_from_audio(audio_path_str, progress_callback=None):

    if progress_callback: progress_callback(10, "Loading audio for RT60 estimation...")
    audio, fs = librosa.load(audio_path_str, sr=None, mono=True)
    if progress_callback: progress_callback(50, "Estimating RT60...")
    estimator = BlindRT60(fs=fs)
    rt60 = estimator.estimate(audio) 
    if progress_callback: progress_callback(100, f"Estimated RT60: {rt60:.3f}s")
    return rt60

# --- Speaker Diarization Helper ---
def extract_speaker_times(rttm_file, target_speaker):

    times = []
    try:
        with open(rttm_file, "r") as f:
            for line in f:
                if "SPEAKER" in line: 
                    parts = line.split()
                    if len(parts) >= 8:
                        try:
                            speaker_id_from_file = parts[7] 
                            if speaker_id_from_file == target_speaker:
                                start = float(parts[3])
                                duration = float(parts[4])
                                end = start + duration
                                times.append((start, end))
                        except (ValueError, IndexError):
                            print(f"Could not parse RTTM line: {line.strip()}")
                            continue
    except FileNotFoundError:
        print(f"RTTM file not found: {rttm_file}")
    return times

# --- WaveformWidget (QPainter version, from previous diff) ---
class WaveformWidget(QWidget): 

    clickedPosition = Signal(float) 
    selectionFinalized = Signal(float, float)

    def __init__(self, parent_window, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.parent_window = parent_window
        self.setMinimumHeight(70) # Reduced height to 70% of original 100
        self.setMouseTracking(True) 

        self.y_data_normalized = None 
        self.duration_sec = 0
        
        self.playback_cursor_pos_sec = 0.0
        self.show_playback_cursor = False

        self.selection_start_sec = None
        self.selection_end_sec = None
        self.is_selecting = False
        self.is_dragging_playback_cursor = False
        self.playback_cursor_handle_width = 10 # pixels, for easier grabbing

        self.visual_markers = [] 

        self.waveform_pen = QPen(QColor(0, 0, 255, 180), 1.5)
        self.cursor_pen = QPen(Qt.red, 2)
        self.selection_brush = QBrush(QColor(0, 0, 255, 50))

    def load_audio(self, y_for_plot_normalized, original_sr, original_duration_sec):
        self.y_data_normalized = y_for_plot_normalized
        self.duration_sec = original_duration_sec 
        self.playback_cursor_pos_sec = 0.0
        self.show_playback_cursor = False 
        self.selection_start_sec = None
        self.selection_end_sec = None
        self.is_selecting = False
        self.is_dragging_playback_cursor = False
        self.visual_markers.clear()
        self.update() 

    def set_playback_cursor(self, time_sec):
        if self.duration_sec > 0:
            self.playback_cursor_pos_sec = max(0, min(time_sec, self.duration_sec))
            self.show_playback_cursor = True
            self.update()

    def hide_playback_cursor(self):
        self.show_playback_cursor = False
        self.update()

    def add_visual_marker(self, start_sec, end_sec, color=QColor(255, 165, 0, 100)): 
        if self.duration_sec == 0 or end_sec <= start_sec:
            return
        self.visual_markers.append((max(0, start_sec), min(self.duration_sec, end_sec), QBrush(color)))
        self.visual_markers.sort() 
        self.update()

    def clear_all_visual_markers(self):
        self.visual_markers.clear()
        self.selection_start_sec = None
        self.selection_end_sec = None
        self.is_selecting = False
        self.is_dragging_playback_cursor = False
        self.update()

    def get_current_selection(self):
        if self.selection_start_sec is not None and self.selection_end_sec is not None:
            start = min(self.selection_start_sec, self.selection_end_sec)
            end = max(self.selection_start_sec, self.selection_end_sec)
            if end > start + 0.01: 
                return start, end
        return None, None

    def _time_to_x(self, time_sec):
        if self.duration_sec == 0: return 0
        return (time_sec / self.duration_sec) * self.width()

    def _x_to_time(self, x_pos):
        if self.width() == 0: return 0
        return (x_pos / self.width()) * self.duration_sec

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        
        width = self.width()
        height = self.height()
        
        # painter.fillRect(self.rect(), Qt.black) # Removed to make background transparent
        if self.y_data_normalized is not None and len(self.y_data_normalized) > 0 and self.duration_sec > 0:
            for start_s, end_s, brush in self.visual_markers:
                x_start = self._time_to_x(start_s)
                x_end = self._time_to_x(end_s)
                painter.fillRect(QRectF(x_start, 0, x_end - x_start, height), brush)

            current_sel = self.get_current_selection()
            if current_sel[0] is not None:
                sel_x_start = self._time_to_x(current_sel[0])
                sel_x_end = self._time_to_x(current_sel[1])
                painter.fillRect(QRectF(sel_x_start, 0, sel_x_end - sel_x_start, height), self.selection_brush)

            painter.setPen(self.waveform_pen)
            num_points = len(self.y_data_normalized)
            points_per_pixel = num_points / width if width > 0 else num_points
            
            if points_per_pixel < 1 and num_points > 1: 
                path = QPolygonF()
                for i in range(num_points):
                    t = (i / (num_points -1)) * self.duration_sec if num_points > 1 else 0 
                    x = self._time_to_x(t)
                    y_val = self.y_data_normalized[i]
                    y = height / 2 - (y_val * height / 2.2) 
                    path.append(QPointF(x,y))
                painter.drawPolyline(path)
            elif num_points > 0 : 
                for x_pixel in range(width):
                    start_idx = int(x_pixel * points_per_pixel)
                    end_idx = int((x_pixel + 1) * points_per_pixel)
                    if start_idx >= end_idx: end_idx = start_idx + 1 
                    if end_idx > num_points: end_idx = num_points
                    if start_idx >= num_points: break

                    segment_data = self.y_data_normalized[start_idx:end_idx]
                    if len(segment_data) == 0: continue
                    
                    min_val = np.min(segment_data)
                    max_val = np.max(segment_data)
                    
                    y_min = height / 2 - (min_val * height / 2.2)
                    y_max = height / 2 - (max_val * height / 2.2)
                    painter.drawLine(QPointF(x_pixel, y_min), QPointF(x_pixel, y_max))
            
            if self.show_playback_cursor:
                painter.setPen(self.cursor_pen)
                cursor_x = self._time_to_x(self.playback_cursor_pos_sec)
                painter.drawLine(QPointF(cursor_x, 0), QPointF(cursor_x, height))
        else:
            painter.setPen(Qt.white)
            painter.drawText(self.rect(), Qt.AlignCenter, "No audio loaded")

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and self.y_data_normalized is not None and self.duration_sec > 0:
            time_sec = self._x_to_time(event.pos().x())
            time_sec = max(0, min(time_sec, self.duration_sec)) # Clamp time

            # Check if clicking on the playback cursor handle
            if self.show_playback_cursor:
                cursor_center_x = self._time_to_x(self.playback_cursor_pos_sec)
                handle_half_width = self.playback_cursor_handle_width / 2.0
                if cursor_center_x - handle_half_width <= event.pos().x() <= cursor_center_x + handle_half_width:
                    self.is_dragging_playback_cursor = True
                    self.is_selecting = False  # Prevent selection when dragging cursor
                    self.set_playback_cursor(time_sec)  # Update cursor position immediately
                    self.clickedPosition.emit(time_sec)  # Emit signal to seek audio
                    self.update()
                    return  # Consume event

            # If not dragging cursor, proceed with normal click (seek and/or start selection)
            self.clickedPosition.emit(time_sec)
            self.is_selecting = True # Start selection process
            self.selection_start_sec = time_sec # For selection
            self.selection_end_sec = time_sec # For selection
            self.update()
        # super().mousePressEvent(event) # Don't call super if we handle it fully

    def mouseMoveEvent(self, event):
        if self.is_dragging_playback_cursor and self.y_data_normalized is not None and self.duration_sec > 0:
            time_sec = self._x_to_time(event.pos().x())
            time_sec = max(0, min(time_sec, self.duration_sec)) # Clamp time
            self.set_playback_cursor(time_sec)  # Updates visual position and calls self.update()
            self.clickedPosition.emit(time_sec)  # Emit for continuous seeking
        elif self.is_selecting and self.y_data_normalized is not None and self.duration_sec > 0:
            self.selection_end_sec = self._x_to_time(event.pos().x()) # For selection
            self.update() # For selection
        # super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self.y_data_normalized is not None and self.duration_sec > 0:
            if self.is_dragging_playback_cursor:
                self.is_dragging_playback_cursor = False
                # Final position already set by set_playback_cursor in mouseMove or mousePress
                # Emit signal one last time to ensure audio seeks to the final dragged position
                time_sec = self._x_to_time(event.pos().x())
                time_sec = max(0, min(time_sec, self.duration_sec)) # Clamp time
                self.clickedPosition.emit(time_sec)
                self.update()
                return # Consume event

            if self.is_selecting: # Handle selection finalization
                self.is_selecting = False
                self.selection_end_sec = self._x_to_time(event.pos().x())
                start, end = self.get_current_selection()
                if start is not None and end is not None:
                    self.selectionFinalized.emit(start, end)
                self.update() # For selection
        # super().mouseReleaseEvent(event)

    def clear_selection(self):
        self.selection_start_sec = None
        self.selection_end_sec = None
        self.is_selecting = False
        self.update()

# --- Worker Thread ---
class WorkerThread(QThread):

    progress = Signal(int, str) 
    finished = Signal(object, str) 
    
    def __init__(self, func, *args, **kwargs):
        super().__init__()
        self.func = func
        self.args = args
        self.kwargs = kwargs

    def run(self):
        try:
            self.kwargs['progress_callback'] = self.progress_callback_adapter
            result = self.func(*self.args, **self.kwargs)
            self.finished.emit(result, "Task completed successfully.")
        except Exception as e:
            import traceback
            tb_str = traceback.format_exc()
            print(f"Error in worker thread: {e}\n{tb_str}")
            self.finished.emit(None, f"Error: {str(e)}") 
            
    def progress_callback_adapter(self, value, desc):
        self.progress.emit(int(value), desc)

# --- Main Window ---
class MainWindow(QMainWindow):
    def __init__(self):
        # ... (constructor and _init_ui, _connect_signals as before, with WaveformWidget(self)) ...
        super().__init__()
        self.setWindowTitle("VideoVoiceSwap") # Updated Title
        self.setGeometry(50, 50, 1600, 950) # Slightly larger

        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self.main_layout = QVBoxLayout(self.central_widget)

        self.input_mp4_path = None
        self.target_voice_path = None
        self.output_dir_path = None 
        
        self.source_audio_full_path = None 
        self.source_audio_sr = None
        self.source_audio_duration_sec = 0
        self.source_time_markers = [] 

        self.swapped_audio_full_path = None
        self.swapped_audio_markers = [] 

        self.estimated_rir_path = None # Path to the RIR estimated by Speech2RIR

        self.diarization_results = None 
        self.auto_rir_segment_duration_sec = 20 # Default duration for auto RIR segments
        self.scene_cuts_sec = [] # To store detected scene cut timestamps in seconds

        self.player = QMediaPlayer()
        self.audio_output = QAudioOutput()
        self.player.setAudioOutput(self.audio_output)
        self.player.positionChanged.connect(self._update_waveform_cursor_on_play)
        self.player.playbackStateChanged.connect(self._on_playback_state_changed)
        
        self.current_worker = None

        self._init_ui()
        self._connect_signals()

        TMP_DIR.mkdir(parents=True, exist_ok=True)
        
        self.hf_token = HUGGING_FACE_TOKEN_PLACEHOLDER 
        self.hf_token_edit.setText(self.hf_token) 
        self.clearvoice_se_model_name = 'MossFormer2_SE_48K' # Default SE model
        self.swapped_audio_waveform_widget.hide() 

    def _init_ui(self):
        # ... (UI setup as before, ensuring WaveformWidget(self) is used) ...
        # --- Top Row: File Inputs & Room/HF Token ---
        top_row_layout = QHBoxLayout()
        
        # --- Left Pane for Top Row (Input Files & Global Config) ---
        left_top_pane_widget = QWidget()
        left_top_pane_layout = QHBoxLayout(left_top_pane_widget) # Changed to QHBoxLayout
        left_top_pane_layout.setContentsMargins(0,0,0,0) # Optional: remove inner margins
        # left_top_pane_widget.setStyleSheet("border: 1px solid red;") # For debugging layout

        input_files_group = QGroupBox("Input Files")
        input_files_layout = QVBoxLayout()
        mp4_file_layout = QHBoxLayout()
        self.mp4_label = QLineEdit("No MP4 file selected")
        self.mp4_label.setReadOnly(True)
        self.mp4_button = QPushButton("Select Input MP4")
        mp4_file_layout.addWidget(self.mp4_label)
        mp4_file_layout.addWidget(self.mp4_button)
        input_files_layout.addLayout(mp4_file_layout)
        
        wav_file_layout = QHBoxLayout()
        self.wav_label = QLineEdit("No Target voice audio file selected")
        self.wav_label.setReadOnly(True)
        self.wav_button = QPushButton("Select Target Audio")
        wav_file_layout.addWidget(self.wav_label)
        wav_file_layout.addWidget(self.wav_button)

        self.clean_target_voice_button = QPushButton("Clean Target")
        self.clean_target_voice_button.setToolTip("Clean Target Voice (Speech Enhancement).\nApply Speech Enhancement to the selected target voice file.\nRequires ClearVoice models and configs.")
        self.clean_target_voice_button.setEnabled(False) # Enabled when target wav is selected
        wav_file_layout.addWidget(self.clean_target_voice_button)
        input_files_layout.addLayout(wav_file_layout)

        output_dir_layout = QHBoxLayout()
        self.output_dir_label = QLineEdit("No output directory selected")
        self.output_dir_label.setReadOnly(True)
        self.output_dir_button = QPushButton("Select Output Directory")
        output_dir_layout.addWidget(self.output_dir_label)
        output_dir_layout.addWidget(self.output_dir_button)
        input_files_layout.addLayout(output_dir_layout)
        input_files_group.setLayout(input_files_layout)
        left_top_pane_layout.addWidget(input_files_group) # Add to left pane

        config_group = QGroupBox("Global Configuration")
        config_layout = QVBoxLayout()

        env_room_layout = QHBoxLayout()
        env_layout = QVBoxLayout()
        env_layout.addWidget(QLabel("BlindRT60 - Environment:"))
        self.environment_combo = QComboBox()
        self.environment_combo.addItems(["Living Room", "Outside"]) # Consistent casing
        env_layout.addWidget(self.environment_combo)
        env_room_layout.addLayout(env_layout)

        # room_dim_layout_v = QVBoxLayout()
        # room_dim_layout_v.addWidget(QLabel("Room Dimensions (X,Y,Z m):"))
        # self.room_dim_edit = QLineEdit("8,7,3.2") 
        # room_dim_layout_v.addWidget(self.room_dim_edit)
        # env_room_layout.addLayout(room_dim_layout_v)
        # config_layout.addLayout(env_room_layout)

        # rt60_calc_layout = QHBoxLayout()
        # self.calculate_rt60_button = QPushButton("Calc RT60 (Source)")
        # rt60_calc_layout.addWidget(self.calculate_rt60_button)
        # rt60_display_v_layout = QVBoxLayout()
        # rt60_display_v_layout.addWidget(QLabel("BlindRT60 - Estimated Source RT60 (s):"))
        # self.rt60_display_edit = QLineEdit()
        # self.rt60_display_edit.setReadOnly(True); self.rt60_display_edit.setPlaceholderText("N/A")
        # rt60_display_v_layout.addWidget(self.rt60_display_edit)
        # rt60_calc_layout.addLayout(rt60_display_v_layout)
        # config_layout.addLayout(rt60_calc_layout)
        # --- Top Area with Two Columns ---
        top_columns_layout = QHBoxLayout()

        # Left Column
        left_column_v_layout = QVBoxLayout()
        left_column_v_layout.addWidget(QLabel("BlindRT60 - Environment:"))
        self.environment_combo = QComboBox()
        self.environment_combo.addItems(["Living Room", "Outside"]) # Consistent casing
        left_column_v_layout.addWidget(self.environment_combo)
        self.calculate_rt60_button = QPushButton("Calc RT60 (Source)")
        left_column_v_layout.addWidget(self.calculate_rt60_button)
        left_column_v_layout.addStretch(1) # Push elements to the top
        top_columns_layout.addLayout(left_column_v_layout)

        # Right Column
        right_column_v_layout = QVBoxLayout()
        right_column_v_layout.addWidget(QLabel("Room Dimensions (X,Y,Z m):"))
        self.room_dim_edit = QLineEdit("8,7,3.2") # Default from existing code in main_app2.py
        right_column_v_layout.addWidget(self.room_dim_edit)
        right_column_v_layout.addWidget(QLabel("BlindRT60 - Estimated Source RT60 (s):"))
        self.rt60_display_edit = QLineEdit()
        self.rt60_display_edit.setReadOnly(True); self.rt60_display_edit.setPlaceholderText("N/A")
        right_column_v_layout.addWidget(self.rt60_display_edit)
        right_column_v_layout.addStretch(1) # Push elements to the top
        top_columns_layout.addLayout(right_column_v_layout)

        config_layout.addLayout(top_columns_layout)

        hf_scene_layout = QHBoxLayout()
        hf_layout_v = QVBoxLayout()
        hf_layout_v.addWidget(QLabel("HF Token (For Speaker Diarization):"))
        self.hf_token_edit = QLineEdit()
        hf_layout_v.addWidget(self.hf_token_edit)
        hf_scene_layout.addLayout(hf_layout_v)

        self.detect_scene_cuts_button = QPushButton("Detect Scene Cuts in Video")
        if not SCENEDETECT_AVAILABLE:
            self.detect_scene_cuts_button.setEnabled(False)
            self.detect_scene_cuts_button.setToolTip("PySceneDetect library not installed.")
        hf_scene_layout.addWidget(self.detect_scene_cuts_button, 0, Qt.AlignBottom) # Align to bottom if text is shorter
        config_layout.addLayout(hf_scene_layout)
        config_group.setLayout(config_layout)
        left_top_pane_layout.addWidget(config_group) # Add to left pane
        
        top_row_layout.addWidget(left_top_pane_widget, 1) # Add left pane to top_row with stretch 1
        
        self.main_layout.addLayout(top_row_layout)
        
        # --- Main Splitter (Define it before trying to add widgets to its children) ---
        main_splitter = QSplitter(Qt.Horizontal)

        # --- Source Audio Pane (Left side of Splitter) ---
        source_audio_pane = QWidget()
        source_audio_layout = QVBoxLayout(source_audio_pane)
        source_audio_pane.setMinimumWidth(200) # Adjusted from 400 to give more space to center

        source_waveform_group = QGroupBox("Source Audio (Voice Conversion Marking)")
        source_waveform_layout = QVBoxLayout()
        self.source_waveform_widget = WaveformWidget(self) 
        source_waveform_layout.addWidget(self.source_waveform_widget, stretch=1)
        source_waveform_group.setLayout(source_waveform_layout) 
        source_audio_layout.addWidget(source_waveform_group, stretch=0) # Waveform group takes minimum height

        audio_ctrl_layout = QHBoxLayout()
        self.play_source_button = QPushButton("Play Source") 
        self.pause_source_button = QPushButton("Pause")
        self.stop_source_button = QPushButton("Stop")
        audio_ctrl_layout.addWidget(self.play_source_button)
        audio_ctrl_layout.addWidget(self.pause_source_button)
        audio_ctrl_layout.addWidget(self.stop_source_button)
        source_audio_layout.addLayout(audio_ctrl_layout)

        marker_controls_group = QGroupBox("Time Markers & Speaker Diarization")
        marker_controls_layout = QVBoxLayout()

        add_apply_marker_buttons_layout = QHBoxLayout() 
        self.mark_full_audio_button = QPushButton("Mark Full Audio")
        self.mark_full_audio_button.setToolTip("Clears existing markers and adds a single marker spanning the entire source audio duration.")
        add_apply_marker_buttons_layout.addWidget(self.mark_full_audio_button)

        speaker_diar_layout = QHBoxLayout()
        self.detect_speakers_button = QPushButton("Detect Speakers")
        if not PYANNOTE_AVAILABLE:
            self.detect_speakers_button.setEnabled(False)
            self.detect_speakers_button.setToolTip("pyannote.audio not installed")
        speaker_diar_layout.addWidget(self.detect_speakers_button)
        self.speaker_list_combo = QComboBox()
        self.speaker_list_combo.setPlaceholderText("Detected Speakers")
        speaker_diar_layout.addWidget(self.speaker_list_combo)
        marker_controls_layout.addLayout(speaker_diar_layout)

        self.apply_speaker_markers_button = QPushButton("Apply Speaker Markers")
        add_apply_marker_buttons_layout.addWidget(self.apply_speaker_markers_button)
        marker_controls_layout.addLayout(add_apply_marker_buttons_layout)
        marker_controls_layout.addWidget(QLabel("Current Time Markers (Start - End seconds):"))
        self.source_marker_list_widget = QListWidget()
        self.source_marker_list_widget.setSelectionMode(QListWidget.ExtendedSelection) 
        marker_controls_layout.addWidget(self.source_marker_list_widget)
        marker_buttons_layout = QHBoxLayout()
        self.remove_selected_source_markers_button = QPushButton("Remove Selection Markers")
        self.clear_source_markers_button = QPushButton("Clear All Markers")
        marker_buttons_layout.addWidget(self.remove_selected_source_markers_button)
        marker_buttons_layout.addWidget(self.clear_source_markers_button)
        marker_controls_layout.addLayout(marker_buttons_layout)
        marker_controls_group.setLayout(marker_controls_layout)
        source_audio_layout.addWidget(marker_controls_group, stretch=1)
        
        # Example: Add UI elements for scene detection speedup
        # In your QGroupBox for scene detection or a new one:
        scene_detection_options_group = QGroupBox("Scene Detection Speed Options")
        scene_detection_options_layout = QVBoxLayout()

        self.sd_detector_combo = QComboBox()
        self.sd_detector_combo.addItems(["ContentDetector (Default)", "HashDetector (Faster)", "AdaptiveDetector", "HistogramDetector (Faster)"])
        scene_detection_options_layout.addWidget(QLabel("Detector:"))
        scene_detection_options_layout.addWidget(self.sd_detector_combo)

        self.sd_auto_downscale_checkbox = QCheckBox("Enable Auto Downscaling (Recommended)")
        self.sd_auto_downscale_checkbox.setChecked(True)
        scene_detection_options_layout.addWidget(self.sd_auto_downscale_checkbox)
        
        downscale_layout = QHBoxLayout()
        downscale_layout.addWidget(QLabel("Manual Downscale Factor (if auto disabled):"))
        self.sd_manual_downscale_edit = QLineEdit("1") # 1 means no downscale if auto is off
        self.sd_manual_downscale_edit.setToolTip("Integer >= 1. Higher values are faster but less accurate.")
        downscale_layout.addWidget(self.sd_manual_downscale_edit)
        scene_detection_options_layout.addLayout(downscale_layout)

        skip_layout = QHBoxLayout()
        skip_layout.addWidget(QLabel("Frame Skip:"))
        self.sd_frame_skip_edit = QLineEdit("0") # 0 means no frame skip
        self.sd_frame_skip_edit.setToolTip("Integer >= 0. Higher values skip more frames (faster, less accurate).")
        skip_layout.addWidget(self.sd_frame_skip_edit)
        scene_detection_options_layout.addLayout(skip_layout)
        
        # Detector-specific threshold (example for ContentDetector)
        threshold_layout = QHBoxLayout()
        threshold_layout.addWidget(QLabel("ContentDetector Threshold:"))
        self.sd_content_threshold_edit = QLineEdit("27.0")
        self.sd_content_threshold_edit.setToolTip("Lower is more sensitive. Default: 27.0")
        threshold_layout.addWidget(self.sd_content_threshold_edit)
        scene_detection_options_layout.addLayout(threshold_layout)
        
        # Add similar QLineEdit for HashDetector threshold if you implement it as selectable
        # self.sd_hash_threshold_edit = QLineEdit("0.25") ...

        scene_detection_options_group.setLayout(scene_detection_options_layout)
        
        # Add this group to your main layout, e.g.,
        # self.main_layout.addWidget(scene_detection_options_group) 
        # Or, more likely, within a specific settings pane. For this example, I'll assume

        source_audio_layout.addWidget(scene_detection_options_group) # Add to source_audio_layout

        vc_params_scroll_area = QScrollArea()
        vc_params_scroll_area.setMinimumWidth(250)
        vc_params_scroll_area.setWidgetResizable(True)
        vc_params_widget = QWidget()
        vc_params_main_layout = QVBoxLayout(vc_params_widget)
        vc_params_group = QGroupBox("Voice Conversion Model Parameters")
        vc_params_layout = QVBoxLayout()

        # Echo Reduction Pre-processing
        echo_reduction_group = QGroupBox("Source Pre-processing")
        echo_reduction_layout = QVBoxLayout()
        self.reduce_source_echo_checkbox = QCheckBox("Reduce Source Echo (via ClearVoice SE before Voice Conversion)")
        echo_reduction_layout.addWidget(self.reduce_source_echo_checkbox)
        self.source_echo_rt60_threshold_edit = QLineEdit("0.7")
        echo_reduction_layout.addWidget(QLabel("RT60 Threshold for Echo Reduction (s):"))
        echo_reduction_layout.addWidget(self.source_echo_rt60_threshold_edit)
        echo_reduction_group.setLayout(echo_reduction_layout)
        vc_params_layout.addWidget(echo_reduction_group)

        # --- Row 1: Diffusion Steps & Length Adjustment ---
        vc_params_row1_layout = QHBoxLayout()

        # Diffusion Steps VBox
        diffusion_steps_v_layout = QVBoxLayout()
        diffusion_steps_v_layout.addWidget(QLabel("Diffusion Steps:"))
        self.diffusion_steps_slider = QSlider(Qt.Horizontal)
        self.diffusion_steps_slider.setRange(10, 100); self.diffusion_steps_slider.setValue(25)
        self.diffusion_steps_label = QLabel("25")
        ds_layout = QHBoxLayout(); ds_layout.addWidget(self.diffusion_steps_slider); ds_layout.addWidget(self.diffusion_steps_label)
        diffusion_steps_v_layout.addLayout(ds_layout)
        vc_params_row1_layout.addLayout(diffusion_steps_v_layout)

        # Length Adjustment VBox
        length_adjust_v_layout = QVBoxLayout()
        length_adjust_v_layout.addWidget(QLabel("Length Adjustment:"))
        self.length_adjust_slider = QSlider(Qt.Horizontal)
        self.length_adjust_slider.setRange(50, 150); self.length_adjust_slider.setValue(100) 
        self.length_adjust_label = QLabel("1.00")
        la_layout = QHBoxLayout(); la_layout.addWidget(self.length_adjust_slider); la_layout.addWidget(self.length_adjust_label)
        length_adjust_v_layout.addLayout(la_layout)
        vc_params_row1_layout.addLayout(length_adjust_v_layout)
        
        #vc_params_layout.addLayout(vc_params_row1_layout) # Add first row of paired sliders

        # --- Row 2: Inference CFG Rate & Pitch Shift ---
        #vc_params_row2_layout = QHBoxLayout()

        # Inference CFG Rate VBox
        cfg_rate_v_layout = QVBoxLayout()
        cfg_rate_v_layout.addWidget(QLabel("Inference CFG Rate:"))
        self.cfg_rate_slider = QSlider(Qt.Horizontal)
        self.cfg_rate_slider.setRange(10, 200); self.cfg_rate_slider.setValue(70) 
        self.cfg_rate_label = QLabel("0.70")
        cf_layout = QHBoxLayout(); cf_layout.addWidget(self.cfg_rate_slider); cf_layout.addWidget(self.cfg_rate_label)
        cfg_rate_v_layout.addLayout(cf_layout)
        vc_params_row1_layout.addLayout(cfg_rate_v_layout)
        
        # Pitch Shift VBox
        pitch_shift_v_layout = QVBoxLayout()
        pitch_shift_v_layout.addWidget(QLabel("Pitch Shift (Semitones):"))
        self.pitch_shift_slider = QSlider(Qt.Horizontal)
        self.pitch_shift_slider.setRange(-12, 12); self.pitch_shift_slider.setValue(0)
        self.pitch_shift_label = QLabel("0")
        ps_layout = QHBoxLayout(); ps_layout.addWidget(self.pitch_shift_slider); ps_layout.addWidget(self.pitch_shift_label)
        pitch_shift_v_layout.addLayout(ps_layout)
        vc_params_row1_layout.addLayout(pitch_shift_v_layout)

        vc_params_layout.addLayout(vc_params_row1_layout) # Add second row of paired sliders
        
        f0_checkboxes_layout = QHBoxLayout()
        self.f0_checkbox = QCheckBox("Use F0 Conditioned Model")
        self.auto_f0_checkbox = QCheckBox("Auto Adjust F0"); self.auto_f0_checkbox.setChecked(True)
        f0_checkboxes_layout.addWidget(self.f0_checkbox)
        f0_checkboxes_layout.addWidget(self.auto_f0_checkbox)
        vc_params_layout.addLayout(f0_checkboxes_layout)
        vc_params_group.setLayout(vc_params_layout)
        vc_params_main_layout.addWidget(vc_params_group)
        vc_params_main_layout.addStretch(1) 
        vc_params_scroll_area.setWidget(vc_params_widget)
        top_row_layout.addWidget(vc_params_scroll_area, 1) # Add stretch factor


        main_splitter = QSplitter(Qt.Horizontal)

        source_audio_pane = QWidget()
        source_audio_layout = QVBoxLayout(source_audio_pane)
        source_audio_pane.setMinimumWidth(200)
        source_waveform_group = QGroupBox("Source Audio (Voice Conversion Marking)")
        source_waveform_layout = QVBoxLayout()
        self.source_waveform_widget = WaveformWidget(self) 
        source_waveform_layout.addWidget(self.source_waveform_widget, stretch=1)
        source_waveform_group.setLayout(source_waveform_layout) 
        source_audio_layout.addWidget(source_waveform_group, stretch=0) # Waveform group takes minimum height
        audio_ctrl_layout = QHBoxLayout()
        self.play_source_button = QPushButton("Play Source") # Shorter
        self.pause_source_button = QPushButton("Pause")
        self.stop_source_button = QPushButton("Stop")
        audio_ctrl_layout.addWidget(self.play_source_button)
        audio_ctrl_layout.addWidget(self.pause_source_button)
        audio_ctrl_layout.addWidget(self.stop_source_button)
        source_audio_layout.addLayout(audio_ctrl_layout)
        marker_controls_group = QGroupBox("Time Markers & Speaker Diarization")
        marker_controls_layout = QVBoxLayout()

        add_apply_marker_buttons_layout = QHBoxLayout() # Keep this layout for future buttons if needed
        self.mark_full_audio_button = QPushButton("Mark Full Audio")
        self.mark_full_audio_button.setToolTip("Clears existing markers and adds a single marker spanning the entire source audio duration.")
        add_apply_marker_buttons_layout.addWidget(self.mark_full_audio_button)

        speaker_diar_layout = QHBoxLayout()
        self.detect_speakers_button = QPushButton("Detect Speakers")
        if not PYANNOTE_AVAILABLE:
            self.detect_speakers_button.setEnabled(False)
            self.detect_speakers_button.setToolTip("pyannote.audio not installed")
        speaker_diar_layout.addWidget(self.detect_speakers_button)
        self.speaker_list_combo = QComboBox()
        self.speaker_list_combo.setPlaceholderText("Detected Speakers")
        speaker_diar_layout.addWidget(self.speaker_list_combo)
        marker_controls_layout.addLayout(speaker_diar_layout)

        self.apply_speaker_markers_button = QPushButton("Apply Speaker Markers")
        add_apply_marker_buttons_layout.addWidget(self.apply_speaker_markers_button)
        marker_controls_layout.addLayout(add_apply_marker_buttons_layout)
        marker_controls_layout.addWidget(QLabel("Current Time Markers (Start - End seconds):"))
        self.source_marker_list_widget = QListWidget()
        self.source_marker_list_widget.setSelectionMode(QListWidget.ExtendedSelection) 
        marker_controls_layout.addWidget(self.source_marker_list_widget)
        marker_buttons_layout = QHBoxLayout()
        self.remove_selected_source_markers_button = QPushButton("Remove Selection Markers")
        self.clear_source_markers_button = QPushButton("Clear All Markers")
        marker_buttons_layout.addWidget(self.remove_selected_source_markers_button)
        marker_buttons_layout.addWidget(self.clear_source_markers_button)
        marker_controls_layout.addLayout(marker_buttons_layout)
        marker_controls_group.setLayout(marker_controls_layout)
        source_audio_layout.addWidget(marker_controls_group, stretch=1)
        main_splitter.addWidget(source_audio_pane)


        swapped_audio_pane = QWidget()
        swapped_audio_layout = QVBoxLayout(swapped_audio_pane)
        swapped_audio_pane.setMinimumWidth(400)
        swapped_waveform_group = QGroupBox("Swapped Audio (RIR / Preview)")
        swapped_waveform_layout = QVBoxLayout()
        self.swapped_audio_waveform_widget = WaveformWidget(self)
        swapped_waveform_layout.addWidget(self.swapped_audio_waveform_widget, stretch=1)
        swapped_waveform_group.setLayout(swapped_waveform_layout)
        swapped_audio_layout.addWidget(swapped_waveform_group, stretch=0) # Changed stretch to 0
        swapped_audio_ctrl_layout = QHBoxLayout()
        self.play_swapped_button = QPushButton("Play Swapped") # Shorter
        self.pause_swapped_button = QPushButton("Pause Swapped") # Consider connecting to self.pause_audio
        self.stop_swapped_button = QPushButton("Stop Swapped")   # Consider connecting to self.stop_audio
        swapped_audio_ctrl_layout.addWidget(self.play_swapped_button)
        swapped_audio_ctrl_layout.addWidget(self.pause_swapped_button)
        swapped_audio_ctrl_layout.addWidget(self.stop_swapped_button)
        swapped_audio_layout.addLayout(swapped_audio_ctrl_layout)

        rir_marker_group = QGroupBox("RIR Configuration Mode") # Renamed Group
        rir_marker_layout = QVBoxLayout()
        
        # Speech2RIR Checkbox
        self.use_speech2rir_checkbox = QCheckBox("Auto RIR from Source (Speech2RIR) - static environment")
        self.use_speech2rir_checkbox.setToolTip(
            "If checked, RIR will be estimated from the original video's audio and applied globally.\n"
            "Manual RIR markers below will be disabled."

        )
        # Check if S2R_Generator class was successfully imported
        if S2R_Generator is None:
             self.use_speech2rir_checkbox.setEnabled(False)
             self.use_speech2rir_checkbox.setToolTip("Speech2RIR model components not found or failed to import.")
             self.use_speech2rir_checkbox.setText("Auto RIR from Source (Speech2RIR) - N/A")
        else:
             self.use_speech2rir_checkbox.setEnabled(True)
             self.use_speech2rir_checkbox.setText("Auto RIR from Source (Speech2RIR)- static environment")
             
        self.use_speech2rir_checkbox.setChecked(False) # Default to manual
        rir_marker_layout.addWidget(self.use_speech2rir_checkbox)
        
        # Group for Manual/Simulated RIR (enabled/disabled by S2R checkbox)
        self.manual_rir_group = QGroupBox("Manual/Simulated RIR Markers")
        manual_rir_layout = QVBoxLayout()

        auto_rir_config_layout = QHBoxLayout()
        auto_rir_config_layout.addWidget(QLabel("Auto Speech2RIR Segment (s):"))
        self.auto_rir_segment_duration_edit = QLineEdit(str(self.auto_rir_segment_duration_sec))
        self.auto_rir_segment_duration_edit.setToolTip("Duration in seconds for segments when using 'Generate Auto RIR Markers'.")
        # Basic validation for the QLineEdit
        from PySide6.QtGui import QDoubleValidator
        double_validator = QDoubleValidator(1.0, 300.0, 1) # Min 1s, Max 300s, 1 decimal
        double_validator.setNotation(QDoubleValidator.StandardNotation)
        self.auto_rir_segment_duration_edit.setValidator(double_validator)
        auto_rir_config_layout.addWidget(self.auto_rir_segment_duration_edit)
        manual_rir_layout.addLayout(auto_rir_config_layout)

        self.use_scene_cuts_for_auto_rir_checkbox = QCheckBox("Use Scene Cuts for Auto RIR (if detected) - dynamic environment")
        self.use_scene_cuts_for_auto_rir_checkbox.setToolTip("If scene cuts are detected and this is checked, Auto RIR will use scenes as segments.")
        self.use_scene_cuts_for_auto_rir_checkbox.setEnabled(False) # Enabled after scene cuts are detected
        manual_rir_layout.addWidget(self.use_scene_cuts_for_auto_rir_checkbox)
        
        gen_auto_rir_scene_layout = QHBoxLayout()
        self.generate_auto_rir_markers_button = QPushButton("Auto Generate RIR Markers (Speech2RIR/segment)")
        self.generate_auto_rir_markers_button.setToolTip("Automatically segment original source audio and estimate an RIR for each segment using Speech2RIR.\nThese RIRs are then applied to the corresponding segments of the swapped audio.")
        gen_auto_rir_scene_layout.addWidget(self.generate_auto_rir_markers_button)
        gen_auto_rir_scene_layout.addWidget(self.use_scene_cuts_for_auto_rir_checkbox)
        manual_rir_layout.addLayout(gen_auto_rir_scene_layout)

        add_rir_rt60_layout = QHBoxLayout()
        self.add_rir_marker_button = QPushButton("Add RIR Marker for Selection")
        add_rir_rt60_layout.addWidget(self.add_rir_marker_button)
        self.use_estimated_rt60_checkbox = QCheckBox("Use Estimated BlindRT60 value") # Shortened
        self.use_estimated_rt60_checkbox.setToolTip("Use Estimated BlindRT60 value for RIR markers")
        self.use_estimated_rt60_checkbox.setChecked(False) 
        add_rir_rt60_layout.addWidget(self.use_estimated_rt60_checkbox)
        manual_rir_layout.addLayout(add_rir_rt60_layout)

        rir_param_layout = QHBoxLayout()
        rir_param_layout.addWidget(QLabel("Target RT60 (s) for new RIR marker:"))
        self.rir_target_rt60_edit = QLineEdit("0.5") 
        self.rir_target_rt60_edit.setPlaceholderText("e.g., 0.5")
        rir_param_layout.addWidget(self.rir_target_rt60_edit)
        manual_rir_layout.addLayout(rir_param_layout)
        manual_rir_layout.addWidget(QLabel("Current RIR Markers (Start - End, Params):"))
        self.rir_marker_list_widget = QListWidget()
        manual_rir_layout.addWidget(self.rir_marker_list_widget)
        rir_buttons_layout = QHBoxLayout()
        self.remove_selected_rir_markers_button = QPushButton("Remove Selected RIR Markers")
        self.clear_rir_markers_button = QPushButton("Clear All RIR Markers")
        rir_buttons_layout.addWidget(self.remove_selected_rir_markers_button)
        rir_buttons_layout.addWidget(self.clear_rir_markers_button)
        manual_rir_layout.addLayout(rir_buttons_layout)
        self.manual_rir_group.setLayout(manual_rir_layout)
        rir_marker_layout.addWidget(self.manual_rir_group)

        # S2R Dry/Wet Mix Control (Visible only when S2R is checked)
        self.s2r_mix_layout = QHBoxLayout()
        self.s2r_mix_label = QLabel("Speech2RIR Dry/Wet Mix (Wet %):")
        self.s2r_mix_slider = QSlider(Qt.Horizontal)
        self.s2r_mix_slider.setRange(0, 100); self.s2r_mix_slider.setValue(30) # Default 30% wet
        self.s2r_mix_value_label = QLabel("30%")
        self.s2r_mix_layout.addWidget(self.s2r_mix_label)
        self.s2r_mix_layout.addWidget(self.s2r_mix_slider)
        self.s2r_mix_layout.addWidget(self.s2r_mix_value_label)
        rir_marker_layout.addLayout(self.s2r_mix_layout)
        
        rir_marker_group.setLayout(rir_marker_layout)
        swapped_audio_layout.addWidget(rir_marker_group, stretch=1)
        main_splitter.addWidget(swapped_audio_pane)
        # Set initial sizes to be equal. The splitter will then scale them to fit.
        # Using large equal numbers signals an intent for equal distribution.
        main_splitter.setSizes([1000, 1000]) 
        self.main_layout.addWidget(main_splitter, stretch=1)

        bottom_section_layout = QHBoxLayout()
        process_status_group = QGroupBox("Processing Controls & Status")
        process_status_layout = QVBoxLayout()
        process_buttons_layout = QHBoxLayout()
        self.swap_voice_button = QPushButton("Swap Voice")
        self.swap_voice_button.setToolTip("Process Marked Segments for Voice Conversion")
        self.swap_voice_button.setStyleSheet("QPushButton { background-color: #2196F3; color: white; padding: 5px; border-radius: 4px; }") # Reduced padding
        process_buttons_layout.addWidget(self.swap_voice_button)
        self.final_process_button = QPushButton("Final Process")
        self.final_process_button.setToolTip("Apply RIR & Create Final Video")
        self.final_process_button.setStyleSheet("QPushButton { background-color: #4CAF50; color: white; padding: 5px; border-radius: 4px; font-weight: bold; }") # Reduced padding
        process_buttons_layout.addWidget(self.final_process_button)
        process_status_layout.addLayout(process_buttons_layout)
        self.progress_bar = QProgressBar()
        process_status_layout.addWidget(self.progress_bar)
        #process_status_layout.addWidget(QLabel("Status Log:")) # Re-add label if it was meant to be there
        self.status_box = QTextEdit()
        self.status_box.setReadOnly(True); self.status_box.setFixedHeight(96) # 80% of 120
        process_status_layout.addWidget(self.status_box)
        
        output_video_path_layout = QHBoxLayout() # Create a new QHBoxLayout
        output_video_path_layout.addWidget(QLabel("Output Video Path:"))
        self.output_video_label = QLineEdit("Output will appear here.")
        self.output_video_label.setReadOnly(True)
        output_video_path_layout.addWidget(self.output_video_label) # Add QLineEdit to the QHBoxLayout
        process_status_layout.addLayout(output_video_path_layout) # Add the QHBoxLayout to the QVBoxLayout
        process_status_group.setLayout(process_status_layout)
        bottom_section_layout.addWidget(process_status_group, stretch=1) # Changed stretch to 1, removed addStretch
        self.s2r_mix_slider.valueChanged.connect(lambda v: self.s2r_mix_value_label.setText(f"{v}%"))

        # Initial UI state setup based on default values
        self._on_environment_changed() # This will also call _on_speech2rir_toggled
        # The call to _on_speech2rir_toggled below is now redundant due to the above call.
        # self._on_speech2rir_toggled(self.use_speech2rir_checkbox.isChecked()) 
        self.main_layout.addLayout(bottom_section_layout)

    def _connect_signals(self):
        # ... (most signals connected as before) ...
        self.mp4_button.clicked.connect(self.select_mp4_file)
        self.wav_button.clicked.connect(self.select_wav_file)
        self.output_dir_button.clicked.connect(self.select_output_dir)
        self.calculate_rt60_button.clicked.connect(self.run_rt60_estimation_thread)

        self.detect_scene_cuts_button.clicked.connect(self.run_scene_cut_detection_thread)       
        self.diffusion_steps_slider.valueChanged.connect(lambda v: self.diffusion_steps_label.setText(str(v)))
        self.length_adjust_slider.valueChanged.connect(lambda v: self.length_adjust_label.setText(f"{v/100.0:.2f}"))
        self.cfg_rate_slider.valueChanged.connect(lambda v: self.cfg_rate_label.setText(f"{v/100.0:.2f}"))
        self.pitch_shift_slider.valueChanged.connect(lambda v: self.pitch_shift_label.setText(str(v)))

        self.play_source_button.clicked.connect(lambda: self.play_audio_segment(is_source=True))
        self.pause_source_button.clicked.connect(self.pause_audio) 
        self.stop_source_button.clicked.connect(self.stop_audio)   
        self.source_waveform_widget.clickedPosition.connect(lambda t: self.seek_audio(t, is_source=True)) 

        self.play_swapped_button.clicked.connect(lambda: self.play_audio_segment(is_source=False))
        self.pause_swapped_button.clicked.connect(self.pause_audio) 
        self.stop_swapped_button.clicked.connect(self.stop_audio)   
        self.swapped_audio_waveform_widget.clickedPosition.connect(lambda t: self.seek_audio(t, is_source=False))

        # Source Marker & Diarization (add_selection_as_marker_button changed to mark_full_audio_button)
        self.source_waveform_widget.selectionFinalized.connect(self.add_current_selection_as_marker) 
        self.mark_full_audio_button.clicked.connect(self.mark_full_source_audio_action)
        
        self.detect_speakers_button.clicked.connect(self.run_speaker_diarization_thread)
        self.apply_speaker_markers_button.clicked.connect(self.apply_selected_speaker_to_markers)
        self.remove_selected_source_markers_button.clicked.connect(self.remove_selected_source_markers_from_list)
        self.clear_source_markers_button.clicked.connect(self.clear_all_source_markers_action)
        
        self.swapped_audio_waveform_widget.selectionFinalized.connect(self.add_current_rir_selection_as_marker) 
        self.add_rir_marker_button.clicked.connect(self.add_current_rir_selection_as_marker) 
        self.remove_selected_rir_markers_button.clicked.connect(self.remove_selected_rir_markers_from_list)
        self.clear_rir_markers_button.clicked.connect(self.clear_all_rir_markers_action)
        self.use_estimated_rt60_checkbox.toggled.connect(self._update_rir_rt60_input_state)
        self.generate_auto_rir_markers_button.clicked.connect(self.run_auto_rir_generation_thread)
        self.auto_rir_segment_duration_edit.textChanged.connect(self._update_auto_rir_segment_duration)
        
        self.use_speech2rir_checkbox.toggled.connect(self._on_speech2rir_toggled)
        self.s2r_mix_slider.valueChanged.connect(lambda v: self.s2r_mix_value_label.setText(f"{v}%"))

        self.swap_voice_button.clicked.connect(self.initiate_voice_swap_pipeline)
        
        self.clean_target_voice_button.clicked.connect(self.run_target_voice_cleaning_thread)        

        self.final_process_button.clicked.connect(self.initiate_final_processing_pipeline)
        
        self.environment_combo.currentTextChanged.connect(self._on_environment_changed)

    def _on_environment_changed(self):
        current_environment = self.environment_combo.currentText()
        is_outside = (current_environment == "Outside")
        self.log_status(f"Environment preset changed to: {current_environment}")
        
        # Update default room dimensions based on preset
        if current_environment == "Living room":
            self.room_dim_edit.setText("6,4,2.8")
        elif current_environment == "Outside":
            # For "Outside", RIR simulation might use large, open parameters
            self.room_dim_edit.setText("100,100,20") # Example large dimensions

        # Determine if Speech2RIR features should be generally available for this environment
        # S2R_Generator must be available, and environment must not be "Outside"
        s2r_features_conditionally_available = (S2R_Generator is not None) and (not is_outside)

        self.use_speech2rir_checkbox.setEnabled(s2r_features_conditionally_available)
        
        if not s2r_features_conditionally_available:
            # If S2R features become unavailable (e.g., switched to "Outside", or S2R_Generator is None),
            # ensure the global S2R checkbox is unchecked.
            if self.use_speech2rir_checkbox.isChecked():
                self.use_speech2rir_checkbox.setChecked(False) # This will trigger _on_speech2rir_toggled
            
            self.use_speech2rir_checkbox.setToolTip(
                "Speech2RIR features are unavailable for the 'Outside' environment or S2R model components are not loaded."
            )
        else: # s2r_features_conditionally_available is True
             self.use_speech2rir_checkbox.setToolTip(
                "If checked, RIR will be estimated from the original video's audio and applied globally.\n"
                "Manual RIR markers below will be disabled."
            )
        
        self._on_speech2rir_toggled(self.use_speech2rir_checkbox.isChecked())

    def _on_speech2rir_toggled(self, checked):
        self.log_status(f"Speech2RIR mode toggled: {'Enabled' if checked else 'Disabled'}")
        is_outside = self.environment_combo.currentText() == "Outside"

        # Manual RIR group is enabled if S2R is NOT checked AND it's not "Outside"
        self.manual_rir_group.setEnabled(not checked and not is_outside)
        
        # S2R Mix slider is enabled if S2R IS checked AND it's not "Outside"
        self.s2r_mix_label.setEnabled(checked and not is_outside)
        self.s2r_mix_slider.setEnabled(checked and not is_outside)
        self.s2r_mix_value_label.setEnabled(checked and not is_outside)

        if checked:
            # Speech2RIR mode is ON
            self.estimated_rir_path = None # Clear any previously estimated RIR path
            if self.source_audio_full_path and S2R_Generator is not None and not is_outside:
                self.log_status("Speech2RIR enabled, source audio loaded. Triggering RIR estimation.")
                self.run_s2r_rir_estimation_thread()
            elif not self.source_audio_full_path:
                self.log_status("Speech2RIR enabled, but no source audio loaded. RIR will be estimated when audio is loaded.", is_error=False)
            elif S2R_Generator is None:
                self.log_status("Speech2RIR cannot be enabled: S2R_Generator component is missing.", is_error=True)
                self.use_speech2rir_checkbox.setChecked(False) # Force uncheck
                return 
            elif is_outside:
                self.log_status("Speech2RIR cannot be enabled for 'Outside' environment.", is_error=True)
                self.use_speech2rir_checkbox.setChecked(False) # Force uncheck
                return

            if self.swapped_audio_markers:
                self.log_status("Speech2RIR mode enabled, clearing existing manual RIR markers.")
                self.clear_all_rir_markers_action()
        else:
            # Speech2RIR mode is OFF - UI for manual RIR is handled by manual_rir_group.setEnabled above
            self.log_status("Speech2RIR mode disabled. Manual RIR marking is now active (if not 'Outside').")

    def _update_auto_rir_segment_duration(self, text):

        try:
            val = float(text)
            if 1.0 <= val <= 300.0: # Min 1s, Max 300s
                self.auto_rir_segment_duration_sec = val
        except ValueError:
            pass 

    def _update_rir_rt60_input_state(self, checked):
        """
        Enables/disables the manual RIR RT60 input based on the
        'use_estimated_rt60_checkbox' state.
        """
        if checked:
            self.rir_target_rt60_edit.setEnabled(False)
            self.rir_target_rt60_edit.setToolTip("RT60 will be taken from the estimated source RT60.")
            # Optionally, you could fill it with the estimated value if available
            # self.rir_target_rt60_edit.setText(self.rt60_display_edit.text() if self.rt60_display_edit.text() else "N/A")
        else:
            self.rir_target_rt60_edit.setEnabled(True)
            self.rir_target_rt60_edit.setToolTip("Manually enter the target RT60 in seconds for new RIR markers.")
    def log_status(self, message, is_error=False):

        timestamp = time.strftime("%H:%M:%S")
        prefix = "ERROR: " if is_error else "INFO: "
        self.status_box.append(f"[{timestamp}] {prefix}{message}")
        QApplication.processEvents()

    def select_output_dir(self):

        dir_path = QFileDialog.getExistingDirectory(self, "Select Output Directory", str(self.output_dir_path) if self.output_dir_path else str(Path.cwd()))
        if dir_path:
            self.output_dir_path = Path(dir_path)
            self.output_dir_label.setText(str(self.output_dir_path))
            self.log_status(f"Selected Output Directory: {self.output_dir_path}")
            try:
                self.output_dir_path.mkdir(parents=True, exist_ok=True)
                self.log_status(f"Ensured output directory exists: {self.output_dir_path}")
            except Exception as e:
                self.log_status(f"Error creating output directory {self.output_dir_path}: {e}", is_error=True)
                QMessageBox.critical(self, "Directory Error", f"Could not create or access output directory: {e}")
                self.output_dir_path = None 
                self.output_dir_label.setText("Error selecting directory!")

    def select_mp4_file(self):

        filepath, _ = QFileDialog.getOpenFileName(self, "Select Input MP4 File", "", "MP4 Files (*.mp4)")
        if filepath:
            self.input_mp4_path = Path(filepath)
            self.mp4_label.setText(self.input_mp4_path.name)
            self.log_status(f"Selected MP4: {filepath}")
            self._extract_and_load_audio()

    def _update_waveform_cursor_on_play(self, position_ms): 

        if self.player.source().toLocalFile() == self.source_audio_full_path and self.source_audio_duration_sec > 0:
            time_sec = position_ms / 1000.0
            self.source_waveform_widget.set_playback_cursor(time_sec)
        elif self.player.source().toLocalFile() == self.swapped_audio_full_path and self.swapped_audio_waveform_widget.duration_sec > 0:
            time_sec = position_ms / 1000.0
            self.swapped_audio_waveform_widget.set_playback_cursor(time_sec)

    def _on_playback_state_changed(self, state): 

        active_waveform = None
        duration_sec = 0
        if self.player.source().isValid() and self.player.source().toLocalFile() == self.source_audio_full_path:
            active_waveform = self.source_waveform_widget
            duration_sec = self.source_audio_duration_sec
        elif self.player.source().isValid() and self.player.source().toLocalFile() == self.swapped_audio_full_path:
            active_waveform = self.swapped_audio_waveform_widget
            duration_sec = self.swapped_audio_waveform_widget.duration_sec
            
        if active_waveform:
            if state == QMediaPlayer.PlaybackState.StoppedState:
                if self.player.duration() > 0 and self.player.position() >= self.player.duration() - 150: 
                    active_waveform.set_playback_cursor(0)

    def play_audio_segment(self, is_source=True):

        audio_path_to_play = self.source_audio_full_path if is_source else self.swapped_audio_full_path
        waveform_widget_to_use = self.source_waveform_widget if is_source else self.swapped_audio_waveform_widget
        
        if not audio_path_to_play:
            self.log_status(f"Audio path for {'source' if is_source else 'swapped'} not set.", is_error=True)
            return
        if not Path(audio_path_to_play).exists():
            self.log_status(f"Audio file not found: {audio_path_to_play}", is_error=True)
            return

        if self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState and \
           self.player.source().toLocalFile() == str(audio_path_to_play):
            self.pause_audio()
            return
        
        if self.player.playbackState() == QMediaPlayer.PlaybackState.PausedState and \
           self.player.source().toLocalFile() == str(audio_path_to_play):
            self.player.play()
            current_pos_s = self.player.position() / 1000.0
            if hasattr(self, '_segment_end_s') and self._segment_end_s is not None and self._segment_end_s > current_pos_s:
                if hasattr(self, '_play_segment_timer'): self._play_segment_timer.stop()
                remaining_duration_ms = int((self._segment_end_s - current_pos_s) * 1000)
                if remaining_duration_ms > 0:
                    self._play_segment_timer.start(remaining_duration_ms)
            self.log_status("Audio resumed.")
            return

        if self.player.playbackState() != QMediaPlayer.PlaybackState.StoppedState:
            self.player.stop()

        start_s, end_s = waveform_widget_to_use.get_current_selection()

        if start_s is None or end_s is None: 
            start_s = waveform_widget_to_use.playback_cursor_pos_sec
            if start_s >= waveform_widget_to_use.duration_sec - 0.05: 
                start_s = 0
            end_s = waveform_widget_to_use.duration_sec 
            self.log_status(f"Playing from cursor at {start_s:.2f}s to end.")
        else: 
            self.log_status(f"Playing selection from {start_s:.2f}s to {end_s:.2f}s.")

        self.player.setSource(QUrl.fromLocalFile(str(audio_path_to_play)))
        self.player.setPosition(int(start_s * 1000))

        if hasattr(self, '_play_segment_timer'):
            self._play_segment_timer.stop()
            self._play_segment_timer.deleteLater()

        self._play_segment_timer = QTimer(self)
        self._play_segment_timer.setSingleShot(True)
        self._play_segment_timer.timeout.connect(self.pause_audio) 

        duration_to_play_ms = int((end_s - start_s) * 1000)
        
        self._segment_end_s = end_s 
        if duration_to_play_ms > 50: 
            self._play_segment_timer.start(duration_to_play_ms)
            QTimer.singleShot(30, self.player.play) 
        else:
            self.log_status("Selected segment is too short to play or invalid.")
            self._segment_end_s = None 

    def pause_audio(self):

        if self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.player.pause()
            if hasattr(self, '_play_segment_timer'): self._play_segment_timer.stop()
            self.log_status("Audio paused.")

    def stop_audio(self):

        if self.player.playbackState() != QMediaPlayer.PlaybackState.StoppedState:
            self.player.stop() 

        if hasattr(self, '_play_segment_timer'):
            self._play_segment_timer.stop()
        self._segment_end_s = None 

        active_waveform = None
        if self.player.source().isValid(): 
            if self.player.source().toLocalFile() == self.source_audio_full_path:
                active_waveform = self.source_waveform_widget
            elif self.player.source().toLocalFile() == self.swapped_audio_full_path:
                active_waveform = self.swapped_audio_waveform_widget
        if active_waveform:
             active_waveform.set_playback_cursor(0) 
             active_waveform.show_playback_cursor = True 

        self.log_status("Audio stopped.")

    def select_wav_file(self):

        filepath, _ = QFileDialog.getOpenFileName(self, "Select Target Voice File", "", "Audio Files (*.wav *.mp3)")
        if filepath:
            p_filepath = Path(filepath)
            if p_filepath.suffix.lower() == ".mp3":
                self._handle_mp3_target_voice(p_filepath)
            else:
                self.target_voice_path = p_filepath
            self.wav_label.setText(self.target_voice_path.name)
            self.clean_target_voice_button.setEnabled(CLEARVOICE_AVAILABLE and True)
            self.log_status(f"Selected Target WAV: {filepath}")

    def _extract_and_load_audio(self):

        if not self.input_mp4_path: return
        if self.current_worker and self.current_worker.isRunning():
            QMessageBox.warning(self, "Busy", "A process (likely audio extraction) is already running.")
            return
        self.log_status("Starting audio extraction from video...")
        self.progress_bar.setRange(0, 100) 
        self.progress_bar.setValue(0)
        self.set_ui_enabled_for_processing(False)
        self.current_worker = WorkerThread(self._perform_audio_extraction_task, self.input_mp4_path)
        self.current_worker.progress.connect(self.handle_gui_progress_update) 
        self.current_worker.finished.connect(self._on_audio_extraction_finished)
        self.current_worker.start()

    def _handle_mp3_target_voice(self, mp3_path: Path):

        self.log_status(f"MP3 target voice selected: {mp3_path}. Converting to WAV...")
        try:
            audio = AudioSegment.from_mp3(mp3_path)
            wav_filename = f"{mp3_path.stem}_converted.wav"
            temp_wav_path = TMP_DIR / wav_filename
            audio.export(temp_wav_path, format="wav")
            self.target_voice_path = temp_wav_path
            self.log_status(f"MP3 converted to temporary WAV: {temp_wav_path}")
        except Exception as e:
            self.log_status(f"Error converting MP3 target voice: {e}", is_error=True)
            QMessageBox.critical(self, "MP3 Conversion Error", f"Could not convert MP3 {mp3_path.name} to WAV: {e}")
            self.target_voice_path = None

    def _perform_audio_extraction_task(self, input_mp4_path, progress_callback):

        progress_callback(10, "Opening video file...")
        video_clip = VideoFileClip(str(input_mp4_path))
        progress_callback(30, "Extracting audio data...")
        extracted_audio_path = TMP_DIR / f"{input_mp4_path.stem}_extracted_audio.wav"
        video_clip.audio.write_audiofile(str(extracted_audio_path), logger=None)
        video_clip.close()
        progress_callback(60, "Audio extracted. Loading waveform data...")
        y, sr = librosa.load(str(extracted_audio_path), sr=None, mono=True)
        duration_sec = len(y) / sr
        progress_callback(80, "Normalizing audio...")
        y_norm = y / np.max(np.abs(y)) if np.max(np.abs(y)) > 0 else y
        MAX_WAVEFORM_POINTS = 150000 
        y_display = y_norm
        if len(y_norm) > MAX_WAVEFORM_POINTS:
            progress_callback(90, "Downsampling audio for waveform display...")
            downsample_factor = int(np.ceil(len(y_norm) / MAX_WAVEFORM_POINTS))
            y_display = y_norm[::downsample_factor]
        else:
            progress_callback(90, "Preparing audio for display...")
        progress_callback(100, "Audio data ready.")
        return {"audio_path": extracted_audio_path, "y_display": y_display, "sr": sr, "duration_sec": duration_sec}


    def _on_audio_extraction_finished(self, result, message):

        self.set_ui_enabled_for_processing(True)
        if result:
            self.source_audio_full_path = result["audio_path"]
            self.source_audio_sr = result["sr"]
            self.source_audio_duration_sec = result["duration_sec"]
            self.source_waveform_widget.load_audio(result["y_display"], result["sr"], result["duration_sec"])
            self.log_status(f"Source audio loaded. Duration: {self.source_audio_duration_sec:.2f}s, SR: {self.source_audio_sr}Hz")
            self.clear_all_source_markers_action()
            is_outside = self.environment_combo.currentText() == "Outside"
            self.scene_cuts_sec = [] 
            self.use_scene_cuts_for_auto_rir_checkbox.setEnabled(False) # Will be re-enabled if scene cuts are detected
            self.generate_auto_rir_markers_button.setEnabled(
                S2R_Generator is not None and self.swapped_audio_full_path is not None and not self.use_speech2rir_checkbox.isChecked() and not is_outside)
            self.speaker_list_combo.clear()
            self.diarization_results = None
            self.swapped_audio_waveform_widget.load_audio(np.array([0.0]), 1, 0) 
            self.swapped_audio_waveform_widget.hide()
            self.swapped_audio_full_path = None
            self.clear_all_rir_markers_action()
            self.estimated_rir_path = None 
            # RIR estimation is now triggered by _on_speech2rir_toggled if conditions are met
            self._on_speech2rir_toggled(self.use_speech2rir_checkbox.isChecked())
        else:
            # Audio extraction failed
            self.log_status(f"Audio extraction failed: {message}", is_error=True)
            QMessageBox.critical(self, "Audio Extraction Error", f"Could not extract or load audio: {message}")
            self.source_audio_full_path = None
        self.current_worker = None 

    def seek_audio(self, time_sec, is_source=True):

        audio_path_to_seek = self.source_audio_full_path if is_source else self.swapped_audio_full_path
        waveform_widget_to_update = self.source_waveform_widget if is_source else self.swapped_audio_waveform_widget
        duration_to_check = self.source_audio_duration_sec if is_source else waveform_widget_to_update.duration_sec

        if audio_path_to_seek and 0 <= time_sec <= duration_to_check:
            current_player_source = self.player.source().toLocalFile() if self.player.source().isValid() else None
            
            if current_player_source != str(audio_path_to_seek):
                was_playing_different_source = self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState
                self.player.stop() 
                self.player.setSource(QUrl.fromLocalFile(str(audio_path_to_seek)))
            
                self.player.setPosition(int(time_sec * 1000))
                if was_playing_different_source: 
                    QTimer.singleShot(50, lambda: self.play_audio_segment(is_source=is_source))
            else: 
                self.player.setPosition(int(time_sec * 1000))
            waveform_widget_to_update.set_playback_cursor(time_sec)    
            
    def add_current_selection_as_marker(self):

        if not self.source_audio_full_path:
            QMessageBox.warning(self, "No Audio", "Please load an MP4 file first.")
            return
        start_s, end_s = self.source_waveform_widget.get_current_selection()
        if start_s is not None and end_s is not None: 
            self._add_source_marker_to_list(start_s, end_s, "Manual") 
            self.source_waveform_widget.clear_selection() 
        else:
            QMessageBox.information(self, "No Selection", "Please select a region on the waveform by dragging the mouse, then click this button.")

    def mark_full_source_audio_action(self):
        if not self.source_audio_full_path or self.source_audio_duration_sec <= 0:
            QMessageBox.warning(self, "No Audio", "Please load an MP4 file first.")
            return

        self.log_status("Clearing existing markers and marking full audio.")
        self.clear_all_source_markers_action() # Clear existing markers

        self._add_source_marker_to_list(0, self.source_audio_duration_sec, "Full Audio")
        self.source_waveform_widget.clear_selection() # Clear any visual selection
        self.log_status(f"Marked full audio: 0.00s - {self.source_audio_duration_sec:.2f}s")

    def _add_source_marker_to_list(self, start_s, end_s, source_text):

        for s, e, _ in self.source_time_markers:
            if abs(s - start_s) < 0.01 and abs(e - end_s) < 0.01:
                self.log_status(f"Marker {start_s:.2f}s - {end_s:.2f}s already exists.")
                return
        self.source_time_markers.append((start_s, end_s, source_text))
        self.source_time_markers.sort() 
        self._update_source_marker_display()
        self.log_status(f"Added marker: {start_s:.2f}s - {end_s:.2f}s ({source_text})")

    def _update_source_marker_display(self):

        self.source_marker_list_widget.clear()
        self.source_waveform_widget.clear_all_visual_markers() 
        for start_s, end_s, source_text in self.source_time_markers:
            item_text = f"{source_text}: {start_s:.2f}s - {end_s:.2f}s"
            self.source_marker_list_widget.addItem(QListWidgetItem(item_text))
            color = QColor(0, 255, 0, 90) if "Speaker" in source_text else QColor(255, 165, 0, 90) 
            self.source_waveform_widget.add_visual_marker(start_s, end_s, color=color)

    def remove_selected_source_markers_from_list(self):

        selected_items = self.source_marker_list_widget.selectedItems()
        if not selected_items:
            QMessageBox.information(self, "No Selection", "Please select markers from the list to remove.")
            return
        indices_to_remove = sorted([self.source_marker_list_widget.row(item) for item in selected_items], reverse=True)
        for index in indices_to_remove:
            removed_marker = self.source_time_markers.pop(index)
            self.log_status(f"Removed marker: {removed_marker[0]:.2f}s - {removed_marker[1]:.2f}s")
        self._update_source_marker_display()

    def clear_all_source_markers_action(self):

        self.source_time_markers.clear()
        self._update_source_marker_display()
        self.log_status("All time markers cleared.")

    def run_speaker_diarization_thread(self):

        if self.current_worker and self.current_worker.isRunning():
            QMessageBox.warning(self, "Busy", "A process is already running.")
            return
        if not self.source_audio_full_path:
            QMessageBox.warning(self, "No Audio", "Please load an MP4 and extract audio first.")
            return
        if not PYANNOTE_AVAILABLE:
            QMessageBox.critical(self, "Diarization Unavailable", "pyannote.audio library is not installed.")
            return
        self.hf_token = self.hf_token_edit.text().strip()
        if not self.hf_token or self.hf_token == HUGGING_FACE_TOKEN_PLACEHOLDER:
            QMessageBox.warning(self, "HuggingFace Token", "Please enter a valid HuggingFace User Access Token for speaker diarization.")
            self.hf_token_edit.setFocus()
            return
        self.log_status("Starting speaker diarization...")
        self.set_ui_enabled_for_processing(False) 
        self.progress_bar.setRange(0,0) 
        self.current_worker = WorkerThread(self._perform_diarization_task, self.source_audio_full_path, self.hf_token)
        self.current_worker.finished.connect(self._on_diarization_finished)
        self.current_worker.start()


    def run_rt60_estimation_thread(self):

        if self.current_worker and self.current_worker.isRunning():
            QMessageBox.warning(self, "Busy", "A process is already running.")
            return
        if not self.source_audio_full_path:
            QMessageBox.warning(self, "No Source Audio", "Please load an MP4 and extract audio first to estimate RT60.")
            return
        self.log_status("Starting RT60 estimation from source audio...")
        self.calculate_rt60_button.setEnabled(False)
        self.progress_bar.setRange(0,0) 
        self.current_worker = WorkerThread(self._perform_rt60_estimation_task, str(self.source_audio_full_path))
        self.current_worker.progress.connect(self.handle_gui_progress_update) 
        self.current_worker.finished.connect(self._on_rt60_estimation_finished)
        self.current_worker.start()

    def _perform_rt60_estimation_task(self, audio_path_str, progress_callback):

            try:
                if progress_callback:
                    progress_callback(5, "RT60: Loading audio...")
                full_audio, fs = librosa.load(audio_path_str, sr=None, mono=True)
                duration_sec = len(full_audio) / fs
                MAX_DURATION_FOR_RT60_SEC = 60.0 
                TARGET_SEGMENT_DURATION_SEC = 30.0 
                audio_to_process = full_audio
                
                # Determine the logging function based on progress_callback availability
                log_fn = progress_callback if progress_callback else lambda val, msg: print(f"INFO (RT60): {msg.replace('RT60: ', '')}")

                # If progress_callback is the main GUI one, we need to adapt its use or pass None
                # For calls from _perform_auto_rir_marking_task, it's better to pass None or a dummy.
                # The current structure in main_app2.py passes the main progress_callback, which is not ideal here.
                # For this diff, I'll assume the logic in main_app2.py is what's intended for now,
                # but this is a point for further refinement if progress updates are misbehaving.

                if duration_sec > MAX_DURATION_FOR_RT60_SEC:
                    log_fn(10, f"RT60: Audio is long ({duration_sec:.1f}s), selecting a segment...")
                    start_sample = int((duration_sec / 2 - TARGET_SEGMENT_DURATION_SEC / 2) * fs); end_sample = int(start_sample + TARGET_SEGMENT_DURATION_SEC * fs)
                    start_sample = max(0, start_sample)
                    end_sample = min(len(full_audio), end_sample)
                    if end_sample > start_sample + fs * 5 : 
                        audio_to_process = full_audio[start_sample:end_sample]
                        log_fn(12, f"RT60: Using a {len(audio_to_process)/fs:.1f}s segment from the middle for estimation.")
                    else: 
                        audio_to_process = full_audio[:int(MAX_DURATION_FOR_RT60_SEC * fs)]
                        log_fn(12, f"RT60: Using the first {len(audio_to_process)/fs:.1f}s for estimation.")
                else:
                    log_fn(10, f"RT60: Processing full audio ({duration_sec:.1f}s) for estimation.")

                log_fn(20, "RT60: Initializing estimator...")
                estimator = BlindRT60(fs=fs) 
                log_fn(30, "RT60: Estimating RT60 from segment...")
                rt60_value = estimator.estimate(audio_to_process, fs) 
            except Exception as e:
                print(f"RT60 estimation error: {e}")
                # Log the error if a proper logger/callback is available,
                # otherwise, the print statement is the main indicator.
                # The function will now return None if estimation fails.
                rt60_value = None
            
            if rt60_value is not None:
                log_fn(100, f"RT60: Estimation complete. Value: {rt60_value:.3f}s")
            else:
                log_fn(100, "RT60: Estimation failed or returned no value.")
            return rt60_value
        # except Exception as e: # Catch broader errors like file loading issues
        #     print(f"Overall RT60 estimation task error: {e}")
        #         raise Exception(f"RT60 estimation failed: {e}")

    def _on_rt60_estimation_finished(self, result_rt60, message):

        self.calculate_rt60_button.setEnabled(True)
        self.progress_bar.setRange(0,100) 
        self.progress_bar.setValue(100 if result_rt60 is not None else 0)
        if result_rt60 is not None:
            self.rt60_display_edit.setText(f"{result_rt60:.3f}")
            self.log_status(f"RT60 estimation successful: {result_rt60:.3f}s")
            QMessageBox.information(self, "RT60 Estimation Complete", f"Estimated RT60 from source audio: {result_rt60:.3f}s")
        else:
            self.rt60_display_edit.setText("Error")
            self.log_status(f"RT60 estimation failed: {message}", is_error=True)
            QMessageBox.critical(self, "RT60 Estimation Error", f"Could not estimate RT60: {message}")
        self.current_worker = None

    def _perform_diarization_task(self, audio_path, hf_token, progress_callback): 

        progress_callback(10, "Initializing diarization pipeline...")
        try:
            pipeline = PyannotePipeline.from_pretrained("pyannote/speaker-diarization-3.1", use_auth_token=hf_token)
            pipeline.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
            progress_callback(30, "Applying pipeline to audio...")
            diarization = pipeline(str(audio_path))
            rttm_file_path = TMP_DIR / "diarization_output.rttm"
            with open(rttm_file_path, "w") as rttm_f:
                diarization.write_rttm(rttm_f)
            progress_callback(70, "Parsing RTTM results...")
            all_speaker_segments = {} 
            for speech_turn, _, speaker_id in diarization.itertracks(yield_label=True):
                if speaker_id not in all_speaker_segments: all_speaker_segments[speaker_id] = []
                all_speaker_segments[speaker_id].append((speech_turn.start, speech_turn.end))
            progress_callback(100, "Diarization complete.")
            return all_speaker_segments 
        except Exception as e:
            print(f"Diarization error: {e}") 
            raise Exception(f"Diarization failed: {e}")

    def _on_diarization_finished(self, result, message):

        self.progress_bar.setRange(0,100) 
        self.progress_bar.setValue(100 if result else 0)
        self.set_ui_enabled_for_processing(True) 
        if result:
            self.diarization_results = result 
            self.speaker_list_combo.clear()
            if self.diarization_results:
                for speaker_id in sorted(self.diarization_results.keys()):
                    num_segments = len(self.diarization_results[speaker_id])
                    self.speaker_list_combo.addItem(f"{speaker_id} ({num_segments} segments)", speaker_id)
                self.log_status(f"Speaker diarization successful. Found {len(self.diarization_results)} speakers.")
                QMessageBox.information(self, "Diarization Complete", f"Found {len(self.diarization_results)} speakers. Select a speaker and apply markers.")
            else:
                self.log_status("Diarization complete, but no speakers found.", is_error=True)
                QMessageBox.information(self, "Diarization Complete", "No speakers were detected in the audio.")
        else:
            self.log_status(f"Speaker diarization failed: {message}", is_error=True)
            QMessageBox.critical(self, "Diarization Error", f"Speaker diarization failed: {message}")
        self.current_worker = None

    def apply_selected_speaker_to_markers(self):

        if not self.diarization_results:
            QMessageBox.warning(self, "No Diarization Data", "Please run speaker detection first.")
            return
        selected_speaker_id = self.speaker_list_combo.currentData() 
        if not selected_speaker_id:
            QMessageBox.warning(self, "No Speaker Selected", "Please select a speaker from the dropdown list.")
            return
        speaker_segments = self.diarization_results.get(selected_speaker_id, [])
        if not speaker_segments:
            self.log_status(f"No segments found for speaker {selected_speaker_id}.")
            return
        for start_s, end_s in speaker_segments:
            self._add_source_marker_to_list(start_s, end_s, f"Speaker: {selected_speaker_id}")
        self.log_status(f"Applied {len(speaker_segments)} markers for {selected_speaker_id}.")

    def add_current_rir_selection_as_marker(self):

        if not self.swapped_audio_full_path:
            QMessageBox.warning(self, "No Swapped Audio", "Please perform 'Swap Voice' first.")
            return
        start_s, end_s = self.swapped_audio_waveform_widget.get_current_selection()
        if start_s is not None and end_s is not None: 
            try:
                current_room_dim = [float(d.strip()) for d in self.room_dim_edit.text().split(',')]
                if len(current_room_dim) != 3 or not all(d > 0 for d in current_room_dim):
                    raise ValueError("Room dimensions must be three positive comma-separated numbers.")
            except ValueError as e:
                QMessageBox.critical(self, "Invalid Default Room Dimensions", f"Cannot add RIR marker. Fix default room dimensions in Global Configuration: {e}")
                return
            target_rt60_val = None
            if self.use_estimated_rt60_checkbox.isChecked():
                try:
                    estimated_rt60_str = self.rt60_display_edit.text()
                    if estimated_rt60_str and estimated_rt60_str != "N/A" and estimated_rt60_str != "Error":
                         target_rt60_val = float(estimated_rt60_str)
                except ValueError: pass 
                if target_rt60_val is None:
                     QMessageBox.warning(self, "Estimated RT60 Unavailable", "Could not use estimated RT60. Please calculate it first or uncheck 'Use Estimated Source RT60'.")
                     return
            else:
                try: target_rt60_val = float(self.rir_target_rt60_edit.text())
                except ValueError:
                    QMessageBox.warning(self, "Invalid RT60", "Please enter a valid number for Target RT60 for the RIR marker.")
                    self.rir_target_rt60_edit.setFocus(); return
            rir_params = {'rt60': target_rt60_val, 'room_dim': current_room_dim}
            self._add_rir_marker_to_list(start_s, end_s, rir_params)
            self.swapped_audio_waveform_widget.clear_selection() 
        else:
            QMessageBox.information(self, "No Selection", "Please select a region on the swapped audio waveform by dragging the mouse, then click this button.")


    def _add_rir_marker_to_list(self, start_s, end_s, rir_params):

        self.swapped_audio_markers.append((start_s, end_s, rir_params))
        self.swapped_audio_markers.sort()
        self._update_rir_marker_display()
        self.log_status(f"Added RIR marker: {start_s:.2f}s - {end_s:.2f}s, Params: {rir_params}")

    def _update_rir_marker_display(self):

        self.rir_marker_list_widget.clear()
        self.swapped_audio_waveform_widget.clear_all_visual_markers()
        for start_s, end_s, rir_params in self.swapped_audio_markers:
            if 'rir_path' in rir_params:
                #item_text = f"{start_s:.2f}s - {end_s:.2f}s (Auto Speech2RIR: {Path(rir_params['rir_path']).name})"
                rt60_val_str = f", Estimated RT60: {rir_params['estimated_rt60']:.3f}s" if rir_params.get('estimated_rt60') is not None else ""
                item_text = f"{start_s:.2f}s - {end_s:.2f}s (Auto Speech2RIR: {Path(rir_params['rir_path']).name}{rt60_val_str})"
                self.swapped_audio_waveform_widget.add_visual_marker(start_s, end_s, color=QColor(0, 200, 200, 90)) 
            else: 
                item_text = f"{start_s:.2f}s - {end_s:.2f}s (Sim: RT60 {rir_params.get('rt60', 'N/A')}, Dim: {rir_params.get('room_dim', 'N/A')})"
                self.swapped_audio_waveform_widget.add_visual_marker(start_s, end_s, color=QColor(100, 100, 255, 90)) 
            self.rir_marker_list_widget.addItem(QListWidgetItem(item_text))

    def remove_selected_rir_markers_from_list(self):

        selected_items = self.rir_marker_list_widget.selectedItems()
        if not selected_items:
            QMessageBox.information(self, "No Selection", "Please select RIR markers from the list to remove.")
            return
        indices_to_remove = sorted([self.rir_marker_list_widget.row(item) for item in selected_items], reverse=True)
        for index in indices_to_remove:
            removed_marker = self.swapped_audio_markers.pop(index)
            self.log_status(f"Removed RIR marker: {removed_marker[0]:.2f}s - {removed_marker[1]:.2f}s")
        self._update_rir_marker_display()

    def clear_all_rir_markers_action(self):

        self.swapped_audio_markers.clear()
        self._update_rir_marker_display()
        self.log_status("All RIR markers cleared.")

    def initiate_voice_swap_pipeline(self):

        if self.current_worker and self.current_worker.isRunning():
            QMessageBox.warning(self, "Busy", "A process is already running. Please wait.")
            return
        if not self.input_mp4_path:
            QMessageBox.warning(self, "Missing Input", "Please select an input MP4 file.")
            return
        if not self.target_voice_path:
            QMessageBox.warning(self, "Missing Input", "Please select a target voice WAV file.")
            return
        if not self.source_time_markers:
            QMessageBox.warning(self, "No Markers", "Please add time markers to indicate which audio segments to process.")
            return

        vc_params = {
            'diffusion_steps': self.diffusion_steps_slider.value(),
            'length_adjust': self.length_adjust_slider.value() / 100.0,
            'inference_cfg_rate': self.cfg_rate_slider.value() / 100.0,
            'f0_condition': self.f0_checkbox.isChecked(),
            'auto_f0_adjust': self.auto_f0_checkbox.isChecked(),
            'pitch_shift': self.pitch_shift_slider.value()
        }

        self.log_status("Starting voice swap process...")
        self.progress_bar.setValue(0)
        self.set_ui_enabled_for_processing(False)
        self.output_video_label.setText("Swapping voices...") 

        self.current_worker = WorkerThread(self._perform_voice_swap_task,
                                           str(self.source_audio_full_path), # Path to the *full* extracted source audio
                                           self.source_audio_sr,
                                           str(self.target_voice_path),
                                           vc_params,
                                           list(self.source_time_markers) # List of (start_s, end_s, text) tuples
                                          )
        self.current_worker.progress.connect(self.handle_gui_progress_update)
        self.current_worker.finished.connect(self.on_voice_swap_pipeline_finished)
        self.current_worker.start()

    def on_voice_swap_pipeline_finished(self, result_swapped_audio_path, message):

        self.set_ui_enabled_for_processing(True)
        if result_swapped_audio_path:
            self.swapped_audio_full_path = Path(result_swapped_audio_path)
            self.log_status(f"Voice swap successful! Swapped audio: {self.swapped_audio_full_path}")
            y_swap, sr_swap = librosa.load(self.swapped_audio_full_path, sr=None, mono=True)
            dur_swap = len(y_swap) / sr_swap
            y_swap_norm = y_swap / np.max(np.abs(y_swap)) if np.max(np.abs(y_swap)) > 0 else y_swap
            MAX_WAVEFORM_POINTS = 150000
            y_display_swap = y_swap_norm
            if len(y_swap_norm) > MAX_WAVEFORM_POINTS:
                downsample_factor = int(np.ceil(len(y_swap_norm) / MAX_WAVEFORM_POINTS))
                y_display_swap = y_swap_norm[::downsample_factor]
            self.swapped_audio_waveform_widget.load_audio(y_display_swap, sr_swap, dur_swap)
            self.swapped_audio_waveform_widget.show()
            is_outside = self.environment_combo.currentText() == "Outside"
            self.generate_auto_rir_markers_button.setEnabled(
                S2R_Generator is not None and self.swapped_audio_full_path is not None and not self.use_speech2rir_checkbox.isChecked() and not is_outside
            )
            self.clear_all_rir_markers_action() 
            QMessageBox.information(self, "Voice Swap Complete", f"Voice swapping finished.\nSwapped audio ready for RIR marking: {self.swapped_audio_full_path}")
            self.output_video_label.setText(f"Swapped audio ready: {self.swapped_audio_full_path.name}")
        else:
            self.log_status(f"Voice swap failed: {message}", is_error=True)
            self.output_video_label.setText("Voice swap failed.")
            QMessageBox.critical(self, "Voice Swap Error", f"An error occurred during voice swapping:\n{message}")
        self.current_worker = None
        self.unload_vc_models() 

    def initiate_final_processing_pipeline(self):

        if self.current_worker and self.current_worker.isRunning():
            QMessageBox.warning(self, "Busy", "A process is already running.")
            return
        if not self.input_mp4_path: 
            QMessageBox.warning(self, "Missing Input", "Original MP4 not found.")
            return
        if not self.swapped_audio_full_path:
            QMessageBox.warning(self, "Missing Swapped Audio", "Please perform 'Swap Voice' first.")
            return
        if not self.output_dir_path:
            QMessageBox.warning(self, "Missing Output Directory", "Please select an output directory first using the 'Select Output Directory' button.")
            self.output_dir_button.setFocus() 
            return
        use_s2r_mode = self.use_speech2rir_checkbox.isChecked()
        s2r_wet_mix_percentage = self.s2r_mix_slider.value() 
        if use_s2r_mode and (not self.estimated_rir_path or not self.estimated_rir_path.exists()):
            QMessageBox.warning(self, "S2R RIR Missing", "Speech2RIR mode is selected, but no estimated RIR found. Please ensure RIR estimation was run (e.g., by toggling the checkbox after loading source audio, or if it failed).")
            return
        if use_s2r_mode and S2R_Generator is None:
             QMessageBox.critical(self, "S2R Error", "Speech2RIR model components are not loaded. Cannot proceed in S2R mode.")
             return
        try:
            room_dim_list = [float(d.strip()) for d in self.room_dim_edit.text().split(',')]
            if len(room_dim_list) != 3 or not all(d > 0 for d in room_dim_list):
                raise ValueError("Room dimensions must be three positive comma-separated numbers.")
        except ValueError as e:
            QMessageBox.critical(self, "Invalid Default Room Dimensions", str(e))
            return
        self.log_status("Starting final processing (RIR application and video merge)...")
        self.progress_bar.setValue(0)
        self.set_ui_enabled_for_processing(False)
        self.output_video_label.setText("Finalizing video...")
        self.current_worker = WorkerThread(self._perform_final_mixdown_task,
                                           str(self.input_mp4_path), str(self.swapped_audio_full_path),
                                           self.output_dir_path, list(self.swapped_audio_markers), 
                                           use_s2r_mode=use_s2r_mode, s2r_wet_mix_percentage=s2r_wet_mix_percentage
                                          )
        self.current_worker.progress.connect(self.handle_gui_progress_update)
        self.current_worker.finished.connect(self.on_final_processing_pipeline_finished)
        self.current_worker.start()


    def handle_gui_progress_update(self, value, description):

        self.progress_bar.setValue(value)
        self.log_status(f"{description} ({value}%)")

    def on_final_processing_pipeline_finished(self, result_path, message):

        self.set_ui_enabled_for_processing(True)
        self.progress_bar.setValue(100 if result_path else 0)
        if result_path:
            self.log_status(f"Processing successful! Output: {result_path}")
            self.output_video_label.setText(str(result_path))
            QMessageBox.information(self, "Processing Complete", f"Video processing finished successfully.\nOutput: {result_path}")
        else:
            self.log_status(f"Final processing failed: {message}", is_error=True)
            self.output_video_label.setText("Processing failed.")
            QMessageBox.critical(self, "Processing Error", f"An error occurred during processing:\n{message}")
        self.current_worker = None

    def clear_cuda_cache_and_gc(self):

        self.log_status("Clearing CUDA cache and running garbage collection...")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        self.log_status("CUDA cache cleared and GC run.")

    def unload_vc_models(self):

        global VOICE_MODELS_CACHE
        if VOICE_MODELS_CACHE is not None:
            self.log_status("Unloading Voice Conversion models from memory...")
            for model_dict_key in ['model', 'model_f0']:
                if model_dict_key in VOICE_MODELS_CACHE and VOICE_MODELS_CACHE[model_dict_key] is not None:
                    actual_model_dict = VOICE_MODELS_CACHE[model_dict_key]
                    if isinstance(actual_model_dict, dict):
                        for key_inner in list(actual_model_dict.keys()): 
                            module = actual_model_dict[key_inner]
                            if hasattr(module, 'to') and callable(module.to) and hasattr(module, 'device') and module.device.type == 'cuda':
                                try: module.to('cpu')
                                except Exception as e: self.log_status(f"Could not move module {model_dict_key}.{key_inner} to CPU: {e}", is_error=True)
                            del actual_model_dict[key_inner] 
            direct_model_keys = ['campplus_model', 'bigvgan_model', 'bigvgan_44k_model', 'whisper_model', 'rmvpe']
            for key in direct_model_keys:
                if key in VOICE_MODELS_CACHE and VOICE_MODELS_CACHE[key] is not None:
                    module = VOICE_MODELS_CACHE[key]
                    if hasattr(module, 'to') and callable(module.to) and hasattr(module, 'device') and module.device.type == 'cuda':
                        try: module.to('cpu')
                        except Exception as e: self.log_status(f"Could not move model {key} to CPU: {e}", is_error=True)
            VOICE_MODELS_CACHE.clear(); VOICE_MODELS_CACHE = None
            self.clear_cuda_cache_and_gc()
            self.log_status("Voice Conversion models unloaded.")
        else:
            self.log_status("Voice Conversion models already unloaded or not loaded.", is_error=False)

    def load_clearvoice_model(self, progress_callback):
        global CLEARVOICE_MODEL_CACHE
        if CLEARVOICE_MODEL_CACHE is not None:
            progress_callback(100, "ClearVoice SE model already loaded.")
            return True
        if not CLEARVOICE_AVAILABLE:
            self.log_status("ClearVoice library not available. Cannot load SE model.", is_error=True)
            progress_callback(100, "ClearVoice Load Failed (Not Available).")
            return False

        progress_callback(10, f"Loading ClearVoice SE model: {self.clearvoice_se_model_name}...")
        try:
            # Device selection for ClearVoice can be handled internally by the library
            # or you might need to pass a device string if its API supports it.
            # For now, assume it handles it or defaults to CUDA if available.
            cv_instance = ClearVoice(task='speech_enhancement', model_names=[self.clearvoice_se_model_name])
            CLEARVOICE_MODEL_CACHE = {'model': cv_instance, 'model_name': self.clearvoice_se_model_name}
            progress_callback(100, "ClearVoice SE model loaded successfully.")
            self.log_status(f"ClearVoice SE model '{self.clearvoice_se_model_name}' loaded.")
            return True
        except Exception as e:
            import traceback
            self.log_status(f"Error loading ClearVoice SE model: {e}\n{traceback.format_exc()}", is_error=True)
            CLEARVOICE_MODEL_CACHE = None
            progress_callback(100, "ClearVoice SE Load Error.")
            return False

    def unload_clearvoice_model(self):
        global CLEARVOICE_MODEL_CACHE
        if CLEARVOICE_MODEL_CACHE is not None:
            self.log_status(f"Unloading ClearVoice SE model '{CLEARVOICE_MODEL_CACHE.get('model_name', '')}' from memory...")
            # ClearVoice model instances might not have a .to('cpu') method or explicit GPU management
            # Their cleanup is usually by deleting the instance and relying on Python's GC.
            try:
                del CLEARVOICE_MODEL_CACHE['model'] # Delete the model instance
            except KeyError:
                pass # Should not happen if cache was not None
            except Exception as e:
                self.log_status(f"Error during ClearVoice model deletion: {e}", is_error=True)

            CLEARVOICE_MODEL_CACHE.clear()
            CLEARVOICE_MODEL_CACHE = None
            # ClearVoice might use CUDA if available, so a cache clear can be beneficial
            self.clear_cuda_cache_and_gc()
            self.log_status("ClearVoice SE model unloaded.")
        else:
            self.log_status("ClearVoice SE model already unloaded or not loaded.", is_error=False)

    def _perform_voice_swap_task(self, 
                                 source_audio_full_path_str, # Path to the complete original extracted audio
                                 source_audio_sr,
                                 target_voice_path_str, vc_params,
                                 source_time_segments_for_vc, progress_callback):
        global VOICE_MODELS_CACHE
        global CLEARVOICE_MODEL_CACHE
        
        # For Whisper features of target (S_ori)
        # temp_target_for_whisper_tensor = torch.tensor(target_ref_audio_orig).unsqueeze(0).float() # Device later
        # For mel spectrogram of target (mel2)
        # temp_target_for_mel_tensor = torch.tensor(target_ref_audio_orig).unsqueeze(0).float() # Device later
    
        progress_callback(0, "Initializing voice swap (model loading if needed)...")
        f0_selected = vc_params['f0_condition']
        
        # Load models if not cached or if f0_condition changed
        if VOICE_MODELS_CACHE is None or VOICE_MODELS_CACHE.get('f0_condition_state') != f0_selected:
            if VOICE_MODELS_CACHE is not None:
                self.log_status("F0 condition changed, unloading previous VC models...")
                self.unload_vc_models()
            self.log_status("Loading new VC models...")
            # Scale model loading progress to be 0-10% of this task
            VOICE_MODELS_CACHE = setup_models_vp2(f0_selected, 
                                                  progress_callback=lambda v, d: progress_callback(int(v * 0.10), f"Model Load: {d}"))
        else:
            progress_callback(10, "VC Models already loaded.") # Skip model loading progress if cached

        if torch.cuda.is_available(): # Add cache clearing after model load
            torch.cuda.empty_cache()
        gc.collect()

        # Target audio processing is handled inside voice_conversion_vp2
        sr_vc_models = VOICE_MODELS_CACHE['sr'] # Still need this for silent segment creation

        # Load ClearVoice model if echo reduction is enabled
        reduce_echo_enabled = self.reduce_source_echo_checkbox.isChecked()
        rt60_threshold_for_se = 0.0
        if reduce_echo_enabled:
            try:
                rt60_threshold_for_se = float(self.source_echo_rt60_threshold_edit.text())
                if not self.load_clearvoice_model(lambda v, d: progress_callback(12 + int(v * 0.03), f"SE Model Load: {d}")) : # 12-15% for SE model load
                    self.log_status("Failed to load ClearVoice SE model. Echo reduction will be skipped.", is_error=True)
                    reduce_echo_enabled = False # Disable if model load fails
            except ValueError:
                self.log_status(f"Invalid RT60 threshold: {self.source_echo_rt60_threshold_edit.text()}. Echo reduction skipped.", is_error=True)
                reduce_echo_enabled = False

        current_sr_vc = VOICE_MODELS_CACHE['sr']
        total_user_segments = len(source_time_segments_for_vc)
        processed_vc_segment_audio_paths = []
        
        # Overall progress: Model loading (0-10%) done above.
        # Optional SE model loading (another 5% if enabled, so up to 15%)
        # Processing per segment: remaining span up to 85%
        # Final merging: 85% - 100% (15% span)
        progress_after_model_loads = 10
        if reduce_echo_enabled and CLEARVOICE_MODEL_CACHE is not None: # Check if SE model actually loaded
            progress_after_model_loads = 15

        segment_processing_total_span_pc = 85.0 - progress_after_model_loads

        for i, (user_segment_start_s, user_segment_end_s, _) in enumerate(source_time_segments_for_vc):
            # --- Calculate true duration of this user segment and samples for final length matching ---
            true_user_segment_duration_s = user_segment_end_s - user_segment_start_s
            if true_user_segment_duration_s <= 0.01: # Effectively empty user segment
                processed_vc_segment_audio_paths.append(None)
                # Ensure progress moves for this empty segment
                base_progress_empty_seg = progress_after_model_loads + (i / total_user_segments) * segment_processing_total_span_pc
                span_empty_seg = (1.0 / total_user_segments) * segment_processing_total_span_pc
                progress_callback(int(base_progress_empty_seg + span_empty_seg), f"User Segment {i+1}: Was empty or too short.")
                continue
            original_total_user_segment_duration_samples_at_vc_sr = int(true_user_segment_duration_s * sr_vc_models)

            # --- Sub-chunking for this user segment ---
            max_sub_chunk_len_ms = 25000  # 25 seconds
            num_sub_chunks = int(np.ceil(true_user_segment_duration_s * 1000 / max_sub_chunk_len_ms))
            if num_sub_chunks == 0 and true_user_segment_duration_s > 0.01: num_sub_chunks = 1

            processed_sub_chunks_data_for_this_user_segment = []
            
            # Base progress for this user segment's overall processing (SE + VC for all its sub-chunks)
            base_progress_for_this_user_segment_group = progress_after_model_loads + (i / total_user_segments) * segment_processing_total_span_pc
            # Total span allocated for this user segment (all its sub-chunks' SE and VC)
            total_span_for_this_user_segment_group = (1.0 / total_user_segments) * segment_processing_total_span_pc

            progress_callback(int(base_progress_for_this_user_segment_group),
                              f"User Segment {i+1}/{total_user_segments} ({user_segment_start_s:.2f}s - {user_segment_end_s:.2f}s): Preparing...")

            for k in range(num_sub_chunks):
                # Calculate offset and duration for this sub-chunk relative to the *original full source audio*
                current_sub_chunk_original_start_s_in_source = user_segment_start_s + k * (max_sub_chunk_len_ms / 1000.0)
                current_sub_chunk_duration_s = min(max_sub_chunk_len_ms / 1000.0, 
                                                   (user_segment_start_s + true_user_segment_duration_s) - current_sub_chunk_original_start_s_in_source)

                if current_sub_chunk_duration_s <= 0.01: continue

                # --- Progress calculation for this sub-chunk ---
                # Base progress for this sub-chunk within the user segment's group span
                base_progress_for_sub_chunk_processing = base_progress_for_this_user_segment_group + \
                                                         (k / num_sub_chunks) * total_span_for_this_user_segment_group
                # Total span allocated for this sub-chunk (SE + VC)
                total_span_for_this_sub_chunk = (1.0 / num_sub_chunks) * total_span_for_this_user_segment_group

                # Define sub-spans for SE and VC within this sub-chunk's total span
                span_for_sub_chunk_se_rt60 = total_span_for_this_sub_chunk * 0.05 # 5% for RT60 of sub-chunk
                span_for_sub_chunk_se_proc = total_span_for_this_sub_chunk * 0.15 # 15% for SE of sub-chunk
                span_for_sub_chunk_vc_op = total_span_for_this_sub_chunk * 0.80   # 80% for VC of sub-chunk
                
                current_progress_within_sub_chunk = base_progress_for_sub_chunk_processing

                # 1. Extract this specific sub-chunk from the *original full source audio file*
                temp_sub_chunk_raw_path = TMP_DIR / f"user_segment_{i}_subchunk_{k}_raw_extract.wav"
                try:
                    y_sub_chunk_raw, sr_sub_chunk_raw = librosa.load(
                        source_audio_full_path_str, 
                        sr=None, # Load at its original SR
                        offset=current_sub_chunk_original_start_s_in_source, 
                        duration=current_sub_chunk_duration_s
                    )
                    sf.write(str(temp_sub_chunk_raw_path), y_sub_chunk_raw, sr_sub_chunk_raw)
                except Exception as e_extract_sub:
                    self.log_status(f"Error extracting sub-chunk {k+1} for user segment {i+1}: {e_extract_sub}", is_error=True)
                    # Create a silent sub-chunk of the correct duration at VC SR
                    silent_sub_data = np.zeros(int(current_sub_chunk_duration_s * sr_vc_models), dtype=np.float32)
                    processed_sub_chunks_data_for_this_user_segment.append(silent_sub_data)
                    progress_callback(int(current_progress_within_sub_chunk + total_span_for_this_sub_chunk), f"SubChunk {k+1} Error, using silence.")
                    if temp_sub_chunk_raw_path.exists(): temp_sub_chunk_raw_path.unlink(missing_ok=True)
                    continue # Move to next sub-chunk
                
                path_for_next_step = temp_sub_chunk_raw_path

                # 2. Optional Speech Enhancement on this sub-chunk
                if reduce_echo_enabled and CLEARVOICE_MODEL_CACHE is not None:
                    try:
                        rt60_est_progress_val_sub = 0
                        def rt60_sub_progress_adapter(val, desc):
                            nonlocal rt60_est_progress_val_sub
                            rt60_est_progress_val_sub = val
                            actual_gui_progress = int(current_progress_within_sub_chunk + (val/100.0) * span_for_sub_chunk_se_rt60)
                            progress_callback(actual_gui_progress, f"UserSeg {i+1} Sub {k+1} RT60Est: {desc}")
                        
                        estimated_sub_chunk_rt60 = self._perform_rt60_estimation_task(str(path_for_next_step), progress_callback=rt60_sub_progress_adapter)
                        current_progress_within_sub_chunk += span_for_sub_chunk_se_rt60

                        if estimated_sub_chunk_rt60 > rt60_threshold_for_se:
                            self.log_status(f"Sub-chunk {k+1} (Seg {i+1}) RT60 ({estimated_sub_chunk_rt60:.2f}s) > threshold. Applying SE.")
                            cleaned_sub_chunk_path_temp = TMP_DIR / f"user_segment_{i}_subchunk_{k}_cleaned.wav"
                            
                            def se_sub_progress_adapter(val, desc):
                                actual_gui_progress = int(current_progress_within_sub_chunk + (val/100.0) * span_for_sub_chunk_se_proc)
                                progress_callback(actual_gui_progress, f"UserSeg {i+1} Sub {k+1} SE: {desc}")

                            self._apply_speech_enhancement_to_segment(str(path_for_next_step), str(cleaned_sub_chunk_path_temp), progress_callback=se_sub_progress_adapter)
                            if path_for_next_step.exists() and path_for_next_step != cleaned_sub_chunk_path_temp : path_for_next_step.unlink(missing_ok=True) # Clean raw if SE created new
                            path_for_next_step = cleaned_sub_chunk_path_temp
                        current_progress_within_sub_chunk += span_for_sub_chunk_se_proc
                    except Exception as e_se_sub:
                        self.log_status(f"Error during SE for sub-chunk {k+1} (Seg {i+1}): {e_se_sub}", is_error=True)
                        current_progress_within_sub_chunk += span_for_sub_chunk_se_rt60 * (rt60_est_progress_val_sub < 100)
                        current_progress_within_sub_chunk += span_for_sub_chunk_se_proc # Add SE span as it was skipped/failed
                    
                # 3. Voice Conversion on the (potentially cleaned) sub-chunk
                def sub_chunk_vc_progress_adapter(sub_val_vc, sub_desc_vc):
                    actual_progress_for_gui = int(current_progress_within_sub_chunk + (sub_val_vc / 100.0) * span_for_sub_chunk_vc_op)
                    progress_callback(actual_progress_for_gui, f"UserSeg {i+1}, SubChunk {k+1}/{num_sub_chunks} - {sub_desc_vc}")

                try:
                    vc_sr_output, vc_audio_data_for_sub_chunk = voice_conversion_vp2(
                        source_path=str(path_for_next_step), 
                        target_path=target_voice_path_str, # Pass the target voice path
                        models=VOICE_MODELS_CACHE,
                        progress_callback=sub_chunk_vc_progress_adapter,
                        **vc_params
                    )
                except Exception as e_vc_sub:
                    self.log_status(f"Error during VC for sub-chunk {k+1} (Seg {i+1}): {e_vc_sub}", is_error=True)
                    # Fallback: load the (possibly SE'd) sub-chunk and resample to VC SR
                    y_fallback, sr_fallback = librosa.load(str(path_for_next_step), sr=None)
                    if sr_fallback != sr_vc_models: y_fallback = librosa.resample(y_fallback, orig_sr=sr_fallback, target_sr=sr_vc_models)
                    vc_audio_data_for_sub_chunk = y_fallback
                    vc_sr_output = sr_vc_models
                
                processed_sub_chunks_data_for_this_user_segment.append(vc_audio_data_for_sub_chunk)
                
                # Cleanup the file that was input to VC
                if path_for_next_step.exists(): path_for_next_step.unlink(missing_ok=True)
                # Ensure raw extract is cleaned if it wasn't the direct input to VC (i.e., if SE happened)
                if temp_sub_chunk_raw_path.exists() and temp_sub_chunk_raw_path != path_for_next_step:
                     temp_sub_chunk_raw_path.unlink(missing_ok=True)

            # Concatenate processed sub-chunks for this user segment
            if processed_sub_chunks_data_for_this_user_segment:
                full_processed_user_segment_data_np = np.concatenate(processed_sub_chunks_data_for_this_user_segment)
            else: 
                self.log_status(f"Warning: No sub-chunks processed for User Segment {i+1}. Using silence.", is_error=True)
                full_processed_user_segment_data_np = np.zeros(original_total_user_segment_duration_samples_at_vc_sr, dtype=np.float32)

            # Length match the *entire* processed user segment to its original duration (at VC SR)
            current_len_samples = len(full_processed_user_segment_data_np)
            if current_len_samples < original_total_user_segment_duration_samples_at_vc_sr:
                padding = np.zeros(original_total_user_segment_duration_samples_at_vc_sr - current_len_samples, dtype=full_processed_user_segment_data_np.dtype)
                full_processed_user_segment_data_np = np.concatenate((full_processed_user_segment_data_np, padding))
            elif current_len_samples > original_total_user_segment_duration_samples_at_vc_sr:
                full_processed_user_segment_data_np = full_processed_user_segment_data_np[:original_total_user_segment_duration_samples_at_vc_sr]

            final_path_for_this_user_segment = TMP_DIR / f"segment_{i}_vc_processed_final.wav"
            sf.write(str(final_path_for_this_user_segment), full_processed_user_segment_data_np, sr_vc_models)
            processed_vc_segment_audio_paths.append(final_path_for_this_user_segment)
            
            progress_callback(int(base_progress_for_this_user_segment_group + total_span_for_this_user_segment_group),
                            f"User Segment {i+1} voice conversion complete.")

        # --- Merging processed segments back into the full audio timeline ---
        # This part uses pydub for stitching, which might load segments into memory.
        progress_callback(85, "All segments voice-converted. Merging into full swapped audio track...")
    
        output_segments_pydub = []
        last_original_audio_end_time_ms = 0
    
        for i, (start_s, end_s, _) in enumerate(source_time_segments_for_vc): # Iterate using original segment markers
            start_ms = int(start_s * 1000)
            end_ms = int(end_s * 1000)
   
            # Add original audio part if there's a gap before this processed segment
            if start_ms > last_original_audio_end_time_ms:
                # Extract interlude directly from full source file
                y_interlude, sr_interlude = librosa.load(source_audio_full_path_str, sr=source_audio_sr, offset=last_original_audio_end_time_ms/1000.0, duration=(start_ms - last_original_audio_end_time_ms)/1000.0)
                interlude_path_temp = TMP_DIR / f"interlude_before_seg_{i}.wav"; sf.write(str(interlude_path_temp), y_interlude, sr_interlude)
                original_interlude_pydub = AudioSegment.from_wav(interlude_path_temp); interlude_path_temp.unlink(missing_ok=True)
                output_segments_pydub.append(original_interlude_pydub)
    
            # Add the processed (voice-swapped) segment
            processed_segment_path_for_merge = processed_vc_segment_audio_paths[i]
            if processed_segment_path_for_merge is not None and Path(processed_segment_path_for_merge).exists():
                try:
                    swapped_segment_pydub = AudioSegment.from_wav(processed_segment_path_for_merge)
                    output_segments_pydub.append(swapped_segment_pydub)
                except Exception as e_load_swap:
                    self.log_status(f"Error loading processed segment {processed_segment_path_for_merge} for merge: {e_load_swap}. Skipping.", is_error=True)
            elif processed_segment_path_for_merge is None: # Was an empty segment from start
                pass # Do nothing, effectively an empty segment was processed as empty
            else: # Path was string but file didn't exist (e.g., error during its VC)
                 self.log_status(f"Warning: Processed segment path {processed_segment_path_for_merge} for user segment {i+1} not found or invalid. Skipping in merge.", is_error=True)

            last_original_audio_end_time_ms = end_ms

        source_full_duration_ms = int(librosa.get_duration(path=source_audio_full_path_str) * 1000)        
        # Add any remaining original audio from the end of the last processed segment to the end of the full audio
        if last_original_audio_end_time_ms < source_full_duration_ms:
            y_tail, sr_tail = librosa.load(source_audio_full_path_str, sr=source_audio_sr, offset=last_original_audio_end_time_ms/1000.0)
            tail_path_temp = TMP_DIR / "final_tail.wav"; sf.write(str(tail_path_temp), y_tail, sr_tail)
            remaining_original_tail_pydub = AudioSegment.from_wav(tail_path_temp); tail_path_temp.unlink(missing_ok=True)
            output_segments_pydub.append(remaining_original_tail_pydub)
    
        if output_segments_pydub:
            # Use AudioSegment.empty() as the initial value for sum if the list might be empty
            final_swapped_audio_pydub = sum(output_segments_pydub, AudioSegment.empty()) 
        else: 
            # Fallback to using the original full source audio if no valid segments were processed or source_time_segments_for_vc was empty
            self.log_status("Warning: No voice-swapped segments were produced or no segments marked. Resulting audio is the original source audio.", is_error=True)
            shutil.copy(source_audio_full_path_str, TMP_DIR / f"{Path(source_audio_full_path_str).stem}_swapped.wav")
            final_swapped_audio_file_path = TMP_DIR / f"{Path(source_audio_full_path_str).stem}_swapped.wav"
            progress_callback(100, "Voice swap resulted in original audio (no segments processed).")
            return str(final_swapped_audio_file_path)
    
        final_swapped_audio_file_path = TMP_DIR / f"{Path(source_audio_full_path_str).stem}_swapped.wav"
        self.log_status("Warning: No valid voice-swapped segments were produced. Resulting audio is the original source audio.", is_error=True)

    
        final_swapped_audio_pydub = final_swapped_audio_pydub.set_frame_rate(source_audio_sr) 
        final_swapped_audio_pydub.export(str(final_swapped_audio_file_path), format="wav")
        
        progress_callback(100, "Voice swap merging complete.")
        return str(final_swapped_audio_file_path)
        # Unload ClearVoice model if it was loaded
        if reduce_echo_enabled: # Check original intent, not just if cache is not None
            self.unload_clearvoice_model()

    def _perform_final_mixdown_task(self, original_mp4_path_str, swapped_audio_path_str,
                                    output_directory_path_obj, rir_markers,
                                    use_s2r_mode, s2r_wet_mix_percentage, progress_callback):

        original_mp4_path = Path(original_mp4_path_str)
        swapped_audio_path = Path(swapped_audio_path_str) 

        progress_callback(0, "Initializing final mixdown...")
        final_audio_for_video_path = None

        # Get SR and duration of the full swapped audio without loading it all with pydub
        try:
            swapped_audio_info = sf.info(str(swapped_audio_path))
            swapped_audio_sr = swapped_audio_info.samplerate
            swapped_audio_duration_ms = int(swapped_audio_info.duration * 1000)
        except Exception as e:
            raise Exception(f"Failed to get info for swapped audio {swapped_audio_path}: {e}")

        estimated_s2r_rir_waveform_data = None # Initialize
        estimated_s2r_rir_sr = None # Initialize

        if use_s2r_mode:
            if self.estimated_rir_path and self.estimated_rir_path.exists():
                estimated_s2r_rir_waveform_data, estimated_s2r_rir_sr = librosa.load(str(self.estimated_rir_path), sr=None, mono=True)
                self.log_status(f"Loaded estimated RIR for application. SR: {estimated_s2r_rir_sr}")
                if estimated_s2r_rir_sr != swapped_audio_sr:
                    self.log_status(f"Warning: Estimated RIR SR ({estimated_s2r_rir_sr}) differs from swapped audio SR ({swapped_audio_sr}). Pedalboard will resample RIR.")
            else: 
                error_msg = "Speech2RIR mode selected, but no estimated RIR found. Please ensure RIR estimation was run and successful."
                self.log_status(error_msg, is_error=True)
                progress_callback(100, "RIR processing failed.")
                raise Exception(error_msg)
        
        if use_s2r_mode and estimated_s2r_rir_waveform_data is not None:
            progress_callback(10, "Applying global Speech2RIR estimated RIR...")
            temp_swapped_for_s2r_path = TMP_DIR / "temp_swapped_for_s2r_rir.wav"
            reverbed_audio_path_s2r = TMP_DIR / "final_audio_with_s2r_rir.wav"
            final_audio_for_video_path = TMP_DIR / "final_audio_mixed_s2r.wav" 
            self.apply_reverb_with_rir_waveform_and_mix(
                str(swapped_audio_path), str(reverbed_audio_path_s2r), # Pass swapped_audio_path directly
                str(final_audio_for_video_path), 
                target_sr=swapped_audio_sr,
                rir_waveform=estimated_s2r_rir_waveform_data, rir_sr=estimated_s2r_rir_sr,
                wet_mix_percentage=s2r_wet_mix_percentage, 
                progress_callback=lambda v,d: progress_callback(10 + int(v*0.7), d) 
            )
            progress_callback(80, "Global Speech2RIR RIR application complete.")

        elif rir_markers: 
            progress_callback(10, "Applying RIRs based on markers...")
            # Stitch using numpy arrays for better memory efficiency than pydub sum
            final_output_samples_list = []
            last_rir_processed_end_time_ms = 0
            total_rir_segments = len(rir_markers)
            for i, (start_s, end_s, rir_params) in enumerate(rir_markers):
                segment_progress_percentage = (70 / total_rir_segments) if total_rir_segments > 0 else 70
                segment_progress_base = 10 + int(segment_progress_percentage * i)
                progress_callback(segment_progress_base, f"Applying RIR to segment {i+1}/{total_rir_segments}")
                start_ms = int(start_s * 1000); end_ms = int(end_s * 1000)
                if start_ms > last_rir_processed_end_time_ms:
                    # Extract interlude directly from swapped_audio_path
                    y_interlude, _ = librosa.load(str(swapped_audio_path), sr=swapped_audio_sr, 
                                                  offset=last_rir_processed_end_time_ms/1000.0, 
                                                  duration=(start_ms - last_rir_processed_end_time_ms)/1000.0)
                    final_output_samples_list.append(y_interlude)

                # Extract segment to reverb directly from swapped_audio_path
                segment_to_reverb_path = TMP_DIR / f"marker_segment_{i}_input.wav"
                y_segment_to_reverb, _ = librosa.load(str(swapped_audio_path), sr=swapped_audio_sr, offset=start_s, duration=(end_s-start_s))
                sf.write(str(segment_to_reverb_path), y_segment_to_reverb, swapped_audio_sr)
                reverbed_segment_output_path = TMP_DIR / f"marker_segment_{i}_output.wav"
                if 'rir_path' in rir_params: 
                    specific_rir_path = Path(rir_params['rir_path'])
                    if specific_rir_path.exists():
                        rir_waveform_data, rir_sr_data = librosa.load(str(specific_rir_path), sr=None, mono=True)
                        self.apply_specific_rir_to_segment(
                            str(segment_to_reverb_path), str(reverbed_segment_output_path),
                            target_sr=swapped_audio_sr, rir_waveform=rir_waveform_data, rir_sr=rir_sr_data,
                            progress_callback=lambda v,d: progress_callback(int(segment_progress_base + (v/100.0 * segment_progress_percentage * 0.9)),d))
                    else:
                        self.log_status(f"Warning: RIR file {specific_rir_path} not found for marker {i+1}. Using original segment.", is_error=True)
                        shutil.copy(str(segment_to_reverb_path), str(reverbed_segment_output_path))
                elif 'rt60' in rir_params and 'room_dim' in rir_params: 
                    apply_reverb_to_audio_segment( 
                        str(segment_to_reverb_path), str(reverbed_segment_output_path),
                        target_sr=swapped_audio_sr, room_dim_list=rir_params.get('room_dim'),
                        rt60_target=rir_params.get('rt60'),
                        progress_callback=lambda v,d: progress_callback(int(segment_progress_base + (v/100.0 * segment_progress_percentage * 0.9)),d))
                else: 
                    self.log_status(f"Warning: Unknown RIR params for marker {i+1}. Using original segment.", is_error=True)
                    shutil.copy(str(segment_to_reverb_path), str(reverbed_segment_output_path))
                y_reverbed_segment, _ = librosa.load(str(reverbed_segment_output_path), sr=swapped_audio_sr)
                final_output_samples_list.append(y_reverbed_segment)
                last_rir_processed_end_time_ms = end_ms
            if last_rir_processed_end_time_ms < swapped_audio_duration_ms:
                y_tail, _ = librosa.load(str(swapped_audio_path), sr=swapped_audio_sr, offset=last_rir_processed_end_time_ms/1000.0)
                final_output_samples_list.append(y_tail)
            
            if not final_output_samples_list:
                # Fallback if no segments processed (e.g., rir_markers was empty or all failed)
                shutil.copy(str(swapped_audio_path), str(TMP_DIR / "final_audio_with_sim_rir.wav"))
            else:
                final_audio_stitched_np = np.concatenate(final_output_samples_list)
                sf.write(str(TMP_DIR / "final_audio_with_sim_rir.wav"), final_audio_stitched_np, swapped_audio_sr)
            final_audio_for_video_path = TMP_DIR / "final_audio_with_sim_rir.wav" 
            progress_callback(80, "Simulated RIR application complete.")
        else: 
            final_audio_for_video_path = swapped_audio_path 
            progress_callback(80, "No RIR to apply. Using swapped audio as is.")

        progress_callback(85, "Preparing to merge audio into video (using ffmpeg)...")
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        final_video_filename = f"output_video_final_{original_mp4_path.stem}_{timestamp}.mp4"
        final_video_path = output_directory_path_obj / final_video_filename
        try:
            input_video_stream = ffmpeg.input(str(original_mp4_path_str))
            input_audio_stream = ffmpeg.input(str(final_audio_for_video_path)) 
            probe = ffmpeg.probe(str(original_mp4_path_str))
            video_duration = float(probe['format']['duration'])
            (ffmpeg.output(input_video_stream['v'], input_audio_stream['a'],
                           str(final_video_path), vcodec='copy', acodec='aac', audio_bitrate='192k', t=video_duration)
             .overwrite_output().run(capture_stdout=True, capture_stderr=True))
            progress_callback(100, "Video processing complete!")
            return str(final_video_path)
        except ffmpeg.Error as e:
            error_message = f"ffmpeg error during video creation: {e.stderr.decode('utf8')}"
            print(error_message); progress_callback(100, "ffmpeg processing failed.") 
            raise Exception(error_message)
        except Exception as e_gen:
            error_message_gen = f"General error during video creation: {str(e_gen)}"
            print(error_message_gen); progress_callback(100, "Video creation failed.")
            raise Exception(error_message_gen)

    def set_ui_enabled_for_processing(self, enabled: bool):

        self.mp4_button.setEnabled(enabled)
        self.wav_button.setEnabled(enabled)
        self.output_dir_button.setEnabled(enabled)
        self.detect_speakers_button.setEnabled(enabled and PYANNOTE_AVAILABLE)
        self.calculate_rt60_button.setEnabled(enabled)
        self.detect_scene_cuts_button.setEnabled(enabled and SCENEDETECT_AVAILABLE)
        self.clean_target_voice_button.setEnabled(enabled and CLEARVOICE_AVAILABLE and self.target_voice_path is not None)
        self.swap_voice_button.setEnabled(enabled)
        self.final_process_button.setEnabled(enabled)
        self.use_speech2rir_checkbox.setEnabled(enabled and S2R_Generator is not None)
        
        is_outside = self.environment_combo.currentText() == "Outside"
        s2r_globally_available = S2R_Generator is not None and not is_outside
        self.use_speech2rir_checkbox.setEnabled(enabled and s2r_globally_available)
        manual_mode_active = enabled and not self.use_speech2rir_checkbox.isChecked()
        self.manual_rir_group.setEnabled(manual_mode_active)
        self.use_scene_cuts_for_auto_rir_checkbox.setEnabled(manual_mode_active and len(self.scene_cuts_sec) > 0)
        self.generate_auto_rir_markers_button.setEnabled(
            manual_mode_active and S2R_Generator is not None and self.swapped_audio_full_path is not None and not is_outside)
        self.s2r_mix_slider.setEnabled(enabled and self.use_speech2rir_checkbox.isChecked())

    def run_target_voice_cleaning_thread(self):

        if not CLEARVOICE_AVAILABLE:
            QMessageBox.critical(self, "ClearVoice Unavailable", "ClearVoice library is not loaded. Cannot clean target voice.")
            return
        if self.current_worker and self.current_worker.isRunning():
            QMessageBox.warning(self, "Busy", "A process is already running.")
            return
        if not self.target_voice_path or not self.target_voice_path.exists():
            QMessageBox.warning(self, "No Target Voice", "Please select a target voice audio file first.")
            return
        self.log_status("Starting Speech Enhancement for target voice...")
        self.set_ui_enabled_for_processing(False)
        self.progress_bar.setRange(0, 100) 
        self.current_worker = WorkerThread(self._perform_target_voice_cleaning_task,
                                           str(self.target_voice_path), 'MossFormer2_SE_48K', 48000)
        self.current_worker.progress.connect(self.handle_gui_progress_update)
        self.current_worker.finished.connect(self._on_target_voice_cleaning_finished)
        self.current_worker.start()

    def _perform_target_voice_cleaning_task(self, original_target_wav_path_str, model_name_se, target_se_sr, progress_callback):

        progress_callback(0, "Initializing Speech Enhancement for target voice...")
        try:
            progress_callback(10, f"Loading SE model: {model_name_se}...")
            cv_instance = ClearVoice(task='speech_enhancement', model_names=[model_name_se])
            progress_callback(30, "Performing speech enhancement on target voice...")
            output_data = cv_instance(input_path=original_target_wav_path_str, online_write=False)
            del cv_instance
            if torch.cuda.is_available(): torch.cuda.empty_cache()
            progress_callback(80, "Speech Enhancement model processed and unloaded.")
            if isinstance(output_data, dict):
                key = next(iter(output_data)); cleaned_wav_data = output_data[key]
            else: cleaned_wav_data = output_data
            if cleaned_wav_data.ndim > 1: cleaned_wav_data = cleaned_wav_data[0, :] 
            cleaned_target_voice_path = TMP_DIR / f"{Path(original_target_wav_path_str).stem}_cleaned_se.wav"
            sf.write(str(cleaned_target_voice_path), cleaned_wav_data, target_se_sr)
            progress_callback(90, f"Cleaned target voice saved to {cleaned_target_voice_path.name}")
            progress_callback(100, "Target voice cleaning complete.")
            return str(cleaned_target_voice_path)
        except Exception as e:
            import traceback
            self.log_status(f"Error during target voice cleaning: {e}\n{traceback.format_exc()}", is_error=True)
            progress_callback(100, "Target voice cleaning failed.")
            raise e 

    def _on_target_voice_cleaning_finished(self, cleaned_path_str, message):

        self.set_ui_enabled_for_processing(True)
        if cleaned_path_str:
            self.target_voice_path = Path(cleaned_path_str)
            self.wav_label.setText(f"{self.target_voice_path.name} (Cleaned SE)")
            self.log_status(f"Target voice cleaned successfully. Using: {self.target_voice_path}")
            QMessageBox.information(self, "Cleaning Complete", f"Target voice enhanced and updated to:\n{self.target_voice_path}")
        else:
            self.log_status(f"Target voice cleaning failed: {message}", is_error=True)
            QMessageBox.critical(self, "Cleaning Error", f"Could not clean target voice: {message}")
        self.current_worker = None

    def _apply_speech_enhancement_to_segment(self, input_segment_path_str, output_segment_path_str, progress_callback):
        """Applies ClearVoice Speech Enhancement to a given audio segment."""
        if CLEARVOICE_MODEL_CACHE is None or CLEARVOICE_MODEL_CACHE.get('model_name') != self.clearvoice_se_model_name:
            self.log_status(f"SE model {self.clearvoice_se_model_name} not loaded or different. Loading for segment processing.")
            if not self.load_clearvoice_model(lambda v,d: progress_callback(int(v*0.2), f"SE Model Load: {d}")): # 0-20% of this step for load
                self.log_status("Failed to load ClearVoice SE model for segment. Skipping SE.", is_error=True)
                # Copy original to output if SE fails to load
                shutil.copy(input_segment_path_str, output_segment_path_str)
                progress_callback(100, "SE skipped (model load fail).")
                return
        
        cv_instance = CLEARVOICE_MODEL_CACHE['model']
        progress_callback(20, "Applying SE to segment...")
        try:
            # ClearVoice processes and returns data, then we save it.
            # Target SR for SE model (e.g., MossFormer2_SE_48K expects 48kHz)
            # The ClearVoice library itself should handle resampling if its internal model needs a specific SR.
            # We pass the input path directly.
            output_data_se = cv_instance(input_path=input_segment_path_str, online_write=False)
            progress_callback(80, "SE processing complete by model.")

            if isinstance(output_data_se, dict):
                key = next(iter(output_data_se)); cleaned_wav_data = output_data_se[key]
            else: cleaned_wav_data = output_data_se
            if cleaned_wav_data.ndim > 1: cleaned_wav_data = cleaned_wav_data[0, :] 
            
            sf.write(output_segment_path_str, cleaned_wav_data, CLEARVOICE_MODEL_CACHE.get('model_sr', 48000)) # Use model's SR
            progress_callback(100, "Cleaned segment saved.")
        except Exception as e:
            self.log_status(f"Error applying SE to segment {input_segment_path_str}: {e}", is_error=True)
            shutil.copy(input_segment_path_str, output_segment_path_str) # Fallback: copy original
            progress_callback(100, "SE failed, used original.")

    def unload_s2r_model(self):

        global S2R_MODEL_CACHE
        if S2R_MODEL_CACHE is not None:
            self.log_status("Unloading Speech2RIR model from memory...")
            if 'model' in S2R_MODEL_CACHE and hasattr(S2R_MODEL_CACHE['model'], 'to') and 'device' in S2R_MODEL_CACHE and S2R_MODEL_CACHE['device'].type == 'cuda':
                try: S2R_MODEL_CACHE['model'].to('cpu')
                except Exception as e: self.log_status(f"Could not move Speech2RIR model to CPU: {e}", is_error=True)
            if 'model' in S2R_MODEL_CACHE: del S2R_MODEL_CACHE['model']
            S2R_MODEL_CACHE.clear(); S2R_MODEL_CACHE = None
            self.clear_cuda_cache_and_gc()
            self.log_status("Speech2RIR model unloaded.")
        else:
            self.log_status("Speech2RIR model already unloaded or not loaded.", is_error=False)

    def load_s2r_model(self, progress_callback):

        global S2R_MODEL_CACHE
        if S2R_MODEL_CACHE is not None:
            progress_callback(100, "Speech2RIR model already loaded.")
            return True
        if S2R_Generator is None: 
            self.log_status("Speech2RIR Generator class not loaded (Import Error). Cannot load model.", is_error=True)
            progress_callback(100, "Speech2RIR Load Failed (Import).")
            return False
        progress_callback(10, "Loading Speech2RIR model...")
        checkpoint_path = S2R_PROJECT_ROOT / "checkpoint-1040000steps.pkl"
        config_path = "configs/config_speech2rir.yml"
        s2r_model_gdrive_id = "1CcF1c9i76-MVPJ-PGoBwvaVtOUBPD57y"
        
        if not checkpoint_path.exists():
            self.log_status(f"Speech2RIR checkpoint not found at {checkpoint_path}. Attempting download...")
            progress_callback(15, "Speech2RIR Ckpt not found. Attempting download...")
            if GDOWN_AVAILABLE:
                try:
                    S2R_PROJECT_ROOT.mkdir(parents=True, exist_ok=True) # Ensure directory exists
                    gdown.download(id=s2r_model_gdrive_id, output=str(checkpoint_path), quiet=False)
                    if checkpoint_path.exists():
                        self.log_status("Speech2RIR checkpoint downloaded successfully.")
                        progress_callback(20, "Speech2RIR Ckpt downloaded.")
                    else:
                        self.log_status("Speech2RIR checkpoint download failed. File still not found.", is_error=True)
                        progress_callback(100, "Speech2RIR Ckpt Download Failed.")
                        return False
                except Exception as e:
                    self.log_status(f"Error downloading Speech2RIR checkpoint: {e}", is_error=True)
                    progress_callback(100, "Speech2RIR Ckpt Download Error.")
                    return False
            else:
                self.log_status("gdown library not available. Cannot download Speech2RIR checkpoint.", is_error=True)
                progress_callback(100, "Speech2RIR Ckpt Download Skipped (gdown missing).")
                return False

        try:
            with open(config_path, 'r') as f: s2r_exp_config = yaml.load(f, Loader=yaml.FullLoader)
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            s2r_model = S2R_Generator(**s2r_exp_config['generator_params'])
            state_dict = torch.load(checkpoint_path, map_location='cpu')
            s2r_model.load_state_dict(state_dict['model']['generator'])
            s2r_model.eval().to(device)
            S2R_MODEL_CACHE = {'model': s2r_model, 'config': s2r_exp_config, 'device': device}
            progress_callback(100, "Speech2RIR model loaded successfully.")
            self.log_status(f"Speech2RIR model loaded from {checkpoint_path}.")
            return True
        except Exception as e:
            import traceback
            self.log_status(f"Error loading Speech2RIR model: {e}\n{traceback.format_exc()}", is_error=True)
            S2R_MODEL_CACHE = None
            progress_callback(100, "Speech2RIR Load Error.")
            return False

    def run_s2r_rir_estimation_thread(self):

        if self.current_worker and self.current_worker.isRunning():
            QMessageBox.warning(self, "Busy", "A process is already running.")
            return
        if not self.source_audio_full_path:
            QMessageBox.warning(self, "No Source Audio", "Please load an MP4 and extract audio first.")
            return
        if S2R_Generator is None:
            QMessageBox.critical(self, "Speech2RIR Error", "Speech2RIR model components are not available due to an import error.")
            return
        self.log_status("Starting Speech2RIR estimation from source audio...")
        self.set_ui_enabled_for_processing(False) 
        self.progress_bar.setRange(0,100) 
        self.current_worker = WorkerThread(self._perform_s2r_estimation_task, str(self.source_audio_full_path))
        self.current_worker.progress.connect(self.handle_gui_progress_update)
        self.current_worker.finished.connect(self._on_s2r_estimation_finished)
        self.current_worker.start()

    def _perform_s2r_estimation_task(self, source_audio_path_str, progress_callback, output_rir_basename=None):

        print(f"DEBUG: _perform_s2r_estimation_task started for: {source_audio_path_str}, output_basename: {output_rir_basename}")
        if not self.load_s2r_model(lambda v,d: progress_callback(int(v*0.2), f"Speech2RIR Model Load: {d}")): 
            raise Exception("Failed to load Speech2RIR model.")
        s2r_model_pack = S2R_MODEL_CACHE
        s2r_model = s2r_model_pack['model']; s2r_exp_config = s2r_model_pack['config']; device = s2r_model_pack['device']
        target_s2r_sr = s2r_exp_config.get('sampling_rate', 16000) 
        print(f"DEBUG: Speech2RIR Target SR: {target_s2r_sr} Hz")
        # self.log_status(f"Speech2RIR model expects audio at {target_s2r_sr} Hz.") # Logged later if resampling happens or not
        progress_callback(25, "Speech2RIR: Loading and preprocessing source audio...")
        
        print(f"DEBUG_PRINT_S2R_PRE_LIBROSA_LOAD: Attempting librosa.load for chunk '{output_rir_basename}'. Path: {source_audio_path_str}"); sys.stdout.flush()
        try:
            if not Path(source_audio_path_str).exists(): raise FileNotFoundError(f"Audio file for chunk '{output_rir_basename}' not found at: {source_audio_path_str}")
            full_audio, full_sr = librosa.load(source_audio_path_str, sr=None, mono=True)
            print(f"DEBUG_PRINT_S2R_POST_LIBROSA_LOAD: librosa.load successful for chunk '{output_rir_basename}'. SR={full_sr}, Audio length: {len(full_audio) if full_audio is not None else 'None'}"); sys.stdout.flush()
        except Exception as e_load: print(f"CRITICAL_ERROR_LIBROSA_LOAD for chunk '{output_rir_basename}': {e_load}"); sys.stdout.flush(); raise 
        
        full_duration_sec = len(full_audio) / full_sr
        print(f"DEBUG: Speech2RIR: Loaded audio for RIR estimation. Path: {source_audio_path_str}, Original Duration: {full_duration_sec:.2f}s, SR: {full_sr}Hz")

        audio_segment_to_process = full_audio; segment_sr = full_sr

        # New logic: Limit input to S2R model to at most the first 20 seconds of the provided chunk
        MAX_INPUT_DURATION_FOR_S2R_MODEL_SEC = 20.0
        if full_duration_sec > MAX_INPUT_DURATION_FOR_S2R_MODEL_SEC:
            progress_callback(30, f"Speech2RIR: Input chunk for RIR estimation is long ({full_duration_sec:.1f}s), using first {MAX_INPUT_DURATION_FOR_S2R_MODEL_SEC:.1f}s.")
            num_samples_to_take = int(MAX_INPUT_DURATION_FOR_S2R_MODEL_SEC * full_sr)
            audio_segment_to_process = full_audio[:num_samples_to_take]
            # segment_sr remains full_sr, as it's a slice of full_audio
            self.log_status(f"Speech2RIR: Using first {len(audio_segment_to_process)/segment_sr:.1f}s of input chunk '{Path(source_audio_path_str).name}' for RIR estimation.")
            print(f"DEBUG: Speech2RIR: Selected first {MAX_INPUT_DURATION_FOR_S2R_MODEL_SEC:.1f}s. New segment length: {len(audio_segment_to_process)/segment_sr:.1f}s")
        else:
            progress_callback(30, f"Speech2RIR: Input chunk for RIR estimation ({full_duration_sec:.1f}s) is within {MAX_INPUT_DURATION_FOR_S2R_MODEL_SEC:.1f}s limit.")
            self.log_status(f"Speech2RIR: Using full input chunk '{Path(source_audio_path_str).name}' ({full_duration_sec:.1f}s) for RIR estimation.")
            print(f"DEBUG: Speech2RIR: Using full segment. Length: {len(audio_segment_to_process)/segment_sr:.1f}s")

        print(f"DEBUG_PRINT_PRE_RESAMPLE_CONDITION_CHECK: For chunk '{output_rir_basename}', segment_sr={segment_sr}, target_s2r_sr={target_s2r_sr}, full_duration_sec={full_duration_sec}"); sys.stdout.flush()
        if segment_sr != target_s2r_sr: 
             print(f"DEBUG_PRINT_ENTERED_RESAMPLE_IF: Condition (segment_sr != target_s2r_sr) is TRUE for chunk '{output_rir_basename}'."); sys.stdout.flush()
             current_chunk_id = output_rir_basename if output_rir_basename else "UnknownChunk"
             print(f"DEBUG_PRINT_A: ENTERING RESAMPLE BLOCK for chunk '{current_chunk_id}'. SR: {segment_sr}Hz -> {target_s2r_sr}Hz."); sys.stdout.flush()
             self.log_status(f"Speech2RIR: Resampling segment from {segment_sr}Hz to {target_s2r_sr}Hz...")
             print(f"DEBUG_PRINT_B: AFTER self.log_status for chunk '{current_chunk_id}'."); sys.stdout.flush()
             print(f"DEBUG_PRINT_C: Before torch.from_numpy for chunk '{current_chunk_id}'. audio_segment_to_process is None: {audio_segment_to_process is None}")
             if audio_segment_to_process is not None: print(f"DEBUG_PRINT_D: audio_segment_to_process shape: {audio_segment_to_process.shape}, dtype: {audio_segment_to_process.dtype} for chunk '{current_chunk_id}'"); sys.stdout.flush()
             try:
                 audio_segment_tensor = torch.from_numpy(audio_segment_to_process).float().unsqueeze(0) 
                 print(f"DEBUG_PRINT_E: After torch.from_numpy for chunk '{current_chunk_id}'. Shape: {audio_segment_tensor.shape}"); sys.stdout.flush()
                 print(f"DEBUG_PRINT_F: Before torchaudio.transforms.Resample instantiation for chunk '{current_chunk_id}'."); sys.stdout.flush()
                 resampler = torchaudio.transforms.Resample(orig_freq=segment_sr, new_freq=target_s2r_sr, dtype=audio_segment_tensor.dtype)
                 print(f"DEBUG_PRINT_G: After torchaudio.transforms.Resample instantiation for chunk '{current_chunk_id}'."); sys.stdout.flush()
                 print(f"DEBUG_PRINT_H: Before resampler(audio_segment_tensor) call for chunk '{current_chunk_id}'."); sys.stdout.flush()
                 resampled_audio_segment_tensor = resampler(audio_segment_tensor)
                 print(f"DEBUG_PRINT_I: After resampler(audio_segment_tensor) call for chunk '{current_chunk_id}'. Shape: {resampled_audio_segment_tensor.shape}"); sys.stdout.flush()
                 audio_for_s2r = resampled_audio_segment_tensor.squeeze(0).cpu().numpy() 
                 print(f"DEBUG_PRINT_J: After .squeeze().cpu().numpy() for chunk '{current_chunk_id}'. Shape: {audio_for_s2r.shape}"); sys.stdout.flush()
                 print(f"DEBUG: Speech2RIR: Resampling complete for chunk '{current_chunk_id}'. New length: {len(audio_for_s2r)/target_s2r_sr:.2f}s")
                 print(f"DEBUG: Speech2RIR: Explicitly deleting intermediate resampling tensors for chunk '{current_chunk_id}'."); del audio_segment_tensor; del resampled_audio_segment_tensor
                 if device.type == 'cuda': print(f"DEBUG: Speech2RIR: Emptying CUDA cache (device: {device}) for chunk '{current_chunk_id}'."); torch.cuda.empty_cache()
                 print(f"DEBUG: Speech2RIR: Explicit del and gc.collect after resampling block DONE for chunk '{current_chunk_id}'.")
             except Exception as e_resample: print(f"CRITICAL_ERROR_RESAMPLING for chunk '{current_chunk_id}': {e_resample}"); sys.stdout.flush(); import traceback; traceback.print_exc(); raise
        else:
             audio_for_s2r = audio_segment_to_process 
             print(f"DEBUG: Speech2RIR: No resampling needed. Using segment as is. Length: {len(audio_for_s2r)/target_s2r_sr:.2f}s")
        print("DEBUG: Speech2RIR: Converting audio_for_s2r to tensor...")
        if not audio_for_s2r.flags['C_CONTIGUOUS']:
            print(f"DEBUG: Speech2RIR: audio_for_s2r for chunk '{current_chunk_id if 'current_chunk_id' in locals() else final_rir_filename_stem}' is not C-contiguous. Making a copy.")
            audio_for_s2r = np.ascontiguousarray(audio_for_s2r)
        audio_tensor_for_s2r = torch.tensor(audio_for_s2r, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device) 
        print(f"DEBUG: Speech2RIR: Converted to tensor. Shape: {audio_tensor_for_s2r.shape}")
        progress_callback(50, "Speech2RIR: Estimating RIR from segment...")
        final_rir_filename_stem = output_rir_basename if output_rir_basename else "estimated_s2r_rir" 
        print(f"DEBUG: Speech2RIR: final_rir_filename_stem: {final_rir_filename_stem}")
        try:
            print("DEBUG: Speech2RIR: Starting model inference (s2r_model(audio_tensor_for_s2r))..."); 
            with torch.no_grad(): estimated_rir_tensor = s2r_model(audio_tensor_for_s2r)
            estimated_rir_waveform = estimated_rir_tensor.squeeze().cpu().numpy()
            rir_sr = target_s2r_sr; initial_meaningful_duration_sec = 0.08; meaningful_samples = int(initial_meaningful_duration_sec * rir_sr)
            if len(estimated_rir_waveform) > meaningful_samples:
                decay_window = np.exp(-np.linspace(0, 25, len(estimated_rir_waveform) - meaningful_samples)) 
                processed_rir = np.copy(estimated_rir_waveform); processed_rir[meaningful_samples:] *= decay_window
                estimated_rir_waveform = processed_rir; self.log_status(f"Speech2RIR: Applied aggressive tail attenuation to RIR.")
            final_peak_val = np.max(np.abs(estimated_rir_waveform)); 
            if final_peak_val > 1e-7: estimated_rir_waveform = estimated_rir_waveform / final_peak_val            
            print(f"DEBUG: Speech2RIR: Model inference complete. Estimated RIR waveform shape: {estimated_rir_waveform.shape if isinstance(estimated_rir_waveform, np.ndarray) else 'None'}")
            del audio_tensor_for_s2r; del estimated_rir_tensor
            if device.type == 'cuda': print(f"DEBUG: Speech2RIR: Emptying CUDA cache after Speech2RIR inference (device: {device})."); torch.cuda.empty_cache()
            print(f"DEBUG: Speech2RIR: Skipped gc.collect() post-inference for chunk '{final_rir_filename_stem}'."); sys.stdout.flush()
        except Exception as e:
            self.log_status(f"Speech2RIR: Error during model inference for '{final_rir_filename_stem}': {e}. Creating a dummy impulse.", is_error=True)
            print(f"DEBUG: Speech2RIR: Exception during model inference: {e}. Creating dummy RIR.")
            estimated_rir_waveform = np.zeros(1, dtype=np.float32); estimated_rir_waveform[0] = 1.0
        print(f"DEBUG_PRINT_S2R_PRE_PROGRESS_CB_70: Before progress_callback(70) for chunk '{final_rir_filename_stem}'."); sys.stdout.flush()
        progress_callback(70, "Speech2RIR: Post-processing RIR...")
        print(f"DEBUG_PRINT_S2R_POST_PROGRESS_CB_70: After progress_callback(70) for chunk '{final_rir_filename_stem}'."); sys.stdout.flush()
        print(f"DEBUG_PRINT_S2R_PRE_NAN_CHECK: Before NaN/Inf check for chunk '{final_rir_filename_stem}'. estimated_rir_waveform is None: {estimated_rir_waveform is None}")
        if estimated_rir_waveform is not None: print(f"DEBUG_PRINT_S2R_PRE_NAN_CHECK_DETAILS: Waveform type: {type(estimated_rir_waveform)}, size: {estimated_rir_waveform.size if isinstance(estimated_rir_waveform, np.ndarray) else 'N/A'} for chunk '{final_rir_filename_stem}'"); sys.stdout.flush()
        is_invalid_rir = False
        if not isinstance(estimated_rir_waveform, np.ndarray): print(f"DEBUG_PRINT_S2R_NAN_CHECK_FAIL_TYPE: Not ndarray for chunk '{final_rir_filename_stem}'."); is_invalid_rir = True
        elif estimated_rir_waveform.size == 0: print(f"DEBUG_PRINT_S2R_NAN_CHECK_FAIL_EMPTY: Empty ndarray for chunk '{final_rir_filename_stem}'."); is_invalid_rir = True
        elif np.any(np.isnan(estimated_rir_waveform)): print(f"DEBUG_PRINT_S2R_NAN_CHECK_FAIL_NAN: NaN found for chunk '{final_rir_filename_stem}'."); is_invalid_rir = True
        elif np.any(np.isinf(estimated_rir_waveform)): print(f"DEBUG_PRINT_S2R_NAN_CHECK_FAIL_INF: Inf found for chunk '{final_rir_filename_stem}'."); is_invalid_rir = True
        if is_invalid_rir:
            print(f"DEBUG: Speech2RIR: RIR is invalid (NaN/Inf/empty/wrong type). Original shape: {estimated_rir_waveform.shape if isinstance(estimated_rir_waveform, np.ndarray) else 'None'}. Creating dummy for chunk '{final_rir_filename_stem}'.")
            self.log_status(f"Speech2RIR: Estimated RIR for '{final_rir_filename_stem}' is invalid (NaN/Inf/empty). Creating a dummy impulse.", is_error=True)
            estimated_rir_waveform = np.zeros(1, dtype=np.float32); estimated_rir_waveform[0] = 1.0 
        print(f"DEBUG_PRINT_S2R_POST_NAN_CHECK: After NaN/Inf check block for chunk '{final_rir_filename_stem}'."); sys.stdout.flush()
        print(f"DEBUG: Speech2RIR: After NaN/Inf check, RIR waveform shape: {estimated_rir_waveform.shape if isinstance(estimated_rir_waveform, np.ndarray) and estimated_rir_waveform is not None else 'N/A'}, max_abs: {np.max(np.abs(estimated_rir_waveform)) if isinstance(estimated_rir_waveform, np.ndarray) and estimated_rir_waveform is not None and estimated_rir_waveform.size > 0 else 'N/A'}"); sys.stdout.flush()
        if not (len(estimated_rir_waveform) > 0 and np.max(np.abs(estimated_rir_waveform)) > 1e-7):
            if not (len(estimated_rir_waveform) == 1 and estimated_rir_waveform[0] == 1.0): 
                self.log_status(f"Speech2RIR: Estimated RIR for '{final_rir_filename_stem}' is silent or too short. Creating a dummy impulse.", is_error=True)
                print(f"DEBUG: Speech2RIR: RIR is silent or too short (and not already the dummy). Creating dummy.")
                estimated_rir_waveform = np.zeros(1, dtype=np.float32); estimated_rir_waveform[0] = 1.0
            output_rir_path = TMP_DIR / f"{final_rir_filename_stem}_dummy.wav"
            print(f"DEBUG: Speech2RIR: Saving dummy RIR to {output_rir_path}")
            sf.write(str(output_rir_path), estimated_rir_waveform, target_s2r_sr)
            progress_callback(100, f"Speech2RIR: Dummy RIR created as {output_rir_path.name}.")
            print(f"DEBUG: _perform_s2r_estimation_task returning dummy RIR path: {output_rir_path}")
            return str(output_rir_path)
        print("DEBUG: Speech2RIR: RIR seems valid for post-processing.")
        peak_val = np.max(np.abs(estimated_rir_waveform))
        if peak_val > 1e-7:
            estimated_rir_waveform = estimated_rir_waveform / peak_val
            self.log_status(f"Speech2RIR: RIR for '{final_rir_filename_stem}' initially peak-normalized."); print(f"DEBUG: Speech2RIR: Initial peak normalization done. Peak was {peak_val}.")
        else:
            print(f"DEBUG: Speech2RIR: RIR is effectively silent before normalization (peak_val <= 1e-7). This should have been caught earlier.")
            self.log_status(f"Speech2RIR: RIR for '{final_rir_filename_stem}' is effectively silent before normalization. Using as is (might be problematic).", is_error=True)
        peak_index = np.argmax(np.abs(estimated_rir_waveform))
        allow_leading_ms = 0; allowed_leading_samples = int(allow_leading_ms / 1000.0 * target_s2r_sr); start_index = max(0, peak_index - allowed_leading_samples)
        if start_index > 0:
            estimated_rir_waveform = estimated_rir_waveform[start_index:]
            print(f"DEBUG: Speech2RIR: Trimmed {start_index} leading samples. New length: {len(estimated_rir_waveform)}")
            self.log_status(f"Speech2RIR: Aligned RIR for '{final_rir_filename_stem}' by trimming {start_index} leading samples.")
        else:
            self.log_status(f"Speech2RIR: RIR peak for '{final_rir_filename_stem}' is already near the beginning. No leading trim applied."); print("DEBUG: Speech2RIR: No leading trim applied.")
        max_rir_len_sec_config = 1.5 ; max_rir_samples_config = int(max_rir_len_sec_config * target_s2r_sr)
        if len(estimated_rir_waveform) > max_rir_samples_config:
            self.log_status(f"Speech2RIR: Trimming RIR tail for '{final_rir_filename_stem}' from {len(estimated_rir_waveform)/target_s2r_sr:.2f}s to {max_rir_len_sec_config:.2f}s.")
            print(f"DEBUG: Speech2RIR: Trimming RIR tail. Original length: {len(estimated_rir_waveform)}, Max samples: {max_rir_samples_config}")
            estimated_rir_waveform = estimated_rir_waveform[:max_rir_samples_config]; print(f"DEBUG: Speech2RIR: Tail trimmed. New length: {len(estimated_rir_waveform)}")
        if len(estimated_rir_waveform) > 0: 
            print("DEBUG: Speech2RIR: RIR not empty after trimming. Proceeding with final normalization.")
            final_peak_val = np.max(np.abs(estimated_rir_waveform))
            if final_peak_val > 1e-7:
                estimated_rir_waveform = estimated_rir_waveform / final_peak_val
                self.log_status(f"Speech2RIR: RIR for '{final_rir_filename_stem}' re-normalized after alignment/trimming."); print(f"DEBUG: Speech2RIR: Final peak normalization done. Peak was {final_peak_val}.")
            else:
                self.log_status(f"Speech2RIR: RIR for '{final_rir_filename_stem}' became silent after trimming. Creating dummy.", is_error=True)
                print("DEBUG: Speech2RIR: RIR became silent after trimming. Creating dummy."); estimated_rir_waveform = np.zeros(1, dtype=np.float32); estimated_rir_waveform[0] = 1.0
        else: 
             self.log_status(f"Speech2RIR: RIR for '{final_rir_filename_stem}' became empty after processing. Creating dummy impulse.", is_error=True)
             print("DEBUG: Speech2RIR: RIR became empty after trimming. Creating dummy."); estimated_rir_waveform = np.zeros(1, dtype=np.float32); estimated_rir_waveform[0] = 1.0
        output_rir_path = TMP_DIR / f"{final_rir_filename_stem}.wav"
        print(f"DEBUG: Speech2RIR: Saving final RIR to {output_rir_path}")
        sf.write(str(output_rir_path), estimated_rir_waveform, target_s2r_sr)
        print("DEBUG: Speech2RIR: Final RIR saved.")
        progress_callback(100, "Speech2RIR: RIR estimation and post-processing complete.")
        print(f"DEBUG: _perform_s2r_estimation_task returning final RIR path: {output_rir_path}")
        return str(output_rir_path)

    def _on_s2r_estimation_finished(self, result_rir_path, message):

        self.set_ui_enabled_for_processing(True) 
        if result_rir_path:
            self.estimated_rir_path = Path(result_rir_path)
            self.log_status(f"Speech2RIR estimation successful. RIR saved to: {self.estimated_rir_path}")
            QMessageBox.information(self, "RIR Estimation Complete", f"RIR estimated from source and saved to {self.estimated_rir_path}")
        else:
            self.log_status(f"Speech2RIR estimation failed: {message}", is_error=True)
            self.estimated_rir_path = None
            self.use_speech2rir_checkbox.setChecked(False) 
            QMessageBox.critical(self, "RIR Estimation Error", f"Could not estimate RIR using Speech2RIR: {message}")
        self.current_worker = None
        self.unload_s2r_model() 

    def run_scene_cut_detection_thread(self):

        if not SCENEDETECT_AVAILABLE: QMessageBox.critical(self, "Scene Detection Unavailable", "PySceneDetect library is not installed."); return
        if self.current_worker and self.current_worker.isRunning(): QMessageBox.warning(self, "Busy", "A process is already running."); return
        if not self.input_mp4_path: QMessageBox.warning(self, "No Video", "Please select an input MP4 file first."); return
        self.log_status("Starting scene cut detection...")
        self.set_ui_enabled_for_processing(False); self.progress_bar.setRange(0, 0) 
        self.current_worker = WorkerThread(self._perform_scene_cut_detection_task, str(self.input_mp4_path))
        self.current_worker.finished.connect(self._on_scene_cut_detection_finished)
        self.current_worker.start()
        self.log_status("Starting scene cut detection...")
        self.set_ui_enabled_for_processing(False)
        self.progress_bar.setRange(0, 0)

        # Get speedup parameters from UI
        detector_name = self.sd_detector_combo.currentText().split(" ")[0] # Get "ContentDetector" from "ContentDetector (Default)"
        use_auto_downscale = self.sd_auto_downscale_checkbox.isChecked()
        try:
            manual_downscale = int(self.sd_manual_downscale_edit.text())
            if manual_downscale < 1: manual_downscale = 1
        except ValueError:
            manual_downscale = 1
            self.log_status("Invalid manual downscale factor, using 1.", is_error=True)
        
        try:
            frame_skip_value = int(self.sd_frame_skip_edit.text())
            if frame_skip_value < 0: frame_skip_value = 0
        except ValueError:
            frame_skip_value = 0
            self.log_status("Invalid frame skip value, using 0.", is_error=True)
            
        try:
            content_threshold = float(self.sd_content_threshold_edit.text())
        except ValueError:
            content_threshold = 27.0 # Default from PySceneDetect
            self.log_status(f"Invalid ContentDetector threshold, using {content_threshold}.", is_error=True)
        
        # Add similar logic for other detector thresholds if you make them selectable

        self.current_worker = WorkerThread(
            self._perform_scene_cut_detection_task, 
            str(self.input_mp4_path),
            detector_name=detector_name,
            content_detector_threshold=content_threshold, # Pass threshold
            # Pass other detector-specific params as needed
            use_auto_downscale=use_auto_downscale,
            manual_downscale_factor=manual_downscale,
            frame_skip=frame_skip_value
        )
        self.current_worker.finished.connect(self._on_scene_cut_detection_finished)
        self.current_worker.start()

    def _perform_scene_cut_detection_task(self, video_path_str, progress_callback, 
                                          detector_name="ContentDetector",
                                          content_detector_threshold=27.0,
                                          # Add other detector params here, e.g., hash_detector_threshold=0.25
                                          use_auto_downscale=True,
                                          manual_downscale_factor=1,
                                          frame_skip=0):
        progress_callback(0, "Initializing Scene Detector...")
        video = open_video(video_path_str)
        scene_manager = SceneManager()

        # --- Apply Speedup Strategies ---
        if use_auto_downscale:
            scene_manager.auto_downscale = True
            self.log_status("Scene Detection: Auto downscaling enabled.")
        elif manual_downscale_factor > 1:
            scene_manager.auto_downscale = False
            scene_manager.downscale = manual_downscale_factor
            self.log_status(f"Scene Detection: Manual downscale factor set to {manual_downscale_factor}.")
        else:
            scene_manager.auto_downscale = False # Explicitly disable if factor is 1
            scene_manager.downscale = 1 
            self.log_status("Scene Detection: No downscaling applied (factor 1 or auto disabled).")

        if frame_skip > 0:
            self.log_status(f"Scene Detection: Frame skip set to {frame_skip} (processing 1 in every {frame_skip+1} frames).")
        
        # --- Detector Selection ---
        detector = None
        if detector_name == "ContentDetector":
            detector = ContentDetector(threshold=content_detector_threshold)
            self.log_status(f"Using ContentDetector with threshold: {content_detector_threshold}")
        elif detector_name == "HashDetector":
            # You might want to expose HashDetector's parameters (threshold, size, lowpass)
            # to the UI as well. Using defaults for now.
            detector = HashDetector(threshold=0.25) # Example threshold, PySceneDetect CLI default is 0.395
            self.log_status("Using HashDetector (Faster).")
        elif detector_name == "AdaptiveDetector":
            detector = AdaptiveDetector() # Uses ContentDetector logic internally, threshold is adaptive
            self.log_status("Using AdaptiveDetector.")
        elif detector_name == "HistogramDetector":
            detector = HistogramDetector() # Example threshold
            self.log_status("Using HistogramDetector (Faster).")
        else: # Fallback
            self.log_status(f"Unknown detector '{detector_name}', defaulting to ContentDetector.", is_error=True)
            detector = ContentDetector(threshold=content_detector_threshold)
        
        scene_manager.add_detector(detector)
        
        progress_callback(20, "Detecting scenes...")
        # Pass frame_skip to detect_scenes
        scene_manager.detect_scenes(video=video, show_progress=False, frame_skip=frame_skip)
        
        scene_list_msec = scene_manager.get_scene_list()
        scene_cuts_seconds = []
        if scene_list_msec:
            # The first element of scene_list_msec is the start of the first scene (usually 0).
            # Cuts occur at the *start* of subsequent scenes.
            for i, scene_pair in enumerate(scene_list_msec):
                if i > 0: # Skip the very first scene's start time as it's not a "cut"
                    scene_cuts_seconds.append(scene_pair[0].get_seconds())
        
        progress_callback(100, "Scene detection complete.")
        # Clean up
        del video
        del scene_manager
        del detector
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        return sorted(list(set(scene_cuts_seconds)))

    def _on_scene_cut_detection_finished(self, scene_cuts_list_sec, message):

        self.set_ui_enabled_for_processing(True)
        self.progress_bar.setRange(0, 100); self.progress_bar.setValue(100 if scene_cuts_list_sec is not None else 0)
        if scene_cuts_list_sec is not None:
            self.scene_cuts_sec = scene_cuts_list_sec
            self.log_status(f"Scene cut detection successful. Found {len(self.scene_cuts_sec)} cuts. {message}")
            QMessageBox.information(self, "Scene Detection Complete", f"Found {len(self.scene_cuts_sec)} scene cuts.")
            self.use_scene_cuts_for_auto_rir_checkbox.setEnabled(len(self.scene_cuts_sec) > 0)
        else:
            self.log_status(f"Scene cut detection failed: {message}", is_error=True)
            QMessageBox.critical(self, "Scene Detection Error", f"Could not detect scene cuts: {message}")
            self.scene_cuts_sec = []; self.use_scene_cuts_for_auto_rir_checkbox.setEnabled(False)
        self.current_worker = None

    def run_auto_rir_generation_thread(self):

        if not S2R_Generator: QMessageBox.critical(self, "Speech2RIR Unavailable", "Speech2RIR model components not loaded."); return
        if not self.swapped_audio_full_path or not self.swapped_audio_full_path.exists():
            QMessageBox.warning(self, "No Swapped Audio", "Please perform 'Swap Voice' first to generate swapped audio."); return
        if self.current_worker and self.current_worker.isRunning(): QMessageBox.warning(self, "Busy", "A process is already running."); return
        if self.use_speech2rir_checkbox.isChecked():
            self.use_speech2rir_checkbox.setChecked(False); self.log_status("Disabled global Speech2RIR mode to generate per-segment RIRs.")
        if self.swapped_audio_markers:
            reply = QMessageBox.question(self, "Clear Existing Markers?", "Auto Generating RIR markers will clear all current RIR markers. Continue?", QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if reply == QMessageBox.No: return
            self.clear_all_rir_markers_action()
        self.log_status(f"Starting automatic RIR marker generation (segment duration: {self.auto_rir_segment_duration_sec}s)...")
        self.set_ui_enabled_for_processing(False); self.progress_bar.setRange(0, 100)
        self.current_worker = WorkerThread(self._perform_auto_rir_marking_task, str(self.swapped_audio_full_path), self.auto_rir_segment_duration_sec)
        self.current_worker.progress.connect(self.handle_gui_progress_update)
        self.current_worker.finished.connect(self._on_auto_rir_marking_finished)
        self.current_worker.start()

    def _perform_auto_rir_marking_task(self, swapped_audio_path_str, segment_duration_sec, progress_callback):

        print(f"DEBUG: _perform_auto_rir_marking_task started for: {swapped_audio_path_str}, segment_duration: {segment_duration_sec}s")
        print("DEBUG: AutoRIR: Loading Speech2RIR model...")
        if not self.load_s2r_model(lambda v, d: progress_callback(int(v * 0.1), f"Speech2RIR Model Load: {d}")) :
            print("DEBUG: AutoRIR: Failed to load Speech2RIR model."); raise Exception("Failed to load Speech2RIR model for auto RIR marking.")
        print("DEBUG: AutoRIR: Speech2RIR model loaded (or was already loaded).")
        print(f"DEBUG: AutoRIR: Loading swapped audio from {swapped_audio_path_str}")
        if not self.source_audio_full_path or not self.source_audio_full_path.exists():
            self.log_status("Original source audio not available for auto RIR marking.", is_error=True)
            raise Exception("Original source audio not available for auto RIR marking.")
        original_source_audio_segmenter = AudioSegment.from_wav(str(self.source_audio_full_path)) 
        duration_ms = len(original_source_audio_segmenter)
        segment_duration_ms = int(segment_duration_sec * 1000)
        print(f"DEBUG: AutoRIR: Original source audio loaded. Duration: {duration_ms}ms. Configured segment duration: {segment_duration_ms}ms")
        segment_definitions = [] 
        use_scene_cuts = self.use_scene_cuts_for_auto_rir_checkbox.isChecked() and self.scene_cuts_sec
        if use_scene_cuts:
            self.log_status("Using detected scene cuts for RIR segmentation.")
            current_start_ms = 0
            for scene_cut_time_sec in self.scene_cuts_sec:
                scene_cut_ms = int(scene_cut_time_sec * 1000)
                if scene_cut_ms > current_start_ms and scene_cut_ms <= duration_ms:
                    segment_definitions.append((current_start_ms, scene_cut_ms)); current_start_ms = scene_cut_ms
            if current_start_ms < duration_ms: segment_definitions.append((current_start_ms, duration_ms))
        else:
            self.log_status(f"Using fixed duration ({segment_duration_sec}s) for RIR segmentation.")
            num_fixed_segments = (duration_ms + segment_duration_ms - 1) // segment_duration_ms
            for i in range(num_fixed_segments):
                start_ms_fixed = i * segment_duration_ms; end_ms_fixed = min((i + 1) * segment_duration_ms, duration_ms)
                if end_ms_fixed > start_ms_fixed: segment_definitions.append((start_ms_fixed, end_ms_fixed))
        if not segment_definitions:
            self.log_status("No segments defined for RIR marking (video might be too short or no scene cuts found/used).", is_error=True)
            progress_callback(100, "Auto RIR: No segments."); return []
        num_segments_to_process = len(segment_definitions)
        print(f"DEBUG: AutoRIR: Number of segments to process: {num_segments_to_process}")
        generated_markers = [] # Initialize generated_markers

        for i, (start_ms, end_ms) in enumerate(segment_definitions):
            print(f"DEBUG: AutoRIR: Processing segment {i+1}/{num_segments_to_process}: {start_ms}ms - {end_ms}ms")            
            if end_ms <= start_ms: continue 
            segment_progress_base = 10 + int(85 * (i / num_segments_to_process))
            progress_callback(segment_progress_base, f"AutoRIR: Processing segment {i+1}/{num_segments_to_process} ({start_ms/1000:.2f}s - {end_ms/1000:.2f}s)")
            audio_chunk = original_source_audio_segmenter[start_ms:end_ms] 
            chunk_filename = f"auto_s2r_chunk_{i}.wav" 
            chunk_path = TMP_DIR / chunk_filename
            print(f"DEBUG: AutoRIR: Exporting chunk {i+1} (from original source) to {chunk_path}")
            audio_chunk.export(str(chunk_path), format="wav")
            try:
                def sub_progress_adapter(val, desc):
                    current_segment_progress_span = (85 / num_segments_to_process) * 0.9 
                    actual_progress = int(segment_progress_base + (val / 100.0 * current_segment_progress_span))
                    progress_callback(actual_progress, f"AutoRIR Seg {i+1}: {desc}")
                print(f"DEBUG: AutoRIR: Calling _perform_s2r_estimation_task for chunk {chunk_path}")
                estimated_chunk_rir_path = self._perform_s2r_estimation_task(
                    source_audio_path_str=str(chunk_path), progress_callback=sub_progress_adapter,
                    output_rir_basename=f"auto_s2r_rir_segment_{i}")
                print(f"DEBUG: AutoRIR: _perform_s2r_estimation_task returned RIR path: {estimated_chunk_rir_path} for chunk {i+1}")
                #generated_markers.append((start_ms / 1000.0, end_ms / 1000.0, {'rir_path': estimated_chunk_rir_path}))
                # Estimate RT60 from the generated RIR
                rt60_of_rir = None
                try:
                    # Directly call the core RT60 estimation logic.
                    # Pass None for progress_callback to avoid nested complex progress reporting here.
                    rt60_of_rir = self._perform_rt60_estimation_task(
                        str(estimated_chunk_rir_path), progress_callback=None 
                    )
                except Exception as e_rt60:
                    self.log_status(f"Could not estimate RT60 for RIR {Path(estimated_chunk_rir_path).name}: {e_rt60}", is_error=True)
                generated_markers.append((start_ms / 1000.0, end_ms / 1000.0, {'rir_path': estimated_chunk_rir_path, 'estimated_rt60': rt60_of_rir}))
                print(f"DEBUG: AutoRIR: Added marker for chunk {i+1}")
            except Exception as e:
                self.log_status(f"Error estimating RIR for segment {i+1} ({chunk_path.name}): {e}", is_error=True)
                print(f"DEBUG: AutoRIR: Exception estimating RIR for chunk {i+1}: {e}")
            print(f"DEBUG: AutoRIR: Chunk {i+1} (file: {chunk_path.name}) processing attempt finished. Cleaning up chunk file.")
            try:
                if chunk_path.exists(): chunk_path.unlink(); print(f"DEBUG: AutoRIR: Deleted temporary chunk file {chunk_path}")
            except Exception as e_del: print(f"DEBUG: AutoRIR: Error deleting chunk file {chunk_path}: {e_del}")
            if (i + 1) % 1 == 0: print(f"DEBUG: AutoRIR: Chunk {i+1} processing finished. Continuing loop."); sys.stdout.flush()
        print("DEBUG: AutoRIR: Finished processing all segments. Unloading Speech2RIR model...")
        self.unload_s2r_model()
        print("DEBUG: AutoRIR: Speech2RIR model unloaded.")
        progress_callback(100, "Auto RIR marker generation complete.")
        print(f"DEBUG: _perform_auto_rir_marking_task returning {len(generated_markers)} markers.")
        return generated_markers

    def _on_auto_rir_marking_finished(self, new_markers, message):

        self.set_ui_enabled_for_processing(True)
        if new_markers is not None: 
            self.swapped_audio_markers.clear() 
            self.swapped_audio_markers.extend(new_markers)
            self.swapped_audio_markers.sort(); self._update_rir_marker_display()
            self.log_status(f"Generated {len(new_markers)} RIR markers automatically. {message}")
            QMessageBox.information(self, "Auto RIR Markers Generated", f"Successfully generated {len(new_markers)} RIR markers.")
        else:
            self.log_status(f"Auto RIR marker generation failed: {message}", is_error=True)
            QMessageBox.critical(self, "Auto RIR Error", f"Could not generate RIR markers: {message}")
        self.current_worker = None

    def apply_reverb_with_rir_waveform_and_mix(self,
       input_audio_path_str: str, temp_reverbed_audio_path_str: str, 
       final_output_audio_path_str: str, target_sr: int, 
       rir_waveform: np.ndarray, rir_sr: int,    
       wet_mix_percentage: int, progress_callback=None):

        if progress_callback: progress_callback(0, f"Applying estimated RIR: Loading audio {Path(input_audio_path_str).name}")
        segment_audio, segment_fs_orig = librosa.load(input_audio_path_str, sr=None, mono=False) 
        if segment_fs_orig != target_sr: segment_audio = librosa.resample(segment_audio, orig_sr=segment_fs_orig, target_sr=target_sr, res_type='kaiser_fast')
        if segment_audio.ndim == 1: segment_audio_pb = segment_audio 
        elif segment_audio.shape[0] == 2 and segment_audio.shape[1] > 2: segment_audio_pb = segment_audio.T 
        else: segment_audio_pb = segment_audio
        rir_waveform_pb = rir_waveform.astype(np.float32)
        if progress_callback: progress_callback(50, "Applying estimated RIR convolution via Pedalboard...")
        if rir_sr != target_sr:
            self.log_status(f"Manually resampling RIR from {rir_sr}Hz to {target_sr}Hz before Pedalboard.")
            rir_waveform_resampled = librosa.resample(rir_waveform.astype(np.float32), orig_sr=rir_sr, target_sr=target_sr, res_type='kaiser_best') 
            rir_waveform_for_pedalboard = rir_waveform_resampled; convolution_sr_param = target_sr
        else: rir_waveform_for_pedalboard = rir_waveform.astype(np.float32); convolution_sr_param = rir_sr
        convolution = Convolution(rir_waveform_for_pedalboard, sample_rate=convolution_sr_param); board = Pedalboard([convolution])       
        output_audio_convolved = board(segment_audio_pb, sample_rate=target_sr) 
        sf.write(temp_reverbed_audio_path_str, output_audio_convolved, target_sr)
        progress_callback(80, "Mixing dry and wet signals...")
        wet_audio, _ = librosa.load(temp_reverbed_audio_path_str, sr=target_sr, mono=False)
        dry_audio, _ = librosa.load(input_audio_path_str, sr=target_sr, mono=False)
        if dry_audio.shape[0] == 1 and wet_audio.shape[0] > 1: 
            dry_audio = np.repeat(dry_audio, wet_audio.shape[0], axis=0) 
        elif dry_audio.shape[0] > 1 and wet_audio.shape[0] == 1: 
            wet_audio = np.repeat(wet_audio, dry_audio.shape[0], axis=0) 
        elif dry_audio.shape[0] != wet_audio.shape[0] and dry_audio.shape[0] > 0 and wet_audio.shape[0] > 0:
            self.log_status(f"Warning: Dry audio has {dry_audio.shape[0]} channels, Wet audio has {wet_audio.shape[0]} channels. Converting both to mono for mixing.", is_error=True)
            dry_audio = librosa.to_mono(dry_audio); wet_audio = librosa.to_mono(wet_audio) 
        len_dry = dry_audio.shape[1] if dry_audio.ndim == 2 else dry_audio.shape[0]
        len_wet = wet_audio.shape[1] if wet_audio.ndim == 2 else wet_audio.shape[0]
        min_len = min(len_dry, len_wet)
        if dry_audio.ndim == 2: 
            dry_audio = dry_audio[:, :min_len]; 
        else: 
            dry_audio = dry_audio[:min_len]
        
        if wet_audio.ndim == 2: 
            wet_audio = wet_audio[:, :min_len]; 
        else: 
            wet_audio = wet_audio[:min_len]

        wet_gain = wet_mix_percentage / 100.0; dry_gain = 1.0 - wet_gain
        mixed_audio = dry_gain * dry_audio + wet_gain * wet_audio
        if mixed_audio.ndim == 2 and mixed_audio.shape[0] < mixed_audio.shape[1]: 
            mixed_audio_to_write = mixed_audio.T
        else: 
            mixed_audio_to_write = mixed_audio
        sf.write(final_output_audio_path_str, mixed_audio_to_write, target_sr)
        if progress_callback: 
            progress_callback(100, "Estimated RIR application and mixing complete.")
        print(f"Audio with estimated RIR saved to {final_output_audio_path_str}")

    def apply_specific_rir_to_segment(self,
                                      input_audio_path_str: str, output_audio_path_str: str,
                                      target_sr: int, rir_waveform: np.ndarray, rir_sr: int,
                                      progress_callback=None):

        if progress_callback: 
            progress_callback(0, f"Applying specific RIR to {Path(input_audio_path_str).name}")
        segment_audio, segment_fs_orig = librosa.load(input_audio_path_str, sr=None, mono=False)
        if segment_fs_orig != target_sr: 
            segment_audio = librosa.resample(segment_audio, orig_sr=segment_fs_orig, target_sr=target_sr, res_type='kaiser_fast')
        if segment_audio.ndim == 1: 
            segment_audio_pb = segment_audio
        elif segment_audio.shape[0] == 2 and segment_audio.shape[1] > 2: 
            segment_audio_pb = segment_audio.T
        else: 
            segment_audio_pb = segment_audio
        rir_waveform_pb = rir_waveform.astype(np.float32)
        if progress_callback:
            progress_callback(50, "Convolving segment with its specific RIR...")
        convolution = Convolution(rir_waveform_pb, sample_rate=rir_sr)
        board = Pedalboard([convolution])
        output_audio_convolved = board(segment_audio_pb, sample_rate=target_sr)
        sf.write(output_audio_path_str, output_audio_convolved, target_sr)
        if progress_callback: 
            progress_callback(100, "Specific RIR application complete.")
        self.log_status(f"Segment processed with specific RIR: {output_audio_path_str}")

# --- Main Application Execution ---
if __name__ == "__main__":
    app = QApplication(sys.argv)
    main_window = MainWindow()
    main_window.show()
    sys.exit(app.exec())