import torch
import logging
import numpy as np
from scipy.io import wavfile
from scipy import signal
from typing import Tuple, Optional

# Configure logging for transparency in processing steps
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

"""
Audio Preprocessing Module
==========================

Purpose:
    - This module handles the raw audio ingestion and signal conditioning required before
      any inference (STT or TTS evaluation) or feature extraction can occur.
    - REFACTOR NOTE: Uses scipy/numpy instead of torchaudio due to environment limitations.

Data Flow:
    - Input: Raw audio file path (str) or raw tensor data.
    - Processing: Resampling -> Channel mixing (mono) -> Normalization -> Silence Trimming.
    - Output: Cleaned pytorch Tensor ready for model consumption.
"""

def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")

def load_and_resample(
    filepath: str, 
    target_sample_rate: int = 16000, 
    device: Optional[torch.device] = None
) -> Tuple[torch.Tensor, int]:
    """
    Loads an audio file and resamples it to the target sample rate.
    Uses scipy.io.wavfile.
    """
    if device is None:
        device = torch.device("cpu")

    try:
        # Load audio using scipy
        original_sample_rate, audio_data = wavfile.read(filepath)
        
        # Convert to float32 [-1, 1]
        if audio_data.dtype == np.int16:
            audio_data = audio_data.astype(np.float32) / 32768.0
        elif audio_data.dtype == np.uint8:
            audio_data = (audio_data.astype(np.float32) - 128) / 128.0
            
        # Handle Stereo -> Mono
        if len(audio_data.shape) > 1:
            audio_data = np.mean(audio_data, axis=1)
            
        # Resample if necessary
        if original_sample_rate != target_sample_rate:
            # Calculate number of samples
            num_samples = int(len(audio_data) * target_sample_rate / original_sample_rate)
            audio_data = signal.resample(audio_data, num_samples)
            logger.info(f"Resampled audio from {original_sample_rate}Hz to {target_sample_rate}Hz")
            
        waveform = torch.from_numpy(audio_data).unsqueeze(0).float().to(device) # (1, T)
        
        return waveform, target_sample_rate

    except Exception as e:
        logger.error(f"Error loading audio file {filepath}: {e}")
        # Return silence if fail, to allow pipeline to continue (though ideally raise)
        raise e

def normalize_waveform(waveform: torch.Tensor, target_level: float = -3.0) -> torch.Tensor:
    """
    Applies peak normalization to the waveform.
    
    Args:
        waveform: Input audio tensor.
        target_level: Target peak level in dB (default -3dB).
    
    Returns:
        Normalized waveform.
    """
    if waveform.abs().max() == 0:
        return waveform
        
    # peak normalization
    # Convert dB to linear scalar: 10^(db/20)
    target_amp = 10 ** (target_level / 20)
    peak_amp = waveform.abs().max()
    
    gain = target_amp / (peak_amp + 1e-8)
    return waveform * gain

def trim_silence(waveform: torch.Tensor, threshold_db: float = -60.0) -> torch.Tensor:
    """
    Trims silence from the beginning and end of the waveform.
    This is simple energy-based trimming.
    
    Args:
        waveform: Input audio tensor.
        threshold_db: Threshold in dB below which is considered silence.
    
    Returns:
        Trimmed waveform.
    """
    # Simple implementation: find first and last sample above threshold
    # Note: torchaudio doesn't have a direct 'trim' like librosa without SOX usage.
    # We implement a basic python-side trim for transparency.
    
    threshold_amp = 10 ** (threshold_db / 20)
    mask = waveform.abs() > threshold_amp
    
    # We assume mono (1, T)
    if mask.sum() == 0:
        return waveform # Return original if all silence to avoid empty tensor crash

    # Find first and last non-silent index
    indices = torch.nonzero(mask[0])
    start_idx = indices[0].item()
    end_idx = indices[-1].item()
    
    return waveform[:, start_idx:end_idx+1]
