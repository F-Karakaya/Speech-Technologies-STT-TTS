import matplotlib.pyplot as plt
import torch
import numpy as np
import os



"""
Visualization Module
====================

Purpose:
    - Provides visual debugging and inspection tools for audio data.
    - Essential for understanding model inputs/outputs and detecting artifacts (clipping, silence, noise).

Data Flow:
    - Input: Tensor (1, Time) or Spectrogram (C, F, T) + Save Path.
    - Processing: Matplotlib plotting with librosa-like enhancements.
    - Output: Saved .png image files.

Design Trade-offs:
    - We save to disk rather than displaying (plt.show) because this code runs in a headless/repo 
      environment where pop-up windows are blocking or invisible.
    - We use standard 'viridis' or 'inferno' colormaps which are perceptually uniform.
"""

def save_waveform_plot(waveform: torch.Tensor, sample_rate: int, save_path: str, title: str = "Waveform"):
    """
    Plots and saves the waveform.
    """
    # Move to CPU and numpy
    if waveform.dim() > 1:
        waveform = waveform[0] # Take first channel
        
    y = waveform.detach().cpu().numpy()
    
    plt.figure(figsize=(10, 4))
    times = np.linspace(0, len(y) / sample_rate, num=len(y))
    plt.plot(times, y)
    plt.title(title)
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.grid(True, alpha=0.5)
    plt.tight_layout()
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.close()

def save_spectrogram_plot(spec: torch.Tensor, save_path: str, title: str = "Mel Spectrogram"):
    """
    Plots and saves the spectrogram.
    Expects (F, T) or (1, F, T) or (C, F, T). 
    """
    if spec.dim() == 3:
        spec = spec[0] # Take first channel
        
    s_db = spec.detach().cpu().numpy()
    
    plt.figure(figsize=(10, 4))
    # origin='lower' is critical for correct frequency orientation
    img = plt.imshow(s_db, aspect='auto', origin='lower', cmap='inferno')
    plt.colorbar(img, format='%+2.0f dB')
    plt.title(title)
    plt.xlabel("Time Frames")
    plt.ylabel("Mel Frequency Bin")
    plt.tight_layout()
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.close()

def save_spectrogram_from_waveform(waveform: torch.Tensor, sample_rate: int, save_path: str, title: str = "Spectrogram"):
    """
    Plots and saves spectrogram directly from waveform using matplotlib.
    """
    if waveform.dim() > 1:
        waveform = waveform[0]
        
    y = waveform.detach().cpu().numpy()
    
    plt.figure(figsize=(10, 4))
    plt.specgram(y, Fs=sample_rate, NFFT=1024, noverlap=512, cmap='inferno')
    plt.title(title)
    plt.xlabel("Time (s)")
    plt.ylabel("Frequency (Hz)")
    plt.tight_layout()
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.close()

