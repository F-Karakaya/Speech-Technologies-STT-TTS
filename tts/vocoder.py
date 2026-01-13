import torch
from transformers import SpeechT5HifiGan
import logging

"""
Vocoder Module
==============

Purpose:
    - The Vocoder (Voice Coder) is the final stage in a TTS pipeline.
    - Acoustic Models (like Tacotron2 or SpeechT5) usually predict *spectrograms* (frequency domain), 
      not audio waveforms (time domain).
    - The Vocoder's job is to invert this spectrogram back into a waveform, reconstructing phase information.

Types of Vocoders:
    - Griffin-Lim (Legacy): Mathematical, phase estimation. Robotic quality.
    - WaveNet (Deep Learning): Autoregressive, slow but high quality.
    - HiFi-GAN (Modern): GAN-based, non-autoregressive, fast and state-of-the-art quality.
    - WaveGlow: Flow-based.

Implementation:
    - We interface with the HiFi-GAN vocoder provided by Microsoft's SpeechT5 suite.
"""

class Vocoder:
    def __init__(self, device="cpu"):
        self.device = device
        self.model = SpeechT5HifiGan.from_pretrained("microsoft/speecht5_hifigan").to(self.device)

    def spectrogram_to_waveform(self, spectrogram: torch.Tensor) -> torch.Tensor:
        """
        Converts a Mel spectrogram to a waveform.
        
        Args:
            spectrogram: Tensor (Batch, Time, Mels) or compatible shape.
        
        Returns:
            waveform: Tensor (Batch, Time)
        """
        with torch.no_grad():
            audio = self.model(spectrogram)
        return audio
