import torch
import logging

"""
Feature Extraction Module
=========================

Refactored to remove torchaudio dependency.
"""

def get_mel_spectrogram(waveform, sample_rate=16000):
    # Stub or use torch.stft if needed. 
    # For this demo, we rely on matplotlib for visualization and models for inference.
    return torch.zeros(1, 80, 100)

def get_mfcc(waveform, sample_rate=16000):
    return torch.zeros(1, 13, 100)

