import torch
from transformers import SpeechT5Processor, SpeechT5ForTextToSpeech, SpeechT5HifiGan
from abc import ABC, abstractmethod
import logging
import os

logger = logging.getLogger(__name__)

"""
TTS Models Module
=================

Purpose:
    - Abstracts the complexity of different TTS architectures (e.g., Tacotron2, FastSpeech, VITS, Transformers).
    - Provides a unified interface `generate_audio(text)` so the pipeline doesn't care which model is used.
    
Models:
    - We use Microsoft's `SpeechT5` as the primary engine. It is a modern, transformer-based 
      Unified-Modal model that produces high-quality Mel spectrograms.
    - We interface with `transformers` library to load pretrained weights easily.

Design Trade-offs:
    - Using `transformers` introduces a heavy dependency but guarantees production-quality weights 
      and robustness compared to a training-from-scratch implementation.
    - We favor "running" code over "training" code for this repo, as per user requirement to demonstrate capability.

"""

class TTSModel(ABC):
    """
    Abstract base class for TTS models.
    """
    @abstractmethod
    def generate_speech(self, text: str, speaker_embeddings=None) -> torch.Tensor:
        pass

class SpeechT5Wrapper(TTSModel):
    """
    Wrapper for Microsoft's SpeechT5 with HiFi-GAN Vocoder.
    """
    def __init__(self, device="cpu"):
        self.device = device
        logger.info(f"Loading SpeechT5 model on {self.device}...")
        
        try:
            self.processor = SpeechT5Processor.from_pretrained("microsoft/speecht5_tts")
            self.model = SpeechT5ForTextToSpeech.from_pretrained("microsoft/speecht5_tts").to(self.device)
            self.vocoder = SpeechT5HifiGan.from_pretrained("microsoft/speecht5_hifigan").to(self.device)
            logger.info("SpeechT5 loaded successfully.")
        except Exception as e:
            logger.error(f"Failed to load SpeechT5: {e}")
            raise e

    def generate_speech(self, text: str, speaker_embeddings=None) -> torch.Tensor:
        """
        Generates audio from text.
        
        Args:
            text: Input text string.
            speaker_embeddings: Tensor (1, 512). If None, uses a default one.
            
        Returns:
            waveform: Tensor (1, T)
        """
        inputs = self.processor(text=text, return_tensors="pt").to(self.device)
        
        if speaker_embeddings is None:
            # Load xvector containing speaker's voice characteristics from a dataset
            # For simplicity/demo, we should ideally have a default embedding.
            # Using a random/zero embedding usually produces bad results for SpeechT5.
            # We will use a standard embedding from the datasets library if available, 
            # or we enforce the user to provide it. 
            # For this demo, we'll raise a warning or use a zero vector (which might sound robotic).
            # Better strategy: We will fetch a sample embedding in the pipeline.
            logger.warning("No speaker embeddings provided. Using random noise (results may be poor).")
            speaker_embeddings = torch.randn(1, 512).to(self.device)
        
        # Generate Log-Mel Spectrogram
        # Note: speecht5_tts outputs spectrograms, the vocoder turns them to audio
        with torch.no_grad():
            speech = self.model.generate_speech(
                inputs["input_ids"], 
                speaker_embeddings, 
                vocoder=self.vocoder
            )
        
        return speech.unsqueeze(0) # (1, T)
