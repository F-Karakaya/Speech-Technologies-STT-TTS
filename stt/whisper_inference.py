import torch
from transformers import WhisperProcessor, WhisperForConditionalGeneration
import logging

logger = logging.getLogger(__name__)

"""
Whisper Inference Module
========================

Purpose:
    - Implements offline Speech-to-Text using OpenAI's Whisper model.
    - Demonstrates the sequence-to-sequence nature of modern ASR (Automatic Speech Recognition).

Decoding Behavior:
    - Whisper is an Encoder-Decoder Transformer.
    - Encoder: Processes the Log-Mel Spectrogram of the audio into a sequence of hidden states.
    - Decoder: Autoregressively predicts text tokens based on the encoder output and previous tokens.
    - Decoding Strategy: We typically use Beam Search or Greedy Decoding.
        - Greedy: Pick highest probability token at each step. Fast, but can get stuck in loops.
        - Beam Search: Keep track of top-K hypotheses. Better quality, slower.
    - Whisper also performs language detection and task identification (transcribe vs translate) via special tokens.

Design Trade-offs:
    - We use 'openai/whisper-tiny' or 'base' for this repository to ensure it runs on most CPUs/GPUs
      without massive download times or OOM errors.
    - For production, 'medium' or 'large-v3' would be preferred.
"""

class WhisperInference:
    def __init__(self, model_name="openai/whisper-tiny", device="cpu"):
        self.device = device
        self.model_name = model_name
        logger.info(f"Loading Whisper model: {model_name} on {device}...")
        
        try:
            self.processor = WhisperProcessor.from_pretrained(model_name)
            self.model = WhisperForConditionalGeneration.from_pretrained(model_name).to(self.device)
            # Force decoder start token for English transcription
            self.model.config.forced_decoder_ids = self.processor.get_decoder_prompt_ids(language="english", task="transcribe")
            logger.info("Whisper model loaded.")
        except Exception as e:
            logger.error(f"Failed to load Whisper: {e}")
            raise e

    def transcribe(self, waveform: torch.Tensor, sample_rate: int = 16000) -> str:
        """
        Transcribes audio waveform to text.
        
        Args:
            waveform: Tensor (1, Time). Must be 16kHz for Whisper.
            sample_rate: Input sample rate (sanity check).
        
        Returns:
            Transcription string.
        """
        if sample_rate != 16000:
            logger.warning(f"Whisper expects 16000Hz, got {sample_rate}Hz. Ensure preprocessing handled resampling.")

        # Move to device
        waveform = waveform.to(self.device)
        
        # Squeeze channel dim if present for input_features calculation
        if waveform.dim() > 1:
            waveform = waveform.squeeze(0) # (Time,)

        # Feature Extraction (Log-Mel Spectrogram)
        input_features = self.processor(waveform, sampling_rate=16000, return_tensors="pt").input_features.to(self.device)

        # Generate (Decoding)
        # We use greedy decoding here (num_beams=1) for speed in this demo, 
        # but one can set num_beams=5 for better accuracy.
        predicted_ids = self.model.generate(input_features, num_beams=1, max_length=448)

        # Decode tokens to text
        transcription = self.processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
        
        return transcription.strip()
