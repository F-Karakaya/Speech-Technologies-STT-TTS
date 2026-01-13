import torch
import logging
import time
from typing import Generator
import numpy as np
from whisper_inference import WhisperInference

logger = logging.getLogger(__name__)

"""
Streaming STT Module
====================

Purpose:
    - Simulates or Handles real-time Speech-to-Text.
    - Unlike offline STT where we have the full file, streaming requires processing chunks of audio
      as they arrive.

Trade-offs & Latency:
    - **Latency**: The time between speaking a word and seeing it on screen.
    - **Throughput**: How many audio streams can be processed concurrently.
    - Whisper is NOT natively streaming (it's a global encoder-decoder). 
    - Implementation Strategy: "VAD-triggered Chunking" or "Fixed Window".
        - We use a fixed window strategy here for simplicity: accumulate N seconds of audio, 
          transcribe it, and yield the result.
        - **Latency Source**: We must wait for the chunk to fill (e.g., 2 seconds) + Inference Time.
        - **Context**: Without past context (KV-cache), the model might lose continuity across chunks. 
          Real production systems use "overlapping" windows or stateful decoders.

Usage:
    - Can be used with a microphone input or by mocking a stream from a file.
"""

class StreamingSTT:
    def __init__(self, model_name="openai/whisper-tiny", chunk_duration_s=2.0, sample_rate=16000):
        self.inference_engine = WhisperInference(model_name=model_name)
        self.chunk_samples = int(chunk_duration_s * sample_rate)
        self.sample_rate = sample_rate
        self.buffer = []

    def process_stream(self, audio_generator: Generator[np.ndarray, None, None]):
        """
        Consumes an audio generator, buffers chunks, and runs inference.
        
        Args:
            audio_generator: Yields numpy arrays of audio samples (float32).
        
        Yields:
            (transcription, latency_ms)
        """
        logger.info("Starting Streaming STT...")
        accumulated_audio = np.array([], dtype=np.float32)
        
        for chunk in audio_generator:
            accumulated_audio = np.concatenate((accumulated_audio, chunk))
            
            # If we have enough for a window
            while len(accumulated_audio) >= self.chunk_samples:
                process_chunk = accumulated_audio[:self.chunk_samples]
                accumulated_audio = accumulated_audio[self.chunk_samples:] # Shift buffer
                
                # Tensor conversion
                waveform = torch.from_numpy(process_chunk).float().unsqueeze(0) # (1, T)
                
                # Inference
                start_time = time.time()
                text = self.inference_engine.transcribe(waveform, self.sample_rate)
                end_time = time.time()
                
                latency_ms = (end_time - start_time) * 1000
                
                yield text, latency_ms

        # Process remainder?
        if len(accumulated_audio) > 0:
            # Optionally process the last bit if it's long enough, or just discard/pad
            pass 
