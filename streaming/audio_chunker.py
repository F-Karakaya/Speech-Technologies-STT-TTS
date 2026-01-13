import numpy as np
import logging
from typing import Generator, Iterator

logger = logging.getLogger(__name__)

"""
Audio Chunker Module
====================

Purpose:
    - Splits continuous audio streams or large files into fixed-size chunks.
    - Essential for streaming latency management (processing small bits at a time).

Data Flow:
    - Input: Byte stream or large numpy array.
    - Output: Yields small numpy arrays (chunks).
    
Performance:
    - Minimizes memory usage by using generators.
"""

def chunk_audio_generator(audio_data: np.ndarray, chunk_size: int) -> Iterator[np.ndarray]:
    """
    Yields chunks of audio from a numpy array.
    
    Args:
        audio_data: Full audio array.
        chunk_size: Number of samples per chunk.
    """
    total_samples = len(audio_data)
    cursor = 0
    
    while cursor < total_samples:
        yield audio_data[cursor : cursor + chunk_size]
        cursor += chunk_size

class StreamBuffer:
    """
     accumluates bytes/floats until a threshold is reached, then yields.
    """
    def __init__(self, chunk_size: int):
        self.chunk_size = chunk_size
        self.buffer = np.array([], dtype=np.float32)

    def add_data(self, data: np.ndarray) -> Iterator[np.ndarray]:
        """
        Adds data to buffer and yields any complete chunks.
        """
        self.buffer = np.concatenate((self.buffer, data))
        
        while len(self.buffer) >= self.chunk_size:
            yield self.buffer[:self.chunk_size]
            self.buffer = self.buffer[self.chunk_size:]
