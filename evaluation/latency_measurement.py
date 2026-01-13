import time
import logging
from contextlib import contextmanager

logger = logging.getLogger(__name__)

"""
Latency Measurement Module
==========================

Purpose:
    - Provides utilities to measure Real-Time Factor (RTF) and absolute latency.
    - Essential for benchmarking whether a system can run in real-time (RTF < 1.0).
"""

@contextmanager
def measure_latency(name: str):
    """
    Context manager to measure execution time of a block.
    
    Usage:
        with measure_latency("Inference"):
            model.predict(x)
    """
    start = time.perf_counter()
    yield
    end = time.perf_counter()
    duration_ms = (end - start) * 1000
    logger.info(f"[{name}] Latency: {duration_ms:.2f} ms")

def calculate_rtf(processing_time_s: float, audio_duration_s: float) -> float:
    """
    Calculates Real-Time Factor.
    RTF = Processing Time / Audio Duration.
    RTF < 1.0 means faster than real-time.
    """
    if audio_duration_s == 0:
        return 0.0
    return processing_time_s / audio_duration_s
