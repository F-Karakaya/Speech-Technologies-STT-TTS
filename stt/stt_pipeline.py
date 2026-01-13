import argparse
import os
import logging
from whisper_inference import WhisperInference
import sys

# Add parent dir to sys.path to import audio_processing
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from audio_processing.preprocessing import load_and_resample

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

"""
STT Pipeline Script
===================

Purpose:
    - Orchestrates offline transcription of audio files.
    - Loads audio -> Preprocesses -> Transcribes -> Saves Text.

Usage:
    python stt/stt_pipeline.py --input_file "datasets/sample_audio/test.wav" --output_dir "outputs/stt"
"""

def main():
    parser = argparse.ArgumentParser(description="Run STT Pipeline (Offline)")
    parser.add_argument("--input_file", type=str, required=True, help="Path to input .wav file")
    parser.add_argument("--output_dir", type=str, default="outputs/stt", help="Directory to save transcription")
    args = parser.parse_args()

    if not os.path.exists(args.input_file):
        logger.error(f"Input file not found: {args.input_file}")
        return

    # Initialize Engine
    stt_engine = WhisperInference()

    # Load Audio (with preprocessing)
    logger.info(f"Loading and preprocessing {args.input_file}...")
    waveform, sr = load_and_resample(args.input_file, target_sample_rate=16000)

    # Inference
    logger.info("Running transcription...")
    transcription = stt_engine.transcribe(waveform, sr)
    
    logger.info(f"Transcription: {transcription}")

    # Save Output
    os.makedirs(args.output_dir, exist_ok=True)
    base_name = os.path.basename(args.input_file).split('.')[0]
    output_path = os.path.join(args.output_dir, f"{base_name}_transcription.txt")
    
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(transcription)
        
    logger.info(f"Saved transcription to: {output_path}")

if __name__ == "__main__":
    main()
