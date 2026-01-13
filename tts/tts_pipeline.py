import torch
import numpy as np
import os
import logging
from datasets import load_dataset
from tts_models import SpeechT5Wrapper
import argparse
from scipy.io import wavfile

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

"""
TTS Pipeline Script
===================

Purpose:
    - Orchestrates the full Text-to-Speech generation flow.
    - Loads the model, provides speaker embeddings, generates audio, and saves it.

Usage:
    python tts/tts_pipeline.py --text "Hello world" --output_dir "tts/tts_output_audio"

Components:
    - Model: SpeechT5 (Transformer based)
    - Embeddings: X-Vectors from CMU Arctic dataset (used for speaker cloning capability).
"""

def main():
    parser = argparse.ArgumentParser(description="Run TTS Pipeline")
    parser.add_argument("--text", type=str, default="Speech synthesis is the artificial production of human speech.", help="Text to convert to speech")
    parser.add_argument("--output_dir", type=str, default="tts/tts_output_audio", help="Directory to save output wav files")
    parser.add_argument("--filename", type=str, default="generated_speech.wav", help="Output filename")
    args = parser.parse_args()

    # Device selection
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")

    # Initialize Model
    logger.info("Initializing TTS Model...")
    tts_engine = SpeechT5Wrapper(device=device)

    # Load Speaker Embeddings for Multi-Speaker TTS
    logger.info("Loading speaker embeddings (CMU Arctic xvectors)...")
    try:
        embeddings_dataset = load_dataset("Matthijs/cmu-arctic-xvectors", split="validation")
        speaker_embeddings = torch.tensor(embeddings_dataset[7306]["xvector"]).unsqueeze(0).to(device)
        logger.info("Speaker embeddings loaded successfully.")
    except Exception as e:
        logger.warning(f"Could not load external embeddings: {e}. Using random embeddings.")
        speaker_embeddings = torch.randn(1, 512).to(device)

    # Generation
    logger.info(f"Generating audio for text: '{args.text}'")
    waveform = tts_engine.generate_speech(args.text, speaker_embeddings)

    # Save Output
    os.makedirs(args.output_dir, exist_ok=True)
    output_path = os.path.join(args.output_dir, args.filename)
    
    # Save using scipy
    audio_np = waveform.squeeze().cpu().numpy()
    audio_int16 = (audio_np * 32767).astype(np.int16)
    wavfile.write(output_path, 16000, audio_int16)
    
    logger.info(f"Audio saved to: {output_path}")

if __name__ == "__main__":
    main()
