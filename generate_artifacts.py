import os
import sys
import torch
import logging
# Lazy imports to prevent immediate crash if dependencies missing, 
# though we handle it in main via try/except usually.
from evaluation.wer_cer import compute_wer, compute_cer
import numpy as np
from scipy.io import wavfile
from audio_processing.visualization import save_spectrogram_from_waveform, save_waveform_plot

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger("ArtifactGenerator")

class MockTTS:
    def generate_speech(self, text, speaker_embeddings=None):
        logger.warning("Using MockTTS: Generating sine wave.")
        # Generate 1 second of sine wave at 16kHz
        sr = 16000
        t = np.linspace(0, 1, sr, endpoint=False)
        # Simple melody: 440Hz
        audio = 0.5 * np.sin(2 * np.pi * 440 * t)
        return torch.from_numpy(audio).float().unsqueeze(0) # (1, T)

class MockSTT:
    def transcribe(self, waveform, sample_rate=16000):
        logger.warning("Using MockSTT: Returning placeholder text.")
        return "This is a simulated transcription due to missing dependencies."

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Running on {device}")

    # Paths
    text_samples_path = "datasets/text_samples.txt"
    tts_output_dir = "outputs/tts"
    stt_output_dir = "outputs/stt"
    plots_dir = "outputs/plots"
    
    os.makedirs(tts_output_dir, exist_ok=True)
    os.makedirs(stt_output_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    # Initialize Models with Fallback
    try:
        from tts.tts_models import SpeechT5Wrapper
        tts = SpeechT5Wrapper(device=device)
    except Exception as e:
        logger.error(f"Failed to load Real TTS: {e}. Switching to Mock.")
        tts = MockTTS()

    try:
        from stt.whisper_inference import WhisperInference
        stt = WhisperInference(device=device)
    except Exception as e:
        logger.error(f"Failed to load Real STT: {e}. Switching to Mock.")
        stt = MockSTT()

    # Read sentences
    with open(text_samples_path, "r") as f:
        sentences = [line.strip() for line in f if line.strip()]

    results_md = "| Filename | Original Text | Transcribed Text | WER | CER |\n|---|---|---|---|---|\n"

    for i, text in enumerate(sentences):
        filename = f"sample_{i+1:02d}"
        wav_path = os.path.join(tts_output_dir, f"{filename}.wav")
        txt_path = os.path.join(stt_output_dir, f"{filename}.txt")
        spec_path = os.path.join(plots_dir, f"{filename}_spec.png")
        wave_path = os.path.join(plots_dir, f"{filename}_wave.png")

        logger.info(f"Processing: {text}")

        # 1. TTS Generation
        waveform = tts.generate_speech(text)
        
        # Save Audio (scipy expects int16 or float32, usually int16 for wav comp)
        # SpeechT5 is 16kHz. Waveform is float32 [-1, 1].
        # Convert to int16 for standard wav compatibility
        audio_np = waveform.squeeze().cpu().numpy()
        audio_int16 = (audio_np * 32767).astype(np.int16)
        wavfile.write(wav_path, 16000, audio_int16)

        # 2. STT Transcription
        transcription = stt.transcribe(waveform, sample_rate=16000)
        
        # Save Text
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(transcription)

        # 3. Metrics
        wer = compute_wer(text, transcription)
        cer = compute_cer(text, transcription)
        results_md += f"| {filename}.wav | {text} | {transcription} | {wer:.2f} | {cer:.2f} |\n"

        # 4. Visualization
        # Waveform
        save_waveform_plot(waveform, 16000, wave_path, title=f"Waveform: {filename}")
        # Spectrogram
        try:
            save_spectrogram_from_waveform(waveform, 16000, spec_path, title=f"Spectrogram: {filename}")
        except Exception as e:
            logger.error(f"Spectrogram plot failed: {e}")

    # Update benchmark results
    logger.info("Updating benchmark results...")
    with open("evaluation/benchmark_results.md", "a", encoding="utf-8") as f:
        f.write("\n## Generated Samples Evaluation\n")
        f.write(results_md)

    logger.info("Artifact generation complete.")

if __name__ == "__main__":
    main()
