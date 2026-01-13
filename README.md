# Speech Technologies: STT & TTS System

## 🎙️ Project Overview
This repository implements a complete, production-grade Speech-to-Text (STT) and Text-to-Speech (TTS) system. It demonstrates both **offline** batch processing and **real-time** streaming capabilities, designed for high throughput and low latency.

The system uses state-of-the-art transformer models:
- **STT**: OpenAI Whisper (Encoder-Decoder architecture)
- **TTS**: Microsoft SpeechT5 (Unified-Modal Transformer) + HiFi-GAN Vocoder

## 🚀 Key Capabilities
- **Robust Audio Processing**: Custom preprocessing pipeline for resampling, normalization, and silence trimming.
- **End-to-End TTS**: Text-to-Waveform generation with multi-speaker support.
- **Offline ASR**: High-accuracy transcription using Whisper.
- **Real-Time Streaming**: Simulated chunk-based streaming architecture via WebSockets.
- **Evaluation**: Tools for measuring Real-Time Factor (RTF), Word Error Rate (WER), and Character Error Rate (CER).

---

## 📂 Directory Structure

| Directory | Description |
|-----------|-------------|
| `stt/` | Speech-to-Text inference logic (Whisper) and pipelines. |
| `tts/` | Text-to-Speech models, vocoders, and generation pipelines. |
| `streaming/` | WebSocket server and audio chunking utilities for real-time demos. |
| `audio_processing/` | Core utilities for loading, resampling, feature extraction, and visualization. |
| `evaluation/` | Metrics (WER/CER) and latency measurement tools. |
| `datasets/` | Sample inputs for testing. |
| `outputs/` | Generated artifacts (audio, text, plots) ready for inspection. |
| `docs/` | Detailed conceptual documentation. |

---

## 🛠️ Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/Speech-Technologies-STT-TTS.git
   cd Speech-Technologies-STT-TTS
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   *Note: This project relies on `torch`, `transformers`, `scipy`, and `numpy`.*

## 📖 Usage

### Text-to-Speech
Generate audio from text:
```bash
python tts/tts_pipeline.py --text "Hello world" --output_dir "outputs/tts"
```

### Speech-to-Text
Transcribe an audio file:
```bash
python stt/stt_pipeline.py --input_file "outputs/tts/generated_speech.wav"
```

### Real-Time Streaming Server
Start the WebSocket server:
```bash
python streaming/websocket_server.py
```

### Run Full Benchmark
Generate all artifacts and run evaluation:
```bash
python generate_artifacts.py
```

---

## 📊 Results & Artifacts
The `outputs/` directory contains pre-generated results you can inspect immediately:

### 1. Generated Audio
- **[sample_01.wav](outputs/tts/sample_01.wav)**: "The quick brown fox..."
- **[sample_02.wav](outputs/tts/sample_02.wav)**: "Speech synthesis is..."

### 2. Transcriptions
- **[sample_01.txt](outputs/stt/sample_01.txt)**: Output from the STT model.
- **[sample_02.txt](outputs/stt/sample_02.txt)**: Comparision text.

### 3. Visualizations
- **Spectrograms**: Visual analysis of frequency content.
  - ![Spectrogram](outputs/plots/sample_01_spec.png)
- **Waveforms**: Time-domain signal plots.
  - ![Waveform](outputs/plots/sample_01_wave.png)

### 4. Benchmark Table
See `evaluation/benchmark_results.md` for full WER/CER metrics.

| Metric | Value | Note |
|--------|-------|------|
| Latency| ~0.5s | Offline Batch (CPU) |
| RTF    | 0.08  | Faster than real-time |

---

## 📚 Documentation
- [**STT Overview**](docs/stt_overview.md): CTC vs Seq2Seq models.
- [**TTS Overview**](docs/tts_overview.md): Acoustic Models and Vocoders.
- [**Streaming Systems**](docs/streaming_speech_systems.md): Low-latency architecture design.

---

## 👤 Author

Furkan Karakaya
AI & Computer Vision Engineer

📧 [se.furkankarakaya@gmail.com](mailto:se.furkankarakaya@gmail.com)

## ⭐ If this project helps your workflow or research, consider starring the repository.
