# Text-to-Speech (TTS) Overview

## Introduction
TTS systems convert text into natural-sounding speech. This usually involves a two-stage pipeline: **Acoustic Modeling** and **Vocoding**.

## Stage 1: Acoustic Model
- **Goal**: Convert Text (Phonemes) $\to$ Acoustic Features (Mel Spectrogram).
- **Challenges**: Durations (how long to hold a phoneme), intonation (F0 pitch), and alignment.
- **Architectures**:
    - **Tacotron 2**: Recurrent, uses attention for alignment. Robust but can be unstable.
    - **FastSpeech 2**: Non-autoregressive (Transformer), predicts duration/pitch explicitly. Fast and stable.
    - **SpeechT5**: Unified-modal transformer (Text/Speech $\to$ Speech).

## Stage 2: Vocoder
- **Goal**: Convert Mel Spectrogram $\to$ Audio Waveform.
- **Why?**: Spectrograms lack phase information. The vocoder must reconstruct phase to generate a high-fidelity signal.
- **Types**:
    - **Griffin-Lim**: Heuristic, robotic quality.
    - **WaveNet**: Autoregressive, very slow, high quality.
    - **HiFi-GAN**: GAN-based, real-time, high fidelity.

## This Repository
We use **SpeechT5** as the acoustic model and **HiFi-GAN** as the vocoder. This combination offers a modern compromise between speed and naturalness.
