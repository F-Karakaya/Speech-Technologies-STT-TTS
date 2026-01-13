# Speech-to-Text (ASR) Overview

## Introduction
Automatic Speech Recognition (ASR) is the task of converting spoken language into text. Modern systems generally fall into two categories: **CTC-based** and **Sequence-to-Sequence (Seq2Seq)**.

## 1. CTC (Connectionist Temporal Classification)
- **Concept**: Predicts a character/phoneme for every time frame and then collapses repeated characters and removes blanks.
- **Pros**: Fast, non-autoregressive, good for streaming.
- **Cons**: Conditional independence assumption (output at time `t` depends only on input, not previous outputs) makes it hard to model language context without an external Language Model (LM).
- **Examples**: Wav2Vec2, HuBERT.

## 2. Sequence-to-Sequence (Seq2Seq) / Encoder-Decoder
- **Concept**: 
    - **Encoder**: Processes audio into a high-level representation.
    - **Decoder**: Autoregressively generates token by token, attending to the encoder output.
- **Pros**: Implicitly models language context (doesn't strictly need an external LM), state-of-the-art accuracy.
- **Cons**: Slower (decoding is sequential), harder to stream.
- **Examples**: Whisper, LAS (Listen-Attend-Spell).

## This Repository
We use **OpenAI Whisper**, a Seq2Seq Transformer model trained on 680k hours of data. It performs robustly across accents and background noise but presents challenges for low-latency streaming due to its autoregressive nature.
