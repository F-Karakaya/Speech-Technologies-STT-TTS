# Real-time Speech Streaming Architecture

## Overview
Real-time speech systems differ significantly from offline batch processing. The key constraints are **latency** (time to result) and **throughput** (concurrent streams). This repository demonstrates a classic Client-Server architecture using WebSockets for full-duplex communication.

## Architecture Diagram
```mermaid
graph LR
    Client[Client (Microphone)] -->|Audio Stream (Bytes)| Server[WebSocket Server]
    Server -->|Buffer & Chunk| Buffer[Audio Buffer]
    Buffer -->|Accumulated Window| Model[STT Inference Engine]
    Model -->|Text| Server
    Server -->|JSON Response| Client
```

## Data Flow
1. **Pcm Capture**: Audio is captured at 16kHz (Standard) or 48kHz and resampled.
2. **Transmission**: Raw PCM bytes (Float32 or Int16) are sent via WebSocket.
3. **Buffering**: The server cannot run the model on every byte. We use a **VAD-triggered** or **Fixed-size** buffer.
   - *Current Implementation*: Fixed-size rolling buffer (2 seconds).
4. **Inference**: Once the buffer fills, it is passed to `WhisperInference`.
5. **Response**: The text is returned asynchronously.

## Challenges & Trade-offs
| Challenge | Solution in this Repo | Production Solution |
|-----------|-----------------------|---------------------|
| **Latency** | Fixed 2-second chunks | Streaming Transformers / RNN-T / CTC |
| **Context** | Independent chunks (no history) | KV-Cache, Stateful Decoders |
| **Concurrency** | Single-threaded Loop | Batched Inference Server (Triton) |

## Running the Demo
1. Start the server:
   ```bash
   python streaming/websocket_server.py
   ```
2. Connect a client (e.g., a simple HTML/JS frontend) to `ws://localhost:8000/ws/stt`.
