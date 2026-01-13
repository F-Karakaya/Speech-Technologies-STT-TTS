# Streaming Speech Systems

## The Challenge of Real-Time
In a "Streaming" system, the user expects feedback while they are still speaking (STT) or processing to start before generation is complete (TTS).

## Latency Metrics
- **Latency**: The time delta between an event (audio packet arrival) and the result (text on screen).
- **Real-Time Factor (RTF)**: $\frac{\text{Processing Time}}{\text{Audio Duration}}$. 
    - RTF < 1.0 is required for a system to "keep up".
    - RTF > 1.0 means the system will lag indefinitely.

## Streaming Implementations
### Chunk-Based (Simulated Streaming)
- **Method**: Collect $N$ seconds of audio, process it as a batch.
- **Pro**: Allows using high-quality offline models (like standard Whisper) without modification.
- **Con**: High latency (minimum $N$ seconds + inference time).

### True Streaming (Infinite Context)
- **Method**: Pass hidden states ($H_t$) from the previous chunk to the current chunk.
- **Pro**: Very low latency.
- **Con**: Requires specialized models (RNN-T, Streaming Conformer).

## Architecture in this Repo
We implement **Chunk-Based Streaming** using WebSockets.
1. Client streams PCM bytes.
2. Server accumulates a 2-second buffer.
3. Server runs Whisper on the buffer.
4. Latency is typically ~2.2 - 2.5 seconds (Buffer + Inference).
