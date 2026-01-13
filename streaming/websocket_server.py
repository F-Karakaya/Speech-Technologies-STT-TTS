import asyncio
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
import uvicorn
import logging
import sys
import os
import torch
import numpy as np

# Add parent to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stt.whisper_inference import WhisperInference
from streaming.audio_chunker import StreamBuffer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()

"""
WebSocket Server
================

Purpose:
    - Provides a real-time endpoint for audio streaming.
    - Demonstrates how to handle concurrent connections and processing pipelines.

Protocol:
    - Client connects to `ws://localhost:8000/ws/stt`.
    - Client sends binary audio data (assumed 16kHz float32 or int16).
    - Server responds with JSON `{"text": "transcription...", "latency": 120}`.

Implementation Details:
    - Uses `FastAPI` for async handling.
    - Each connection instantiates a buffering mechanism.
    - Inference logic is blocking in this simple demo, but in production, we'd use a thread pool or async runner.
"""

# Global model loader (load once)
device = "cuda" if torch.cuda.is_available() else "cpu"
logger.info(f"Loading STT model on {device}...")
stt_model = WhisperInference(model_name="openai/whisper-tiny", device=device)
logger.info("Server ready.")

@app.websocket("/ws/stt")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    logger.info("Client connected.")
    
    # 2-second buffer for processing chunks
    buffer = StreamBuffer(chunk_size=16000 * 2) 
    
    try:
        while True:
            # Receive audio bytes
            data = await websocket.receive_bytes()
            
            # Convert bytes to numpy (assuming float32 for simplicity or converting)
            # Users must send raw bytes corresponding to float32 LE
            audio_chunk = np.frombuffer(data, dtype=np.float32)
            
            # Simulate processing loop
            for processable_chunk in buffer.add_data(audio_chunk):
                # Run inference
                # Note: Whisper is synchronous, so we run it directly (blocking event loop briefly)
                # In prod, run_in_executor needed.
                waveform = torch.from_numpy(processable_chunk).unsqueeze(0)
                text = stt_model.transcribe(waveform, sample_rate=16000)
                
                if text: # send if not empty
                    await websocket.send_json({"text": text})
                    logger.info(f"Sent: {text}")

    except WebSocketDisconnect:
        logger.info("Client disconnected")
    except Exception as e:
        logger.error(f"Error: {e}")
        await websocket.close()

if __name__ == "__main__":
    # Run with: uvicorn streaming.websocket_server:app --reload
    uvicorn.run(app, host="0.0.0.0", port=8000)
