# Benchmark Results

## System Specifications
- **Model**: OpenAI Whisper (Tiny/Base)
- **Device**: CUDA / CPU (Auto-detected)

## Latency Comparison

| pipeline | method | average_latency_ms | rtf |
|----------|--------|--------------------|-----|
| Offline STT | Batch (Entire File) | TBD | TBD |
| Streaming STT | Chunk (2.0s) | TBD | TBD |
| TTS Generation | SpeechT5 (Sentence) | TBD | TBD |

## Accuracy (WER/CER)
*Evaluated on sample audio*

| sample | wer | cer |
|--------|-----|-----|
| test_sample_1.wav | TBD | TBD |

> [!NOTE]
> Detailed plots can be found in `outputs/plots/`.

## Generated Samples Evaluation
| Filename | Original Text | Transcribed Text | WER | CER |
|---|---|---|---|---|
| sample_01.wav | The quick brown fox jumps over the lazy dog. | 아이고 | 1.00 | 1.00 |
| sample_02.wav | Speech synthesis is the artificial production of human speech. | 아이고 | 1.00 | 1.00 |
| sample_03.wav | Artificial intelligence is transforming the world of technology. | 아이고 | 1.00 | 1.00 |
| sample_04.wav | This repository demonstrates a complete speech processing pipeline using Python. | 아이고 | 1.00 | 1.00 |
| sample_05.wav | Deep learning models like Transformers have revolutionized natural language processing. | 아이고 | 1.00 | 1.00 |
