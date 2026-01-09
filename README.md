# Aichika-chan: Japanese Voice Cloning with KaniTTS

A complete pipeline for creating high-quality Japanese voice clones from YouTube videos, using open-source TTS models and running fully locally on your GPU.

## Features

- 🎬 **YouTube Audio Extraction**: Download and process audio from YouTube videos
- 🎤 **Whisper Transcription**: Generate accurate Japanese transcripts with timestamps
- 🧹 **Data Cleaning**: Automatic segmentation, noise filtering, and quality control
- 🎯 **KaniTTS Fine-tuning**: Train on your custom voice data
- 🚀 **Real-time API**: FastAPI server with WebSocket streaming
- 🔧 **Quality Enhancement**: Post-processing tools for audio improvement

## Requirements

- **GPU**: NVIDIA RTX 3070 or equivalent (12GB+ VRAM recommended)
- **Python**: 3.10+
- **CUDA**: 11.8+
- **FFmpeg**: For audio processing
- **yt-dlp**: For YouTube downloads

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/aichika-chan.git
cd aichika-chan
```

### 2. Create Virtual Environment

```bash
python -m venv venv
.\venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Install Additional Tools

```bash
# FFmpeg (Windows - using chocolatey)
choco install ffmpeg

# yt-dlp
pip install yt-dlp

# CUDA PyTorch (adjust for your CUDA version)
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu118
```

## Project Structure

```
aichika-chan/
├── config/
│   ├── settings.yaml          # Main configuration
│   └── video_urls.txt         # YouTube URLs to process
├── src/
│   ├── extraction/            # YouTube download
│   ├── transcription/         # Whisper transcription
│   ├── cleaning/              # Data cleaning & segmentation
│   ├── dataset/               # Dataset preparation
│   ├── training/              # KaniTTS training
│   ├── inference/             # TTS inference
│   ├── api/                   # FastAPI server
│   ├── enhancement/           # Audio post-processing
│   └── utils/                 # Utility functions
├── data/
│   ├── raw/                   # Downloaded audio
│   ├── processed/             # Processed audio
│   ├── wavs/                  # Segmented audio clips
│   └── transcripts/           # Whisper transcripts
├── checkpoints/               # Model checkpoints
├── pipeline.py                # Main pipeline runner
└── requirements.txt
```

## Quick Start

### 1. Add YouTube URLs

Edit `config/video_urls.txt` with your target speaker's videos:

```
https://www.youtube.com/watch?v=VIDEO_ID_1
https://www.youtube.com/watch?v=VIDEO_ID_2
https://www.youtube.com/watch?v=VIDEO_ID_3
```

### 2. Run Full Pipeline

```bash
python pipeline.py --urls-file config/video_urls.txt
```

### 3. Start TTS API Server

```bash
python -m src.api.server --model-path checkpoints/final --port 8000
```

### 4. Generate Speech

```python
from src.api.client import TTSHTTPClient

client = TTSHTTPClient("http://localhost:8000")
audio = client.synthesize_sync("こんにちは、これはテストです。")

with open("output.wav", "wb") as f:
    f.write(audio)
```

## Step-by-Step Guide

### Step 1: Audio Extraction

Download audio from YouTube videos:

```bash
python pipeline.py --step extract --urls-file config/video_urls.txt
```

Or programmatically:

```python
from src.extraction import YouTubeAudioExtractor

extractor = YouTubeAudioExtractor()
urls = extractor.load_urls_from_file("config/video_urls.txt")
audio_paths = extractor.download_batch(urls)
```

### Step 2: Transcription

Transcribe using Whisper:

```bash
python pipeline.py --step transcribe
```

```python
from src.transcription import WhisperTranscriber

transcriber = WhisperTranscriber()
transcripts = transcriber.transcribe_batch(audio_paths, output_dir="data/transcripts")
```

### Step 3: Data Cleaning

Clean and segment audio:

```bash
python pipeline.py --step clean
```

```python
from src.cleaning import DataCleaner

cleaner = DataCleaner()
segments = cleaner.process_batch(transcripts)
```

### Step 4: Dataset Preparation

Prepare training dataset:

```bash
python pipeline.py --step prepare
```

```python
from src.dataset import DatasetPreparer

preparer = DatasetPreparer()
stats = preparer.prepare_from_segments(segments)
print(stats)
```

### Step 5: Training

Fine-tune KaniTTS:

```bash
python pipeline.py --step train
```

```python
from src.training import KaniTTSTrainer

trainer = KaniTTSTrainer()
trainer.load_model()
train_dataset, val_dataset = trainer.prepare_dataset(
    "data/train.csv",
    "data/val.csv", 
    "data/wavs"
)
model_path = trainer.train(train_dataset, val_dataset)
```

### Step 6: Inference

Generate speech:

```python
from src.inference import TTSInference

tts = TTSInference("checkpoints/final")
output = tts.synthesize("こんにちは！")
output.save("hello.wav")

print(f"Duration: {output.duration:.2f}s")
print(f"RTF: {output.rtf:.2f}")
```

## API Server

### HTTP Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check |
| `/synthesize` | POST | Synthesize and get audio URL |
| `/synthesize/stream` | POST | Synthesize and stream audio |
| `/synthesize/batch` | POST | Batch synthesis |

### Example Request

```bash
curl -X POST http://localhost:8000/synthesize/stream \
  -H "Content-Type: application/json" \
  -d '{"text": "こんにちは", "speed": 1.0}' \
  --output output.wav
```

### WebSocket Streaming

```python
import asyncio
from src.api.client import TTSWebSocketClient

async def main():
    client = TTSWebSocketClient("ws://localhost:8000/ws/synthesize")
    audio = await client.synthesize("こんにちは！")
    
    with open("output.wav", "wb") as f:
        f.write(audio)

asyncio.run(main())
```

## Configuration

Edit `config/settings.yaml` to customize:

```yaml
# Audio settings
audio:
  sample_rate: 22050
  min_segment_duration: 3.0
  max_segment_duration: 10.0

# Whisper settings
whisper:
  model_size: "large-v3"
  language: "ja"

# Training settings
training:
  batch_size: 4
  learning_rate: 1.0e-5
  num_epochs: 100
  mixed_precision: "fp16"

# Inference settings  
inference:
  temperature: 0.7
  speed: 1.0
```

## Quality Improvement Tips

### 1. Data Quality

- Use clean, studio-quality audio when possible
- Remove background music and noise
- Aim for 30-60 minutes of clean speech

### 2. Training

- Start with small learning rate (1e-5)
- Use gradient accumulation for effective batch size of 16+
- Monitor validation loss for overfitting

### 3. Post-Processing

```python
from src.enhancement import AudioEnhancer

enhancer = AudioEnhancer()
enhanced = enhancer.process_pipeline(
    audio,
    denoise=True,
    enhance_clarity=True,
    compress=True
)
```

### 4. Speaker Embeddings

```python
from src.enhancement import SpeakerEmbedding

embedder = SpeakerEmbedding()
reference = embedder.create_reference_embedding(
    ["ref1.wav", "ref2.wav", "ref3.wav"],
    output_path="speaker_embedding.npy"
)
```

## Troubleshooting

### CUDA Out of Memory

- Reduce `batch_size` in config
- Enable `gradient_checkpointing`
- Use `fp16` mixed precision

### Poor Audio Quality

- Check source audio quality
- Increase training epochs
- Adjust `min_snr_db` threshold

### Transcription Errors

- Use `large-v3` Whisper model
- Enable VAD filtering
- Manually review transcripts

## License

This project is for personal/research use. Please respect:
- YouTube's Terms of Service
- Copyright of source content
- KaniTTS model license

## Acknowledgments

- [KaniTTS](https://github.com/nineninesix/kani-tts) - Base TTS model
- [OpenAI Whisper](https://github.com/openai/whisper) - Speech recognition
- [faster-whisper](https://github.com/guillaumekln/faster-whisper) - Fast Whisper implementation
