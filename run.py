"""
Quick start script for common operations
"""

import os
import sys
import argparse

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def download_audio():
    """Download audio from YouTube URLs."""
    from src.extraction import YouTubeAudioExtractor
    from src.utils.config import load_config, setup_logging
    
    setup_logging("INFO")
    config = load_config()
    
    extractor = YouTubeAudioExtractor(config)
    urls = extractor.load_urls_from_file("config/video_urls.txt")
    
    if not urls:
        print("No URLs found in config/video_urls.txt")
        print("Please add YouTube URLs to the file, one per line.")
        return
    
    audio_paths = extractor.download_batch(urls)
    print(f"\nDownloaded {len(audio_paths)} audio files to data/raw/")


def transcribe_audio():
    """Transcribe downloaded audio files."""
    from pathlib import Path
    from src.transcription import WhisperTranscriber
    from src.utils.config import load_config, setup_logging
    
    setup_logging("INFO")
    config = load_config()
    
    raw_dir = Path(config["paths"]["raw_audio"])
    audio_files = list(raw_dir.glob("*.wav"))
    
    if not audio_files:
        print(f"No WAV files found in {raw_dir}")
        return
    
    transcriber = WhisperTranscriber(config)
    transcripts = transcriber.transcribe_batch(
        [str(f) for f in audio_files],
        output_dir=config["paths"]["transcripts"]
    )
    
    print(f"\nTranscribed {len(transcripts)} files to data/transcripts/")


def prepare_dataset():
    """Prepare dataset from transcribed audio."""
    import json
    from pathlib import Path
    from src.transcription import Transcript
    from src.cleaning import DataCleaner
    from src.dataset import DatasetPreparer
    from src.utils.config import load_config, setup_logging
    
    setup_logging("INFO")
    config = load_config()
    
    # Load transcripts
    transcript_dir = Path(config["paths"]["transcripts"])
    transcript_files = list(transcript_dir.glob("*.json"))
    
    if not transcript_files:
        print(f"No transcript files found in {transcript_dir}")
        return
    
    transcripts = [Transcript.load(str(f)) for f in transcript_files]
    
    # Clean and segment
    cleaner = DataCleaner(config)
    segments = cleaner.process_batch(transcripts)
    
    # Prepare dataset
    preparer = DatasetPreparer(config)
    stats = preparer.prepare_from_segments(segments)
    
    print("\nDataset Statistics:")
    print(stats)


def start_server(port: int = 8000, model_path: str = None):
    """Start the TTS API server."""
    import uvicorn
    
    if model_path:
        os.environ["TTS_MODEL_PATH"] = model_path
    
    print(f"\nStarting TTS server on http://localhost:{port}")
    print("API docs: http://localhost:{port}/docs")
    
    uvicorn.run(
        "src.api.server:app",
        host="0.0.0.0",
        port=port,
        reload=False
    )


def synthesize(text: str, output: str = "output.wav", model_path: str = None):
    """Synthesize speech from text."""
    from src.inference import TTSInference
    from src.utils.config import load_config, setup_logging
    
    setup_logging("INFO")
    config = load_config()
    
    model_path = model_path or config["training"]["output_dir"]
    
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}")
        print("Please train a model first or specify --model-path")
        return
    
    tts = TTSInference(model_path, config)
    result = tts.synthesize(text)
    result.save(output)
    
    print(f"\nSynthesized audio saved to {output}")
    print(f"Duration: {result.duration:.2f}s")
    print(f"RTF: {result.rtf:.2f}")


def interactive_tts(model_path: str = None):
    """Interactive TTS mode."""
    from src.inference import TTSInference
    from src.utils.config import load_config, setup_logging
    import time
    
    setup_logging("WARNING")  # Reduce noise
    config = load_config()
    
    model_path = model_path or config["training"]["output_dir"]
    
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}")
        return
    
    print("Loading model...")
    tts = TTSInference(model_path, config)
    tts.load_model()
    
    print("\n" + "=" * 50)
    print("Interactive TTS Mode")
    print("Type Japanese text to synthesize")
    print("Commands: /quit, /speed <0.5-2.0>, /temp <0.1-2.0>")
    print("=" * 50 + "\n")
    
    speed = 1.0
    temperature = 0.7
    output_dir = "outputs"
    os.makedirs(output_dir, exist_ok=True)
    
    while True:
        try:
            text = input("Text: ").strip()
            
            if not text:
                continue
            
            if text.startswith("/"):
                parts = text.split()
                cmd = parts[0].lower()
                
                if cmd == "/quit":
                    break
                elif cmd == "/speed" and len(parts) > 1:
                    speed = float(parts[1])
                    print(f"Speed set to {speed}")
                elif cmd == "/temp" and len(parts) > 1:
                    temperature = float(parts[1])
                    print(f"Temperature set to {temperature}")
                else:
                    print("Unknown command")
                continue
            
            result = tts.synthesize(text, speed=speed, temperature=temperature)
            
            filename = f"{output_dir}/tts_{int(time.time())}.wav"
            result.save(filename)
            
            print(f"  → {filename} ({result.duration:.1f}s, RTF: {result.rtf:.2f})")
            
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")


def main():
    parser = argparse.ArgumentParser(
        description="Aichika-chan Voice Cloning Tools",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Download command
    subparsers.add_parser("download", help="Download audio from YouTube URLs")
    
    # Transcribe command
    subparsers.add_parser("transcribe", help="Transcribe downloaded audio")
    
    # Prepare command
    subparsers.add_parser("prepare", help="Prepare training dataset")
    
    # Server command
    server_parser = subparsers.add_parser("server", help="Start TTS API server")
    server_parser.add_argument("--port", type=int, default=8000)
    server_parser.add_argument("--model-path", type=str)
    
    # Synthesize command
    synth_parser = subparsers.add_parser("synth", help="Synthesize speech")
    synth_parser.add_argument("text", type=str, help="Text to synthesize")
    synth_parser.add_argument("--output", "-o", type=str, default="output.wav")
    synth_parser.add_argument("--model-path", type=str)
    
    # Interactive command
    interactive_parser = subparsers.add_parser("interactive", help="Interactive TTS mode")
    interactive_parser.add_argument("--model-path", type=str)
    
    args = parser.parse_args()
    
    if args.command == "download":
        download_audio()
    elif args.command == "transcribe":
        transcribe_audio()
    elif args.command == "prepare":
        prepare_dataset()
    elif args.command == "server":
        start_server(args.port, args.model_path)
    elif args.command == "synth":
        synthesize(args.text, args.output, args.model_path)
    elif args.command == "interactive":
        interactive_tts(args.model_path)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
