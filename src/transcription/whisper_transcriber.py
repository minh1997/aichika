"""
Japanese speech transcription using Whisper
Supports both OpenAI Whisper and faster-whisper
"""

import os
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, asdict

import numpy as np
from loguru import logger
from tqdm import tqdm

from ..utils.config import load_config, get_device
from ..utils.audio import load_audio


@dataclass
class TranscriptSegment:
    """A single transcript segment with timing information."""
    id: int
    start: float
    end: float
    text: str
    words: Optional[List[Dict[str, Any]]] = None
    confidence: Optional[float] = None
    
    def duration(self) -> float:
        """Get segment duration in seconds."""
        return self.end - self.start
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)


@dataclass
class Transcript:
    """Complete transcript for an audio file."""
    audio_path: str
    language: str
    segments: List[TranscriptSegment]
    duration: float
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "audio_path": self.audio_path,
            "language": self.language,
            "duration": self.duration,
            "segments": [s.to_dict() for s in self.segments]
        }
    
    def get_full_text(self) -> str:
        """Get the full transcribed text."""
        return " ".join(s.text for s in self.segments)
    
    def save(self, output_path: str) -> None:
        """Save transcript to JSON file."""
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)
    
    @classmethod
    def load(cls, file_path: str) -> "Transcript":
        """Load transcript from JSON file."""
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        segments = [
            TranscriptSegment(**s) for s in data["segments"]
        ]
        
        return cls(
            audio_path=data["audio_path"],
            language=data["language"],
            segments=segments,
            duration=data["duration"]
        )


class WhisperTranscriber:
    """Transcribe Japanese audio using Whisper."""
    
    def __init__(self, config: Optional[dict] = None):
        """
        Initialize the transcriber.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config or load_config()
        whisper_config = self.config.get("whisper", {})
        
        self.model_size = whisper_config.get("model_size", "large-v3")
        self.language = whisper_config.get("language", "ja")
        self.use_faster_whisper = whisper_config.get("use_faster_whisper", True)
        self.compute_type = whisper_config.get("compute_type", "float16")
        self.device = whisper_config.get("device", "cuda")
        self.word_timestamps = whisper_config.get("word_timestamps", True)
        self.vad_filter = whisper_config.get("vad_filter", True)
        
        self.model = None
        
    def load_model(self) -> None:
        """Load the Whisper model."""
        if self.model is not None:
            return
        
        logger.info(f"Loading Whisper model: {self.model_size}")
        
        if self.use_faster_whisper:
            self._load_faster_whisper()
        else:
            self._load_openai_whisper()
        
        logger.info("Whisper model loaded successfully")
    
    def _load_faster_whisper(self) -> None:
        """Load faster-whisper model."""
        from faster_whisper import WhisperModel
        
        self.model = WhisperModel(
            self.model_size,
            device=self.device,
            compute_type=self.compute_type
        )
        self._is_faster_whisper = True
    
    def _load_openai_whisper(self) -> None:
        """Load OpenAI Whisper model."""
        import whisper
        
        self.model = whisper.load_model(self.model_size, device=self.device)
        self._is_faster_whisper = False
    
    def transcribe(
        self,
        audio_path: str,
        language: Optional[str] = None
    ) -> Transcript:
        """
        Transcribe an audio file.
        
        Args:
            audio_path: Path to audio file
            language: Language code (default: ja)
            
        Returns:
            Transcript object with segments
        """
        self.load_model()
        language = language or self.language
        
        logger.info(f"Transcribing: {audio_path}")
        
        if self._is_faster_whisper:
            return self._transcribe_faster_whisper(audio_path, language)
        else:
            return self._transcribe_openai_whisper(audio_path, language)
    
    def _transcribe_faster_whisper(
        self,
        audio_path: str,
        language: str
    ) -> Transcript:
        """Transcribe using faster-whisper."""
        vad_parameters = None
        if self.vad_filter and "vad_parameters" in self.config.get("whisper", {}):
            vad_parameters = self.config["whisper"]["vad_parameters"]
        
        segments_gen, info = self.model.transcribe(
            audio_path,
            language=language,
            word_timestamps=self.word_timestamps,
            vad_filter=self.vad_filter,
            vad_parameters=vad_parameters
        )
        
        segments = []
        for i, seg in enumerate(segments_gen):
            words = None
            if seg.words:
                words = [
                    {
                        "word": w.word,
                        "start": w.start,
                        "end": w.end,
                        "probability": w.probability
                    }
                    for w in seg.words
                ]
            
            segment = TranscriptSegment(
                id=i,
                start=seg.start,
                end=seg.end,
                text=seg.text.strip(),
                words=words,
                confidence=seg.avg_logprob if hasattr(seg, 'avg_logprob') else None
            )
            segments.append(segment)
        
        return Transcript(
            audio_path=audio_path,
            language=info.language,
            segments=segments,
            duration=info.duration
        )
    
    def _transcribe_openai_whisper(
        self,
        audio_path: str,
        language: str
    ) -> Transcript:
        """Transcribe using OpenAI Whisper."""
        result = self.model.transcribe(
            audio_path,
            language=language,
            word_timestamps=self.word_timestamps,
            verbose=False
        )
        
        segments = []
        for i, seg in enumerate(result["segments"]):
            words = None
            if "words" in seg:
                words = [
                    {
                        "word": w["word"],
                        "start": w["start"],
                        "end": w["end"],
                        "probability": w.get("probability")
                    }
                    for w in seg["words"]
                ]
            
            segment = TranscriptSegment(
                id=i,
                start=seg["start"],
                end=seg["end"],
                text=seg["text"].strip(),
                words=words
            )
            segments.append(segment)
        
        # Get audio duration
        audio, sr = load_audio(audio_path)
        duration = len(audio) / sr
        
        return Transcript(
            audio_path=audio_path,
            language=result["language"],
            segments=segments,
            duration=duration
        )
    
    def transcribe_batch(
        self,
        audio_paths: List[str],
        output_dir: Optional[str] = None,
        skip_existing: bool = True
    ) -> List[Transcript]:
        """
        Transcribe multiple audio files.
        
        Args:
            audio_paths: List of audio file paths
            output_dir: Directory to save transcripts
            skip_existing: Skip if transcript already exists
            
        Returns:
            List of Transcript objects
        """
        self.load_model()
        
        transcripts = []
        output_dir = Path(output_dir) if output_dir else None
        
        for audio_path in tqdm(audio_paths, desc="Transcribing"):
            # Check for existing transcript
            if output_dir and skip_existing:
                transcript_path = output_dir / f"{Path(audio_path).stem}.json"
                if transcript_path.exists():
                    logger.info(f"Loading existing transcript: {transcript_path}")
                    transcripts.append(Transcript.load(str(transcript_path)))
                    continue
            
            try:
                transcript = self.transcribe(audio_path)
                transcripts.append(transcript)
                
                # Save transcript
                if output_dir:
                    transcript_path = output_dir / f"{Path(audio_path).stem}.json"
                    transcript.save(str(transcript_path))
                    
            except Exception as e:
                logger.error(f"Error transcribing {audio_path}: {e}")
        
        logger.info(f"Transcribed {len(transcripts)} files")
        return transcripts


def main():
    """Main entry point for transcription."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Transcribe Japanese audio using Whisper")
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Input audio file or directory"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        help="Output directory for transcripts"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="large-v3",
        choices=["tiny", "base", "small", "medium", "large", "large-v2", "large-v3"],
        help="Whisper model size"
    )
    parser.add_argument(
        "--language",
        type=str,
        default="ja",
        help="Language code"
    )
    parser.add_argument(
        "--use-faster-whisper",
        action="store_true",
        default=True,
        help="Use faster-whisper instead of OpenAI whisper"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    from ..utils.config import setup_logging
    setup_logging("INFO")
    
    # Build config
    config = load_config()
    config["whisper"]["model_size"] = args.model
    config["whisper"]["language"] = args.language
    config["whisper"]["use_faster_whisper"] = args.use_faster_whisper
    
    # Initialize transcriber
    transcriber = WhisperTranscriber(config)
    
    # Get input files
    input_path = Path(args.input)
    if input_path.is_file():
        audio_paths = [str(input_path)]
    else:
        audio_paths = [str(p) for p in input_path.glob("*.wav")]
    
    # Set output directory
    output_dir = args.output_dir or config["paths"]["transcripts"]
    
    # Transcribe
    transcripts = transcriber.transcribe_batch(audio_paths, output_dir)
    
    logger.info("Transcription complete!")
    
    # Print summary
    for t in transcripts:
        print(f"\n{t.audio_path}:")
        print(f"  Duration: {t.duration:.2f}s")
        print(f"  Segments: {len(t.segments)}")
        print(f"  Text preview: {t.get_full_text()[:100]}...")


if __name__ == "__main__":
    main()
