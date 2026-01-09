"""
Data cleaning and segmentation for TTS dataset
Splits audio into short utterances with corresponding transcripts
"""

import os
import re
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

import numpy as np
from loguru import logger
from tqdm import tqdm

from ..utils.config import load_config, ensure_directories
from ..utils.audio import (
    load_audio,
    save_audio,
    normalize_audio,
    reduce_noise,
    calculate_snr,
    check_clipping,
    apply_fade,
)
from ..transcription.whisper_transcriber import Transcript, TranscriptSegment


@dataclass
class CleanedSegment:
    """A cleaned and validated audio segment."""
    audio_path: str
    text: str
    duration: float
    start_time: float
    end_time: float
    source_file: str
    segment_id: str
    quality_score: float = 1.0
    
    def is_valid(self) -> bool:
        """Check if segment meets quality criteria."""
        return self.quality_score >= 0.5


class DataCleaner:
    """Clean and segment audio data for TTS training."""
    
    def __init__(self, config: Optional[dict] = None):
        """
        Initialize the cleaner.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config or load_config()
        
        # Audio settings
        audio_config = self.config.get("audio", {})
        self.sample_rate = audio_config.get("sample_rate", 22050)
        self.min_duration = audio_config.get("min_segment_duration", 3.0)
        self.max_duration = audio_config.get("max_segment_duration", 10.0)
        
        # Cleaning settings
        cleaning_config = self.config.get("cleaning", {})
        self.min_snr = cleaning_config.get("min_snr_db", 10)
        self.max_clipping = cleaning_config.get("max_clipping_ratio", 0.01)
        self.min_text_length = cleaning_config.get("min_text_length", 5)
        self.max_text_length = cleaning_config.get("max_text_length", 200)
        self.normalize_text = cleaning_config.get("normalize_text", True)
        self.apply_noise_reduction = self.config.get("audio", {}).get("noise_reduction", {}).get("enabled", True)
        
        # Paths
        self.output_dir = Path(self.config["paths"]["wavs"])
        ensure_directories(self.config)
    
    def process_transcript(
        self,
        transcript: Transcript,
        audio_path: Optional[str] = None
    ) -> List[CleanedSegment]:
        """
        Process a transcript and extract clean segments.
        
        Args:
            transcript: Transcript object with segments
            audio_path: Path to source audio (uses transcript.audio_path if None)
            
        Returns:
            List of cleaned segments
        """
        audio_path = audio_path or transcript.audio_path
        logger.info(f"Processing: {audio_path}")
        
        # Load full audio
        audio, sr = load_audio(audio_path, target_sr=self.sample_rate)
        
        cleaned_segments = []
        source_name = Path(audio_path).stem
        
        # Process each transcript segment
        for seg in tqdm(transcript.segments, desc="Processing segments", leave=False):
            result = self._process_segment(audio, sr, seg, source_name)
            if result:
                cleaned_segments.append(result)
        
        # Merge short segments if beneficial
        cleaned_segments = self._merge_short_segments(cleaned_segments, audio, sr)
        
        logger.info(f"Extracted {len(cleaned_segments)} valid segments from {audio_path}")
        return cleaned_segments
    
    def _process_segment(
        self,
        audio: np.ndarray,
        sample_rate: int,
        segment: TranscriptSegment,
        source_name: str
    ) -> Optional[CleanedSegment]:
        """Process a single transcript segment."""
        # Extract audio segment
        start_sample = int(segment.start * sample_rate)
        end_sample = int(segment.end * sample_rate)
        segment_audio = audio[start_sample:end_sample]
        
        duration = len(segment_audio) / sample_rate
        
        # Check duration constraints
        if duration < self.min_duration or duration > self.max_duration:
            return None
        
        # Clean and validate text
        text = self._clean_text(segment.text)
        if not self._validate_text(text):
            return None
        
        # Quality checks
        quality_score = self._calculate_quality_score(segment_audio, sample_rate)
        if quality_score < 0.5:
            return None
        
        # Apply audio processing
        if self.apply_noise_reduction:
            segment_audio = reduce_noise(
                segment_audio,
                sample_rate,
                prop_decrease=self.config.get("audio", {}).get("noise_reduction", {}).get("prop_decrease", 0.75)
            )
        
        segment_audio = normalize_audio(segment_audio)
        segment_audio = apply_fade(segment_audio, sample_rate)
        
        # Generate segment ID
        segment_id = f"{source_name}_{segment.id:04d}"
        output_path = self.output_dir / f"{segment_id}.wav"
        
        # Save segment
        save_audio(segment_audio, str(output_path), sample_rate, normalize=False)
        
        return CleanedSegment(
            audio_path=str(output_path),
            text=text,
            duration=duration,
            start_time=segment.start,
            end_time=segment.end,
            source_file=source_name,
            segment_id=segment_id,
            quality_score=quality_score
        )
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize Japanese text."""
        # Remove extra whitespace
        text = " ".join(text.split())
        
        # Remove special characters but keep Japanese punctuation
        text = re.sub(r'[\[\]\(\)\{\}]', '', text)
        
        # Normalize Japanese punctuation
        if self.normalize_text:
            text = text.replace('。。', '。')
            text = text.replace('、、', '、')
            text = text.replace('！！', '！')
            text = text.replace('？？', '？')
        
        # Remove leading/trailing punctuation (but keep internal)
        text = text.strip('。、！？ ')
        
        return text.strip()
    
    def _validate_text(self, text: str) -> bool:
        """Validate text meets requirements."""
        if len(text) < self.min_text_length:
            return False
        
        if len(text) > self.max_text_length:
            return False
        
        # Check for meaningful content (not just punctuation)
        japanese_chars = re.findall(r'[\u3040-\u309F\u30A0-\u30FF\u4E00-\u9FFF]', text)
        if len(japanese_chars) < 2:
            return False
        
        return True
    
    def _calculate_quality_score(
        self,
        audio: np.ndarray,
        sample_rate: int
    ) -> float:
        """Calculate audio quality score (0-1)."""
        score = 1.0
        
        # Check SNR
        snr = calculate_snr(audio, sample_rate)
        if snr < self.min_snr:
            score *= 0.5
        elif snr > self.min_snr * 2:
            score *= 1.0
        else:
            score *= (snr / (self.min_snr * 2))
        
        # Check clipping
        clipping = check_clipping(audio)
        if clipping > self.max_clipping:
            score *= 0.3
        elif clipping > 0:
            score *= (1.0 - clipping * 10)
        
        # Check for DC offset
        dc_offset = abs(np.mean(audio))
        if dc_offset > 0.1:
            score *= 0.8
        
        return max(0.0, min(1.0, score))
    
    def _merge_short_segments(
        self,
        segments: List[CleanedSegment],
        audio: np.ndarray,
        sample_rate: int
    ) -> List[CleanedSegment]:
        """Merge consecutive short segments if beneficial."""
        if len(segments) < 2:
            return segments
        
        merged = []
        i = 0
        
        while i < len(segments):
            current = segments[i]
            
            # Check if current segment is short and can be merged
            if current.duration < self.min_duration * 1.5 and i + 1 < len(segments):
                next_seg = segments[i + 1]
                combined_duration = current.duration + next_seg.duration
                
                # Check if merging makes sense
                if (combined_duration <= self.max_duration and 
                    next_seg.start_time - current.end_time < 0.5):  # Small gap
                    
                    # Merge segments
                    merged_text = current.text + " " + next_seg.text
                    
                    if self._validate_text(merged_text):
                        # Extract and save merged audio
                        start_sample = int(current.start_time * sample_rate)
                        end_sample = int(next_seg.end_time * sample_rate)
                        merged_audio = audio[start_sample:end_sample]
                        
                        merged_audio = normalize_audio(merged_audio)
                        merged_audio = apply_fade(merged_audio, sample_rate)
                        
                        merged_id = f"{current.source_file}_merged_{len(merged):04d}"
                        output_path = self.output_dir / f"{merged_id}.wav"
                        save_audio(merged_audio, str(output_path), sample_rate, normalize=False)
                        
                        merged.append(CleanedSegment(
                            audio_path=str(output_path),
                            text=merged_text,
                            duration=combined_duration,
                            start_time=current.start_time,
                            end_time=next_seg.end_time,
                            source_file=current.source_file,
                            segment_id=merged_id,
                            quality_score=(current.quality_score + next_seg.quality_score) / 2
                        ))
                        
                        i += 2
                        continue
            
            merged.append(current)
            i += 1
        
        return merged
    
    def process_batch(
        self,
        transcripts: List[Transcript],
        audio_paths: Optional[List[str]] = None
    ) -> List[CleanedSegment]:
        """
        Process multiple transcripts.
        
        Args:
            transcripts: List of Transcript objects
            audio_paths: Optional list of audio paths
            
        Returns:
            All cleaned segments
        """
        all_segments = []
        
        for i, transcript in enumerate(tqdm(transcripts, desc="Processing transcripts")):
            audio_path = audio_paths[i] if audio_paths else None
            segments = self.process_transcript(transcript, audio_path)
            all_segments.extend(segments)
        
        logger.info(f"Total cleaned segments: {len(all_segments)}")
        return all_segments


class SegmentFilter:
    """Additional filtering for segments."""
    
    def __init__(self, config: Optional[dict] = None):
        self.config = config or load_config()
    
    def filter_by_duration(
        self,
        segments: List[CleanedSegment],
        min_duration: float = 3.0,
        max_duration: float = 10.0
    ) -> List[CleanedSegment]:
        """Filter segments by duration."""
        return [s for s in segments if min_duration <= s.duration <= max_duration]
    
    def filter_by_quality(
        self,
        segments: List[CleanedSegment],
        min_quality: float = 0.7
    ) -> List[CleanedSegment]:
        """Filter segments by quality score."""
        return [s for s in segments if s.quality_score >= min_quality]
    
    def filter_duplicates(
        self,
        segments: List[CleanedSegment],
        similarity_threshold: float = 0.9
    ) -> List[CleanedSegment]:
        """Remove segments with very similar text."""
        unique = []
        seen_texts = set()
        
        for seg in segments:
            # Simple deduplication by exact match
            normalized = seg.text.lower().replace(" ", "")
            if normalized not in seen_texts:
                seen_texts.add(normalized)
                unique.append(seg)
        
        return unique


def main():
    """Main entry point for data cleaning."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Clean and segment audio data")
    parser.add_argument(
        "--transcripts-dir",
        type=str,
        required=True,
        help="Directory containing transcript JSON files"
    )
    parser.add_argument(
        "--audio-dir",
        type=str,
        help="Directory containing source audio files"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        help="Output directory for cleaned segments"
    )
    parser.add_argument(
        "--min-duration",
        type=float,
        default=3.0,
        help="Minimum segment duration"
    )
    parser.add_argument(
        "--max-duration",
        type=float,
        default=10.0,
        help="Maximum segment duration"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    from ..utils.config import setup_logging
    setup_logging("INFO")
    
    # Load config
    config = load_config()
    if args.output_dir:
        config["paths"]["wavs"] = args.output_dir
    config["audio"]["min_segment_duration"] = args.min_duration
    config["audio"]["max_segment_duration"] = args.max_duration
    
    # Load transcripts
    transcript_dir = Path(args.transcripts_dir)
    transcript_files = list(transcript_dir.glob("*.json"))
    
    transcripts = []
    audio_paths = []
    
    for tf in transcript_files:
        transcript = Transcript.load(str(tf))
        transcripts.append(transcript)
        
        # Find corresponding audio
        if args.audio_dir:
            audio_path = Path(args.audio_dir) / f"{tf.stem}.wav"
            if audio_path.exists():
                audio_paths.append(str(audio_path))
            else:
                audio_paths.append(transcript.audio_path)
        else:
            audio_paths.append(transcript.audio_path)
    
    # Process
    cleaner = DataCleaner(config)
    segments = cleaner.process_batch(transcripts, audio_paths)
    
    # Apply additional filtering
    filter = SegmentFilter(config)
    segments = filter.filter_by_quality(segments, min_quality=0.6)
    segments = filter.filter_duplicates(segments)
    
    logger.info(f"Final segment count: {len(segments)}")
    
    # Print summary
    total_duration = sum(s.duration for s in segments)
    logger.info(f"Total audio duration: {total_duration/60:.2f} minutes")


if __name__ == "__main__":
    main()
