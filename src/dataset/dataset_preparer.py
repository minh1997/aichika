"""
Dataset preparation for KaniTTS training
Creates metadata.csv and organizes audio files
"""

import os
import csv
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import shutil

import numpy as np
from loguru import logger
from tqdm import tqdm

from ..utils.config import load_config, ensure_directories
from ..utils.audio import load_audio, save_audio, resample_audio
from ..cleaning.data_cleaner import CleanedSegment


@dataclass
class DatasetStats:
    """Statistics for the prepared dataset."""
    total_samples: int
    total_duration_seconds: float
    avg_duration_seconds: float
    min_duration_seconds: float
    max_duration_seconds: float
    total_characters: int
    avg_characters: float
    unique_characters: int
    train_samples: int
    val_samples: int
    test_samples: int
    
    def to_dict(self) -> dict:
        return {
            "total_samples": self.total_samples,
            "total_duration_seconds": self.total_duration_seconds,
            "total_duration_minutes": self.total_duration_seconds / 60,
            "avg_duration_seconds": self.avg_duration_seconds,
            "min_duration_seconds": self.min_duration_seconds,
            "max_duration_seconds": self.max_duration_seconds,
            "total_characters": self.total_characters,
            "avg_characters": self.avg_characters,
            "unique_characters": self.unique_characters,
            "train_samples": self.train_samples,
            "val_samples": self.val_samples,
            "test_samples": self.test_samples,
        }
    
    def __str__(self) -> str:
        return f"""Dataset Statistics:
  Total samples: {self.total_samples}
  Total duration: {self.total_duration_seconds/60:.2f} minutes
  Avg duration: {self.avg_duration_seconds:.2f}s
  Duration range: {self.min_duration_seconds:.2f}s - {self.max_duration_seconds:.2f}s
  Total characters: {self.total_characters}
  Avg characters: {self.avg_characters:.1f}
  Unique characters: {self.unique_characters}
  Train/Val/Test: {self.train_samples}/{self.val_samples}/{self.test_samples}"""


class DatasetPreparer:
    """Prepare dataset for KaniTTS training."""
    
    def __init__(self, config: Optional[dict] = None):
        """
        Initialize the preparer.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config or load_config()
        
        # Paths
        self.wavs_dir = Path(self.config["paths"]["wavs"])
        self.metadata_path = Path(self.config["paths"]["metadata"])
        self.output_dir = self.metadata_path.parent
        
        # Audio settings
        self.sample_rate = self.config["audio"]["sample_rate"]
        
        ensure_directories(self.config)
    
    def prepare_from_segments(
        self,
        segments: List[CleanedSegment],
        train_ratio: float = 0.9,
        val_ratio: float = 0.05,
        test_ratio: float = 0.05,
        shuffle: bool = True,
        random_seed: int = 42
    ) -> DatasetStats:
        """
        Prepare dataset from cleaned segments.
        
        Args:
            segments: List of CleanedSegment objects
            train_ratio: Ratio for training set
            val_ratio: Ratio for validation set
            test_ratio: Ratio for test set
            shuffle: Shuffle segments before splitting
            random_seed: Random seed for reproducibility
            
        Returns:
            Dataset statistics
        """
        logger.info(f"Preparing dataset from {len(segments)} segments")
        
        if shuffle:
            random.seed(random_seed)
            segments = segments.copy()
            random.shuffle(segments)
        
        # Calculate split indices
        n_total = len(segments)
        n_train = int(n_total * train_ratio)
        n_val = int(n_total * val_ratio)
        n_test = n_total - n_train - n_val
        
        train_segments = segments[:n_train]
        val_segments = segments[n_train:n_train + n_val]
        test_segments = segments[n_train + n_val:]
        
        # Create metadata files
        self._create_metadata(train_segments, "train")
        self._create_metadata(val_segments, "val")
        self._create_metadata(test_segments, "test")
        
        # Create combined metadata
        self._create_metadata(segments, "metadata")
        
        # Calculate statistics
        stats = self._calculate_stats(segments, n_train, n_val, n_test)
        
        # Save statistics
        stats_path = self.output_dir / "dataset_stats.json"
        with open(stats_path, "w", encoding="utf-8") as f:
            json.dump(stats.to_dict(), f, indent=2)
        
        logger.info(str(stats))
        return stats
    
    def _create_metadata(
        self,
        segments: List[CleanedSegment],
        split_name: str
    ) -> None:
        """Create metadata CSV file for a split."""
        if split_name == "metadata":
            output_path = self.metadata_path
        else:
            output_path = self.output_dir / f"{split_name}.csv"
        
        with open(output_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, delimiter="|")
            
            for seg in segments:
                # Get relative path to wav file
                wav_name = Path(seg.audio_path).stem
                # Format: filename|text (without extension, KaniTTS format)
                writer.writerow([wav_name, seg.text])
        
        logger.info(f"Created {output_path} with {len(segments)} entries")
    
    def _calculate_stats(
        self,
        segments: List[CleanedSegment],
        n_train: int,
        n_val: int,
        n_test: int
    ) -> DatasetStats:
        """Calculate dataset statistics."""
        durations = [s.duration for s in segments]
        char_counts = [len(s.text) for s in segments]
        all_chars = set("".join(s.text for s in segments))
        
        return DatasetStats(
            total_samples=len(segments),
            total_duration_seconds=sum(durations),
            avg_duration_seconds=np.mean(durations),
            min_duration_seconds=min(durations),
            max_duration_seconds=max(durations),
            total_characters=sum(char_counts),
            avg_characters=np.mean(char_counts),
            unique_characters=len(all_chars),
            train_samples=n_train,
            val_samples=n_val,
            test_samples=n_test
        )
    
    def prepare_from_directory(
        self,
        wavs_dir: str,
        transcripts_file: str,
        **kwargs
    ) -> DatasetStats:
        """
        Prepare dataset from existing directory structure.
        
        Args:
            wavs_dir: Directory containing WAV files
            transcripts_file: Path to transcripts file (one line per file: filename|text)
            **kwargs: Additional arguments passed to prepare_from_segments
            
        Returns:
            Dataset statistics
        """
        wavs_dir = Path(wavs_dir)
        
        # Load transcripts
        segments = []
        with open(transcripts_file, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split("|")
                if len(parts) >= 2:
                    filename = parts[0]
                    text = parts[1]
                    
                    wav_path = wavs_dir / f"{filename}.wav"
                    if wav_path.exists():
                        # Get duration
                        audio, sr = load_audio(str(wav_path), target_sr=self.sample_rate)
                        duration = len(audio) / sr
                        
                        segments.append(CleanedSegment(
                            audio_path=str(wav_path),
                            text=text,
                            duration=duration,
                            start_time=0,
                            end_time=duration,
                            source_file=filename,
                            segment_id=filename
                        ))
        
        return self.prepare_from_segments(segments, **kwargs)
    
    def validate_dataset(self) -> Tuple[bool, List[str]]:
        """
        Validate the prepared dataset.
        
        Returns:
            Tuple of (is_valid, list of error messages)
        """
        errors = []
        
        # Check metadata exists
        if not self.metadata_path.exists():
            errors.append(f"Metadata file not found: {self.metadata_path}")
            return False, errors
        
        # Check all referenced audio files exist
        with open(self.metadata_path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                parts = line.strip().split("|")
                if len(parts) < 2:
                    errors.append(f"Line {i+1}: Invalid format")
                    continue
                
                filename = parts[0]
                wav_path = self.wavs_dir / f"{filename}.wav"
                
                if not wav_path.exists():
                    errors.append(f"Line {i+1}: Audio file not found: {wav_path}")
                    continue
                
                # Check audio is valid
                try:
                    audio, sr = load_audio(str(wav_path))
                    if len(audio) < sr * 0.5:  # Less than 0.5 seconds
                        errors.append(f"Line {i+1}: Audio too short: {wav_path}")
                except Exception as e:
                    errors.append(f"Line {i+1}: Error loading audio: {e}")
        
        is_valid = len(errors) == 0
        if is_valid:
            logger.info("Dataset validation passed!")
        else:
            logger.warning(f"Dataset validation found {len(errors)} errors")
        
        return is_valid, errors
    
    def export_for_kanitts(
        self,
        output_dir: str,
        target_sample_rate: int = 24000  # KaniTTS uses 24kHz
    ) -> str:
        """
        Export dataset in KaniTTS-compatible format.
        
        Args:
            output_dir: Output directory
            target_sample_rate: Target sample rate for KaniTTS
            
        Returns:
            Path to exported dataset
        """
        output_dir = Path(output_dir)
        output_wavs = output_dir / "wavs"
        output_wavs.mkdir(parents=True, exist_ok=True)
        
        # Read metadata
        entries = []
        with open(self.metadata_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split("|")
                if len(parts) >= 2:
                    entries.append((parts[0], parts[1]))
        
        # Process and copy audio files
        new_entries = []
        for filename, text in tqdm(entries, desc="Exporting for KaniTTS"):
            src_path = self.wavs_dir / f"{filename}.wav"
            dst_path = output_wavs / f"{filename}.wav"
            
            if src_path.exists():
                # Resample if needed
                audio, sr = load_audio(str(src_path), target_sr=target_sample_rate)
                save_audio(audio, str(dst_path), target_sample_rate)
                new_entries.append((filename, text))
        
        # Write new metadata
        metadata_path = output_dir / "metadata.csv"
        with open(metadata_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, delimiter="|")
            for filename, text in new_entries:
                writer.writerow([filename, text])
        
        logger.info(f"Exported {len(new_entries)} samples to {output_dir}")
        return str(output_dir)


def main():
    """Main entry point for dataset preparation."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Prepare dataset for KaniTTS")
    parser.add_argument(
        "--segments-file",
        type=str,
        help="JSON file containing cleaned segments"
    )
    parser.add_argument(
        "--wavs-dir",
        type=str,
        help="Directory containing WAV files"
    )
    parser.add_argument(
        "--transcripts",
        type=str,
        help="Transcripts file (filename|text format)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        help="Output directory"
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.9,
        help="Training set ratio"
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Validate existing dataset"
    )
    parser.add_argument(
        "--export-kanitts",
        type=str,
        help="Export to KaniTTS format at specified path"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    from ..utils.config import setup_logging
    setup_logging("INFO")
    
    # Load config
    config = load_config()
    if args.output_dir:
        config["paths"]["metadata"] = os.path.join(args.output_dir, "metadata.csv")
    
    preparer = DatasetPreparer(config)
    
    if args.validate:
        is_valid, errors = preparer.validate_dataset()
        if not is_valid:
            for error in errors[:10]:
                print(f"  - {error}")
        return
    
    if args.export_kanitts:
        preparer.export_for_kanitts(args.export_kanitts)
        return
    
    if args.segments_file:
        # Load segments from JSON
        with open(args.segments_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        segments = [CleanedSegment(**s) for s in data]
        preparer.prepare_from_segments(
            segments,
            train_ratio=args.train_ratio,
            val_ratio=(1 - args.train_ratio) / 2,
            test_ratio=(1 - args.train_ratio) / 2
        )
    elif args.wavs_dir and args.transcripts:
        preparer.prepare_from_directory(
            args.wavs_dir,
            args.transcripts,
            train_ratio=args.train_ratio,
            val_ratio=(1 - args.train_ratio) / 2,
            test_ratio=(1 - args.train_ratio) / 2
        )
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
