"""
Audio extraction from YouTube videos using yt-dlp
Converts to mono WAV at specified sample rate
"""

import os
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

from loguru import logger
from tqdm import tqdm

from ..utils.config import load_config, ensure_directories
from ..utils.audio import load_audio, save_audio, normalize_audio


class YouTubeAudioExtractor:
    """Extract and process audio from YouTube videos."""
    
    def __init__(self, config: Optional[dict] = None):
        """
        Initialize the extractor.
        
        Args:
            config: Configuration dictionary. If None, loads from default.
        """
        self.config = config or load_config()
        self.output_dir = Path(self.config["paths"]["raw_audio"])
        self.sample_rate = self.config["audio"]["sample_rate"]
        
        ensure_directories(self.config)
        
    def load_urls_from_file(self, file_path: str) -> List[str]:
        """
        Load YouTube URLs from a text file.
        
        Args:
            file_path: Path to text file with URLs
            
        Returns:
            List of URLs
        """
        urls = []
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                # Skip comments and empty lines
                if line and not line.startswith("#"):
                    urls.append(line)
        
        logger.info(f"Loaded {len(urls)} URLs from {file_path}")
        return urls
    
    def download_audio(self, url: str, output_name: Optional[str] = None) -> Optional[str]:
        """
        Download audio from a single YouTube video.
        
        Args:
            url: YouTube video URL
            output_name: Optional output filename (without extension)
            
        Returns:
            Path to downloaded audio file, or None if failed
        """
        try:
            # Determine output path
            if output_name:
                output_path = self.output_dir / f"{output_name}.wav"
            else:
                # Let yt-dlp determine the filename
                output_template = self.output_dir / "%(id)s.%(ext)s"
            
            # Build yt-dlp command
            cmd = [
                "yt-dlp",
                "-x",  # Extract audio
                "--audio-format", "wav",
                "--audio-quality", "0",
                "-o", str(output_template) if not output_name else str(output_path).replace(".wav", ".%(ext)s"),
                "--postprocessor-args", f"-ar {self.sample_rate} -ac 1",  # Resample to target SR, mono
                "--no-playlist",  # Don't download playlists
                "--quiet",
                "--progress",
            ]
            
            # Add rate limiting if configured
            if "youtube" in self.config and "rate_limit" in self.config["youtube"]:
                cmd.extend(["-r", self.config["youtube"]["rate_limit"]])
            
            cmd.append(url)
            
            logger.info(f"Downloading: {url}")
            result = subprocess.run(cmd, capture_output=True, text=True)
            
            if result.returncode != 0:
                logger.error(f"Failed to download {url}: {result.stderr}")
                return None
            
            # Find the downloaded file
            if output_name:
                wav_path = output_path
            else:
                # Find the most recently created wav file
                wav_files = list(self.output_dir.glob("*.wav"))
                if not wav_files:
                    logger.error(f"No WAV file found after downloading {url}")
                    return None
                wav_path = max(wav_files, key=lambda p: p.stat().st_mtime)
            
            logger.info(f"Downloaded: {wav_path}")
            return str(wav_path)
            
        except Exception as e:
            logger.error(f"Error downloading {url}: {e}")
            return None
    
    def download_batch(
        self,
        urls: List[str],
        max_workers: int = 2,
        skip_existing: bool = True
    ) -> List[str]:
        """
        Download audio from multiple YouTube videos.
        
        Args:
            urls: List of YouTube URLs
            max_workers: Number of parallel downloads (be careful with rate limiting)
            skip_existing: Skip if file already exists
            
        Returns:
            List of paths to downloaded files
        """
        downloaded_files = []
        
        # Sequential download to be respectful to YouTube
        for url in tqdm(urls, desc="Downloading videos"):
            # Check if already downloaded
            if skip_existing:
                # Extract video ID from URL
                video_id = self._extract_video_id(url)
                if video_id:
                    existing = self.output_dir / f"{video_id}.wav"
                    if existing.exists():
                        logger.info(f"Skipping {video_id}, already exists")
                        downloaded_files.append(str(existing))
                        continue
            
            result = self.download_audio(url)
            if result:
                downloaded_files.append(result)
            
            # Rate limiting between downloads
            if "youtube" in self.config and "sleep_interval" in self.config["youtube"]:
                import time
                time.sleep(self.config["youtube"]["sleep_interval"])
        
        logger.info(f"Successfully downloaded {len(downloaded_files)}/{len(urls)} videos")
        return downloaded_files
    
    def _extract_video_id(self, url: str) -> Optional[str]:
        """Extract video ID from YouTube URL."""
        import re
        
        patterns = [
            r'(?:v=|/)([0-9A-Za-z_-]{11}).*',
            r'(?:embed/)([0-9A-Za-z_-]{11})',
            r'(?:youtu\.be/)([0-9A-Za-z_-]{11})',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, url)
            if match:
                return match.group(1)
        
        return None
    
    def process_downloaded_audio(
        self,
        input_path: str,
        output_path: Optional[str] = None,
        normalize: bool = True,
        reduce_noise: bool = False
    ) -> str:
        """
        Process downloaded audio: resample, convert to mono, normalize.
        
        Args:
            input_path: Path to input audio
            output_path: Path for output (if None, overwrites input)
            normalize: Normalize audio level
            reduce_noise: Apply noise reduction
            
        Returns:
            Path to processed audio
        """
        from ..utils.audio import reduce_noise as apply_noise_reduction
        
        output_path = output_path or input_path
        
        # Load audio
        audio, sr = load_audio(input_path, target_sr=self.sample_rate, mono=True)
        
        # Apply processing
        if reduce_noise:
            audio = apply_noise_reduction(audio, sr)
        
        if normalize:
            audio = normalize_audio(audio)
        
        # Save
        save_audio(audio, output_path, sr, normalize=False)
        
        logger.info(f"Processed: {output_path}")
        return output_path


def main():
    """Main entry point for audio extraction."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Download audio from YouTube videos")
    parser.add_argument(
        "--urls-file",
        type=str,
        default="config/video_urls.txt",
        help="Path to file containing YouTube URLs"
    )
    parser.add_argument(
        "--url",
        type=str,
        help="Single YouTube URL to download"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        help="Output directory for downloaded audio"
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        default=True,
        help="Skip already downloaded files"
    )
    parser.add_argument(
        "--normalize",
        action="store_true",
        default=True,
        help="Normalize audio after download"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    from ..utils.config import setup_logging
    setup_logging("INFO")
    
    # Initialize extractor
    config = load_config()
    if args.output_dir:
        config["paths"]["raw_audio"] = args.output_dir
    
    extractor = YouTubeAudioExtractor(config)
    
    # Download
    if args.url:
        result = extractor.download_audio(args.url)
        if result and args.normalize:
            extractor.process_downloaded_audio(result, normalize=True)
    else:
        urls = extractor.load_urls_from_file(args.urls_file)
        results = extractor.download_batch(urls, skip_existing=args.skip_existing)
        
        if args.normalize:
            for path in tqdm(results, desc="Normalizing audio"):
                extractor.process_downloaded_audio(path, normalize=True)
    
    logger.info("Audio extraction complete!")


if __name__ == "__main__":
    main()
