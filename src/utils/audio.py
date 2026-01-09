"""
Audio processing utilities
"""

import os
from pathlib import Path
from typing import Optional, Tuple, List

import numpy as np
import librosa
import soundfile as sf
import noisereduce as nr
from scipy import signal
from loguru import logger


def load_audio(
    file_path: str,
    target_sr: int = 22050,
    mono: bool = True
) -> Tuple[np.ndarray, int]:
    """
    Load audio file and resample if necessary.
    
    Args:
        file_path: Path to audio file
        target_sr: Target sample rate
        mono: Convert to mono if True
        
    Returns:
        Audio data and sample rate
    """
    audio, sr = librosa.load(file_path, sr=target_sr, mono=mono)
    return audio, sr


def save_audio(
    audio: np.ndarray,
    file_path: str,
    sample_rate: int = 22050,
    normalize: bool = True
) -> None:
    """
    Save audio to file.
    
    Args:
        audio: Audio data
        file_path: Output path
        sample_rate: Sample rate
        normalize: Normalize audio before saving
    """
    if normalize:
        audio = normalize_audio(audio)
    
    Path(file_path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(file_path, audio, sample_rate)
    logger.debug(f"Saved audio to {file_path}")


def normalize_audio(audio: np.ndarray, target_db: float = -20.0) -> np.ndarray:
    """
    Normalize audio to target dB level.
    
    Args:
        audio: Input audio
        target_db: Target dB level
        
    Returns:
        Normalized audio
    """
    rms = np.sqrt(np.mean(audio ** 2))
    if rms > 0:
        target_rms = 10 ** (target_db / 20)
        audio = audio * (target_rms / rms)
    
    # Clip to prevent clipping
    audio = np.clip(audio, -1.0, 1.0)
    return audio


def reduce_noise(
    audio: np.ndarray,
    sample_rate: int,
    stationary: bool = True,
    prop_decrease: float = 0.75
) -> np.ndarray:
    """
    Apply noise reduction to audio.
    
    Args:
        audio: Input audio
        sample_rate: Sample rate
        stationary: Use stationary noise reduction
        prop_decrease: Proportion to decrease noise by
        
    Returns:
        Noise-reduced audio
    """
    reduced = nr.reduce_noise(
        y=audio,
        sr=sample_rate,
        stationary=stationary,
        prop_decrease=prop_decrease
    )
    return reduced


def detect_silence(
    audio: np.ndarray,
    sample_rate: int,
    threshold_db: float = -40,
    min_silence_duration: float = 0.5
) -> List[Tuple[float, float]]:
    """
    Detect silence regions in audio.
    
    Args:
        audio: Input audio
        sample_rate: Sample rate
        threshold_db: Silence threshold in dB
        min_silence_duration: Minimum silence duration in seconds
        
    Returns:
        List of (start, end) times for silence regions
    """
    # Convert to dB
    frame_length = int(sample_rate * 0.025)  # 25ms frames
    hop_length = int(sample_rate * 0.010)    # 10ms hop
    
    rms = librosa.feature.rms(y=audio, frame_length=frame_length, hop_length=hop_length)[0]
    db = librosa.amplitude_to_db(rms, ref=np.max)
    
    # Find silence frames
    is_silence = db < threshold_db
    
    # Convert to time segments
    silence_regions = []
    in_silence = False
    start_frame = 0
    
    for i, silent in enumerate(is_silence):
        if silent and not in_silence:
            start_frame = i
            in_silence = True
        elif not silent and in_silence:
            end_frame = i
            start_time = librosa.frames_to_time(start_frame, sr=sample_rate, hop_length=hop_length)
            end_time = librosa.frames_to_time(end_frame, sr=sample_rate, hop_length=hop_length)
            
            if end_time - start_time >= min_silence_duration:
                silence_regions.append((start_time, end_time))
            in_silence = False
    
    return silence_regions


def split_on_silence(
    audio: np.ndarray,
    sample_rate: int,
    min_segment_duration: float = 3.0,
    max_segment_duration: float = 10.0,
    threshold_db: float = -40,
    min_silence_duration: float = 0.3
) -> List[Tuple[np.ndarray, float, float]]:
    """
    Split audio on silence regions.
    
    Args:
        audio: Input audio
        sample_rate: Sample rate
        min_segment_duration: Minimum segment duration
        max_segment_duration: Maximum segment duration
        threshold_db: Silence threshold
        min_silence_duration: Minimum silence duration
        
    Returns:
        List of (audio_segment, start_time, end_time)
    """
    silence_regions = detect_silence(audio, sample_rate, threshold_db, min_silence_duration)
    
    segments = []
    current_start = 0.0
    audio_duration = len(audio) / sample_rate
    
    for silence_start, silence_end in silence_regions:
        # Get the middle of silence as split point
        split_point = (silence_start + silence_end) / 2
        segment_duration = split_point - current_start
        
        if segment_duration >= min_segment_duration:
            if segment_duration <= max_segment_duration:
                # Valid segment
                start_sample = int(current_start * sample_rate)
                end_sample = int(split_point * sample_rate)
                segment = audio[start_sample:end_sample]
                segments.append((segment, current_start, split_point))
                current_start = split_point
            else:
                # Segment too long, need to force split
                while split_point - current_start > max_segment_duration:
                    end_time = current_start + max_segment_duration
                    start_sample = int(current_start * sample_rate)
                    end_sample = int(end_time * sample_rate)
                    segment = audio[start_sample:end_sample]
                    segments.append((segment, current_start, end_time))
                    current_start = end_time
    
    # Handle last segment
    if audio_duration - current_start >= min_segment_duration:
        start_sample = int(current_start * sample_rate)
        segment = audio[start_sample:]
        segments.append((segment, current_start, audio_duration))
    
    return segments


def calculate_snr(audio: np.ndarray, sample_rate: int) -> float:
    """
    Estimate Signal-to-Noise Ratio.
    
    Args:
        audio: Input audio
        sample_rate: Sample rate
        
    Returns:
        Estimated SNR in dB
    """
    # Use energy-based estimation
    frame_length = int(sample_rate * 0.025)
    hop_length = int(sample_rate * 0.010)
    
    rms = librosa.feature.rms(y=audio, frame_length=frame_length, hop_length=hop_length)[0]
    
    # Assume bottom 10% of RMS values represent noise floor
    noise_percentile = np.percentile(rms, 10)
    signal_percentile = np.percentile(rms, 90)
    
    if noise_percentile > 0:
        snr = 20 * np.log10(signal_percentile / noise_percentile)
    else:
        snr = float('inf')
    
    return snr


def check_clipping(audio: np.ndarray, threshold: float = 0.99) -> float:
    """
    Check for audio clipping.
    
    Args:
        audio: Input audio
        threshold: Clipping threshold
        
    Returns:
        Percentage of clipped samples
    """
    clipped = np.sum(np.abs(audio) >= threshold)
    return clipped / len(audio)


def resample_audio(
    audio: np.ndarray,
    orig_sr: int,
    target_sr: int
) -> np.ndarray:
    """
    Resample audio to target sample rate.
    
    Args:
        audio: Input audio
        orig_sr: Original sample rate
        target_sr: Target sample rate
        
    Returns:
        Resampled audio
    """
    if orig_sr == target_sr:
        return audio
    
    return librosa.resample(audio, orig_sr=orig_sr, target_sr=target_sr)


def apply_fade(
    audio: np.ndarray,
    sample_rate: int,
    fade_in_duration: float = 0.01,
    fade_out_duration: float = 0.01
) -> np.ndarray:
    """
    Apply fade in/out to audio.
    
    Args:
        audio: Input audio
        sample_rate: Sample rate
        fade_in_duration: Fade in duration in seconds
        fade_out_duration: Fade out duration in seconds
        
    Returns:
        Audio with fades applied
    """
    fade_in_samples = int(fade_in_duration * sample_rate)
    fade_out_samples = int(fade_out_duration * sample_rate)
    
    audio = audio.copy()
    
    # Fade in
    if fade_in_samples > 0:
        fade_in = np.linspace(0, 1, fade_in_samples)
        audio[:fade_in_samples] *= fade_in
    
    # Fade out
    if fade_out_samples > 0:
        fade_out = np.linspace(1, 0, fade_out_samples)
        audio[-fade_out_samples:] *= fade_out
    
    return audio
