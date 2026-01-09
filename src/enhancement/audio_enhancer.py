"""
Audio post-processing and quality enhancement tools
"""

import os
from pathlib import Path
from typing import Optional, List, Tuple

import numpy as np
import librosa
import soundfile as sf
from scipy import signal
from loguru import logger

from ..utils.audio import load_audio, save_audio, normalize_audio


class AudioEnhancer:
    """Post-processing tools for audio quality improvement."""
    
    def __init__(self, sample_rate: int = 22050):
        """
        Initialize enhancer.
        
        Args:
            sample_rate: Target sample rate
        """
        self.sample_rate = sample_rate
    
    def denoise(
        self,
        audio: np.ndarray,
        noise_reduce_amount: float = 0.75,
        stationary: bool = True
    ) -> np.ndarray:
        """
        Apply noise reduction.
        
        Args:
            audio: Input audio
            noise_reduce_amount: Amount of noise reduction (0-1)
            stationary: Use stationary noise reduction
            
        Returns:
            Denoised audio
        """
        import noisereduce as nr
        
        return nr.reduce_noise(
            y=audio,
            sr=self.sample_rate,
            stationary=stationary,
            prop_decrease=noise_reduce_amount
        )
    
    def enhance_clarity(
        self,
        audio: np.ndarray,
        presence_boost_db: float = 2.0,
        high_shelf_freq: float = 8000
    ) -> np.ndarray:
        """
        Enhance speech clarity with subtle EQ.
        
        Args:
            audio: Input audio
            presence_boost_db: dB boost in presence range
            high_shelf_freq: High shelf frequency
            
        Returns:
            Enhanced audio
        """
        # Apply high shelf filter for presence
        nyquist = self.sample_rate / 2
        normalized_freq = high_shelf_freq / nyquist
        
        if normalized_freq >= 1.0:
            return audio
        
        # Simple high shelf using biquad
        gain = 10 ** (presence_boost_db / 20)
        
        # Design filter
        b, a = signal.butter(2, normalized_freq, btype='high')
        
        # Apply filter and mix
        high_freq = signal.filtfilt(b, a, audio)
        enhanced = audio + high_freq * (gain - 1) * 0.5
        
        return np.clip(enhanced, -1.0, 1.0)
    
    def remove_silence(
        self,
        audio: np.ndarray,
        threshold_db: float = -40,
        min_silence_ms: int = 300,
        keep_silence_ms: int = 100
    ) -> np.ndarray:
        """
        Remove long silences from audio.
        
        Args:
            audio: Input audio
            threshold_db: Silence threshold in dB
            min_silence_ms: Minimum silence duration to remove
            keep_silence_ms: Amount of silence to keep
            
        Returns:
            Audio with silences removed
        """
        # Calculate RMS energy
        frame_length = int(self.sample_rate * 0.025)
        hop_length = int(self.sample_rate * 0.010)
        
        rms = librosa.feature.rms(y=audio, frame_length=frame_length, hop_length=hop_length)[0]
        db = librosa.amplitude_to_db(rms, ref=np.max)
        
        # Find non-silent regions
        is_speech = db > threshold_db
        
        # Convert to sample indices
        samples_per_frame = hop_length
        min_silence_samples = int(min_silence_ms * self.sample_rate / 1000)
        keep_samples = int(keep_silence_ms * self.sample_rate / 1000)
        
        # Find regions
        regions = []
        in_speech = False
        start = 0
        
        for i, speech in enumerate(is_speech):
            sample_idx = i * samples_per_frame
            
            if speech and not in_speech:
                start = max(0, sample_idx - keep_samples)
                in_speech = True
            elif not speech and in_speech:
                end = min(len(audio), sample_idx + keep_samples)
                regions.append((start, end))
                in_speech = False
        
        if in_speech:
            regions.append((start, len(audio)))
        
        # Merge close regions
        merged_regions = []
        for start, end in regions:
            if merged_regions and start - merged_regions[-1][1] < min_silence_samples:
                merged_regions[-1] = (merged_regions[-1][0], end)
            else:
                merged_regions.append((start, end))
        
        # Concatenate regions
        if not merged_regions:
            return audio
        
        result = np.concatenate([audio[start:end] for start, end in merged_regions])
        return result
    
    def apply_compression(
        self,
        audio: np.ndarray,
        threshold_db: float = -20,
        ratio: float = 4.0,
        attack_ms: float = 5.0,
        release_ms: float = 50.0
    ) -> np.ndarray:
        """
        Apply dynamic range compression.
        
        Args:
            audio: Input audio
            threshold_db: Compression threshold
            ratio: Compression ratio
            attack_ms: Attack time in ms
            release_ms: Release time in ms
            
        Returns:
            Compressed audio
        """
        # Convert to dB
        eps = 1e-10
        db = 20 * np.log10(np.abs(audio) + eps)
        
        # Calculate gain reduction
        over_threshold = db - threshold_db
        over_threshold = np.maximum(over_threshold, 0)
        
        gain_reduction_db = over_threshold * (1 - 1/ratio)
        
        # Smooth gain reduction (simple envelope follower)
        attack_samples = int(attack_ms * self.sample_rate / 1000)
        release_samples = int(release_ms * self.sample_rate / 1000)
        
        smoothed_gain = np.zeros_like(gain_reduction_db)
        smoothed_gain[0] = gain_reduction_db[0]
        
        for i in range(1, len(gain_reduction_db)):
            if gain_reduction_db[i] > smoothed_gain[i-1]:
                coef = 1 - np.exp(-1 / attack_samples)
            else:
                coef = 1 - np.exp(-1 / release_samples)
            
            smoothed_gain[i] = smoothed_gain[i-1] + coef * (gain_reduction_db[i] - smoothed_gain[i-1])
        
        # Apply gain reduction
        gain = 10 ** (-smoothed_gain / 20)
        compressed = audio * gain
        
        return compressed
    
    def apply_limiter(
        self,
        audio: np.ndarray,
        ceiling_db: float = -0.5
    ) -> np.ndarray:
        """
        Apply brick-wall limiter.
        
        Args:
            audio: Input audio
            ceiling_db: Maximum output level in dB
            
        Returns:
            Limited audio
        """
        ceiling = 10 ** (ceiling_db / 20)
        
        # Find peaks
        peak = np.max(np.abs(audio))
        
        if peak > ceiling:
            audio = audio * (ceiling / peak)
        
        return audio
    
    def process_pipeline(
        self,
        audio: np.ndarray,
        denoise: bool = True,
        enhance_clarity: bool = True,
        compress: bool = True,
        limit: bool = True,
        normalize: bool = True
    ) -> np.ndarray:
        """
        Apply full processing pipeline.
        
        Args:
            audio: Input audio
            denoise: Apply noise reduction
            enhance_clarity: Apply clarity enhancement
            compress: Apply compression
            limit: Apply limiting
            normalize: Apply normalization
            
        Returns:
            Processed audio
        """
        if denoise:
            audio = self.denoise(audio)
        
        if enhance_clarity:
            audio = self.enhance_clarity(audio)
        
        if compress:
            audio = self.apply_compression(audio)
        
        if normalize:
            audio = normalize_audio(audio, target_db=-16)
        
        if limit:
            audio = self.apply_limiter(audio)
        
        return audio


class SpeakerEmbedding:
    """Extract and manage speaker embeddings for voice conditioning."""
    
    def __init__(self, model_name: str = "speechbrain/spkrec-ecapa-voxceleb"):
        """
        Initialize speaker embedding extractor.
        
        Args:
            model_name: Pre-trained speaker recognition model
        """
        self.model_name = model_name
        self.model = None
    
    def load_model(self) -> None:
        """Load the speaker embedding model."""
        try:
            from speechbrain.inference.speaker import SpeakerRecognition
            
            self.model = SpeakerRecognition.from_hparams(
                source=self.model_name,
                savedir=f"./cache/speaker_embedding"
            )
            logger.info("Speaker embedding model loaded")
            
        except ImportError:
            logger.warning("SpeechBrain not installed. Install with: pip install speechbrain")
            self.model = None
    
    def extract_embedding(self, audio_path: str) -> Optional[np.ndarray]:
        """
        Extract speaker embedding from audio.
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Speaker embedding vector
        """
        if self.model is None:
            self.load_model()
        
        if self.model is None:
            return None
        
        embedding = self.model.encode_batch(
            self.model.load_audio(audio_path)
        )
        
        return embedding.squeeze().cpu().numpy()
    
    def compute_similarity(
        self,
        embedding1: np.ndarray,
        embedding2: np.ndarray
    ) -> float:
        """
        Compute cosine similarity between embeddings.
        
        Args:
            embedding1: First embedding
            embedding2: Second embedding
            
        Returns:
            Similarity score (0-1)
        """
        dot_product = np.dot(embedding1, embedding2)
        norm1 = np.linalg.norm(embedding1)
        norm2 = np.linalg.norm(embedding2)
        
        return dot_product / (norm1 * norm2)
    
    def create_reference_embedding(
        self,
        audio_paths: List[str],
        output_path: Optional[str] = None
    ) -> np.ndarray:
        """
        Create average reference embedding from multiple samples.
        
        Args:
            audio_paths: List of audio files
            output_path: Path to save embedding
            
        Returns:
            Average embedding
        """
        embeddings = []
        
        for path in audio_paths:
            embedding = self.extract_embedding(path)
            if embedding is not None:
                embeddings.append(embedding)
        
        if not embeddings:
            raise ValueError("Could not extract any embeddings")
        
        avg_embedding = np.mean(embeddings, axis=0)
        
        # Normalize
        avg_embedding = avg_embedding / np.linalg.norm(avg_embedding)
        
        if output_path:
            np.save(output_path, avg_embedding)
            logger.info(f"Saved reference embedding to {output_path}")
        
        return avg_embedding


class DataAugmenter:
    """Audio data augmentation for training improvement."""
    
    def __init__(self, sample_rate: int = 22050):
        """
        Initialize augmenter.
        
        Args:
            sample_rate: Audio sample rate
        """
        self.sample_rate = sample_rate
    
    def speed_perturb(
        self,
        audio: np.ndarray,
        speed_factor: float
    ) -> np.ndarray:
        """
        Change audio speed without changing pitch.
        
        Args:
            audio: Input audio
            speed_factor: Speed factor (>1 = faster, <1 = slower)
            
        Returns:
            Speed-adjusted audio
        """
        return librosa.effects.time_stretch(audio, rate=speed_factor)
    
    def pitch_shift(
        self,
        audio: np.ndarray,
        semitones: float
    ) -> np.ndarray:
        """
        Shift pitch by semitones.
        
        Args:
            audio: Input audio
            semitones: Number of semitones to shift
            
        Returns:
            Pitch-shifted audio
        """
        return librosa.effects.pitch_shift(
            audio,
            sr=self.sample_rate,
            n_steps=semitones
        )
    
    def volume_perturb(
        self,
        audio: np.ndarray,
        db_change: float
    ) -> np.ndarray:
        """
        Change volume by dB amount.
        
        Args:
            audio: Input audio
            db_change: dB change (positive = louder)
            
        Returns:
            Volume-adjusted audio
        """
        factor = 10 ** (db_change / 20)
        return np.clip(audio * factor, -1.0, 1.0)
    
    def add_reverb(
        self,
        audio: np.ndarray,
        room_scale: float = 0.3,
        damping: float = 0.5
    ) -> np.ndarray:
        """
        Add simple reverb effect.
        
        Args:
            audio: Input audio
            room_scale: Room size (0-1)
            damping: High frequency damping (0-1)
            
        Returns:
            Audio with reverb
        """
        # Simple comb filter reverb
        delay_samples = int(room_scale * 0.1 * self.sample_rate)
        decay = 0.5 * (1 - damping)
        
        output = audio.copy()
        for i in range(delay_samples, len(audio)):
            output[i] += output[i - delay_samples] * decay
        
        # Normalize
        return output / np.max(np.abs(output))
    
    def augment_sample(
        self,
        audio: np.ndarray,
        speed_range: Tuple[float, float] = (0.9, 1.1),
        volume_range: Tuple[float, float] = (-3, 3),
        pitch_range: Tuple[float, float] = (-1, 1)
    ) -> np.ndarray:
        """
        Apply random augmentation to audio.
        
        Args:
            audio: Input audio
            speed_range: Range for speed perturbation
            volume_range: Range for volume perturbation (dB)
            pitch_range: Range for pitch shift (semitones)
            
        Returns:
            Augmented audio
        """
        import random
        
        # Random speed
        speed = random.uniform(*speed_range)
        audio = self.speed_perturb(audio, speed)
        
        # Random volume
        volume = random.uniform(*volume_range)
        audio = self.volume_perturb(audio, volume)
        
        # Random pitch (less often)
        if random.random() < 0.3:
            pitch = random.uniform(*pitch_range)
            audio = self.pitch_shift(audio, pitch)
        
        return audio


def main():
    """Main entry point for audio enhancement."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Audio Enhancement Tools")
    parser.add_argument("--input", type=str, required=True, help="Input audio file")
    parser.add_argument("--output", type=str, required=True, help="Output audio file")
    parser.add_argument("--denoise", action="store_true", help="Apply noise reduction")
    parser.add_argument("--enhance", action="store_true", help="Apply clarity enhancement")
    parser.add_argument("--compress", action="store_true", help="Apply compression")
    parser.add_argument("--full-pipeline", action="store_true", help="Apply full pipeline")
    
    args = parser.parse_args()
    
    # Load audio
    audio, sr = load_audio(args.input)
    
    # Process
    enhancer = AudioEnhancer(sr)
    
    if args.full_pipeline:
        audio = enhancer.process_pipeline(audio)
    else:
        if args.denoise:
            audio = enhancer.denoise(audio)
        if args.enhance:
            audio = enhancer.enhance_clarity(audio)
        if args.compress:
            audio = enhancer.apply_compression(audio)
    
    # Save
    save_audio(audio, args.output, sr)
    logger.info(f"Saved enhanced audio to {args.output}")


if __name__ == "__main__":
    main()
