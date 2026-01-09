"""
TTS Inference and Evaluation
Generate speech from text using fine-tuned KaniTTS model
"""

import os
import time
import json
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple, Union
from dataclasses import dataclass

import torch
import numpy as np
from loguru import logger
from tqdm import tqdm

from ..utils.config import load_config, get_device
from ..utils.audio import save_audio, normalize_audio


@dataclass
class TTSOutput:
    """Output from TTS inference."""
    audio: np.ndarray
    sample_rate: int
    text: str
    duration: float
    inference_time: float
    rtf: float  # Real-Time Factor
    
    def save(self, path: str) -> None:
        """Save audio to file."""
        save_audio(self.audio, path, self.sample_rate)


class TTSInference:
    """TTS inference using fine-tuned KaniTTS model."""
    
    def __init__(
        self,
        model_path: str,
        config: Optional[dict] = None,
        device: Optional[str] = None
    ):
        """
        Initialize inference engine.
        
        Args:
            model_path: Path to fine-tuned model
            config: Configuration dictionary
            device: Device to use (cuda/cpu)
        """
        self.model_path = Path(model_path)
        self.config = config or load_config()
        self.device = device or get_device()
        
        # Inference settings
        inf_config = self.config.get("inference", {})
        self.temperature = inf_config.get("temperature", 0.7)
        self.top_k = inf_config.get("top_k", 50)
        self.top_p = inf_config.get("top_p", 0.95)
        self.repetition_penalty = inf_config.get("repetition_penalty", 1.1)
        self.speed = inf_config.get("speed", 1.0)
        self.output_sample_rate = inf_config.get("output_sample_rate", 22050)
        
        self.model = None
        self.tokenizer = None
        self.processor = None
        
    def load_model(self) -> None:
        """Load the fine-tuned model."""
        logger.info(f"Loading model from {self.model_path}")
        
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer, AutoProcessor
            
            self.tokenizer = AutoTokenizer.from_pretrained(
                str(self.model_path),
                trust_remote_code=True
            )
            
            try:
                self.processor = AutoProcessor.from_pretrained(
                    str(self.model_path),
                    trust_remote_code=True
                )
            except Exception:
                logger.warning("No processor found, using tokenizer only")
                self.processor = None
            
            # Load model in appropriate precision
            precision = self.config.get("inference", {}).get("precision", "float16")
            dtype = torch.float16 if precision == "float16" else torch.float32
            
            self.model = AutoModelForCausalLM.from_pretrained(
                str(self.model_path),
                trust_remote_code=True,
                torch_dtype=dtype,
            )
            
            self.model.to(self.device)
            self.model.eval()
            
            logger.info("Model loaded successfully")
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise
    
    def synthesize(
        self,
        text: str,
        speed: Optional[float] = None,
        temperature: Optional[float] = None,
        **kwargs
    ) -> TTSOutput:
        """
        Synthesize speech from text.
        
        Args:
            text: Japanese text to synthesize
            speed: Speech speed (1.0 = normal)
            temperature: Sampling temperature
            **kwargs: Additional generation parameters
            
        Returns:
            TTSOutput with generated audio
        """
        if self.model is None:
            self.load_model()
        
        speed = speed or self.speed
        temperature = temperature or self.temperature
        
        # Tokenize input
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Generate
        start_time = time.time()
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                temperature=temperature,
                top_k=kwargs.get("top_k", self.top_k),
                top_p=kwargs.get("top_p", self.top_p),
                repetition_penalty=kwargs.get("repetition_penalty", self.repetition_penalty),
                do_sample=True,
                max_new_tokens=kwargs.get("max_new_tokens", 2048),
            )
        
        inference_time = time.time() - start_time
        
        # Decode audio from output tokens
        audio = self._decode_audio(outputs)
        
        # Apply speed adjustment
        if speed != 1.0:
            audio = self._adjust_speed(audio, speed)
        
        # Normalize
        audio = normalize_audio(audio)
        
        duration = len(audio) / self.output_sample_rate
        rtf = inference_time / duration if duration > 0 else float('inf')
        
        return TTSOutput(
            audio=audio,
            sample_rate=self.output_sample_rate,
            text=text,
            duration=duration,
            inference_time=inference_time,
            rtf=rtf
        )
    
    def _decode_audio(self, outputs: torch.Tensor) -> np.ndarray:
        """Decode model outputs to audio waveform."""
        # This depends on the specific KaniTTS implementation
        # For now, we'll use a placeholder that works with common patterns
        
        try:
            # If the model has a decode method
            if hasattr(self.model, "decode"):
                audio = self.model.decode(outputs)
                if isinstance(audio, torch.Tensor):
                    audio = audio.cpu().numpy()
                return audio.flatten()
            
            # If using encodec decoder
            if self.processor and hasattr(self.processor, "decode"):
                audio = self.processor.decode(outputs)
                if isinstance(audio, torch.Tensor):
                    audio = audio.cpu().numpy()
                return audio.flatten()
            
            # Fallback: assume outputs are audio codes that need vocoder
            logger.warning("Using fallback audio decoding - may need adjustment for specific model")
            if isinstance(outputs, torch.Tensor):
                outputs = outputs.cpu().numpy()
            return outputs.flatten()
            
        except Exception as e:
            logger.error(f"Error decoding audio: {e}")
            raise
    
    def _adjust_speed(self, audio: np.ndarray, speed: float) -> np.ndarray:
        """Adjust audio playback speed."""
        import librosa
        return librosa.effects.time_stretch(audio, rate=speed)
    
    def synthesize_batch(
        self,
        texts: List[str],
        output_dir: Optional[str] = None,
        **kwargs
    ) -> List[TTSOutput]:
        """
        Synthesize multiple texts.
        
        Args:
            texts: List of texts to synthesize
            output_dir: Directory to save outputs
            **kwargs: Generation parameters
            
        Returns:
            List of TTSOutput objects
        """
        outputs = []
        
        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
        
        for i, text in enumerate(tqdm(texts, desc="Synthesizing")):
            try:
                output = self.synthesize(text, **kwargs)
                outputs.append(output)
                
                if output_dir:
                    output.save(str(output_dir / f"{i:04d}.wav"))
                    
            except Exception as e:
                logger.error(f"Error synthesizing text {i}: {e}")
        
        return outputs
    
    def stream_synthesize(
        self,
        text: str,
        chunk_size: int = 4096,
        **kwargs
    ):
        """
        Generate audio in streaming mode.
        
        Args:
            text: Text to synthesize
            chunk_size: Bytes per chunk
            **kwargs: Generation parameters
            
        Yields:
            Audio chunks as bytes
        """
        output = self.synthesize(text, **kwargs)
        
        # Convert to bytes and yield in chunks
        audio_bytes = (output.audio * 32767).astype(np.int16).tobytes()
        
        for i in range(0, len(audio_bytes), chunk_size):
            yield audio_bytes[i:i + chunk_size]


class TTSEvaluator:
    """Evaluate TTS model quality."""
    
    def __init__(self, reference_dir: Optional[str] = None):
        """
        Initialize evaluator.
        
        Args:
            reference_dir: Directory with reference audio for comparison
        """
        self.reference_dir = Path(reference_dir) if reference_dir else None
    
    def evaluate_naturalness(
        self,
        outputs: List[TTSOutput],
        save_results: Optional[str] = None
    ) -> Dict[str, float]:
        """
        Evaluate naturalness of synthesized speech.
        
        Uses various acoustic features to assess quality.
        
        Args:
            outputs: List of TTSOutput to evaluate
            save_results: Path to save results JSON
            
        Returns:
            Dictionary of metrics
        """
        import librosa
        
        metrics = {
            "avg_duration": 0,
            "avg_rtf": 0,
            "avg_pitch_std": 0,
            "avg_energy_std": 0,
        }
        
        durations = []
        rtfs = []
        pitch_stds = []
        energy_stds = []
        
        for output in outputs:
            durations.append(output.duration)
            rtfs.append(output.rtf)
            
            # Pitch analysis
            try:
                f0, voiced, _ = librosa.pyin(
                    output.audio,
                    fmin=librosa.note_to_hz('C2'),
                    fmax=librosa.note_to_hz('C7'),
                    sr=output.sample_rate
                )
                f0_valid = f0[voiced]
                if len(f0_valid) > 0:
                    pitch_stds.append(np.std(f0_valid))
            except Exception:
                pass
            
            # Energy analysis
            rms = librosa.feature.rms(y=output.audio)[0]
            energy_stds.append(np.std(rms))
        
        metrics["avg_duration"] = np.mean(durations)
        metrics["avg_rtf"] = np.mean(rtfs)
        metrics["avg_pitch_std"] = np.mean(pitch_stds) if pitch_stds else 0
        metrics["avg_energy_std"] = np.mean(energy_stds)
        metrics["total_samples"] = len(outputs)
        metrics["total_duration"] = sum(durations)
        
        if save_results:
            with open(save_results, "w") as f:
                json.dump(metrics, f, indent=2)
        
        return metrics
    
    def compare_with_reference(
        self,
        output: TTSOutput,
        reference_path: str
    ) -> Dict[str, float]:
        """
        Compare synthesized audio with reference.
        
        Args:
            output: Synthesized output
            reference_path: Path to reference audio
            
        Returns:
            Similarity metrics
        """
        import librosa
        from ..utils.audio import load_audio
        
        # Load reference
        ref_audio, ref_sr = load_audio(reference_path, target_sr=output.sample_rate)
        
        # Extract features
        syn_mfcc = librosa.feature.mfcc(y=output.audio, sr=output.sample_rate, n_mfcc=13)
        ref_mfcc = librosa.feature.mfcc(y=ref_audio, sr=ref_sr, n_mfcc=13)
        
        # Compute DTW distance
        from scipy.spatial.distance import cdist
        
        # Normalize lengths
        min_len = min(syn_mfcc.shape[1], ref_mfcc.shape[1])
        syn_mfcc = syn_mfcc[:, :min_len]
        ref_mfcc = ref_mfcc[:, :min_len]
        
        # Compute cosine similarity
        similarity = 1 - np.mean(cdist(syn_mfcc.T, ref_mfcc.T, metric='cosine').diagonal())
        
        return {
            "mfcc_similarity": float(similarity),
            "duration_ratio": output.duration / (len(ref_audio) / ref_sr)
        }
    
    def run_mos_estimation(
        self,
        outputs: List[TTSOutput]
    ) -> List[float]:
        """
        Estimate Mean Opinion Score using a neural model.
        
        Note: This is a simplified estimation. For accurate MOS,
        use specialized models like UTMOS or conduct human evaluation.
        
        Args:
            outputs: List of TTSOutput
            
        Returns:
            List of estimated MOS scores (1-5 scale)
        """
        # Placeholder for MOS estimation
        # In practice, you would use a model like UTMOS
        logger.warning("MOS estimation is a placeholder. Consider using UTMOS for accurate scores.")
        
        scores = []
        for output in outputs:
            # Simple heuristic based on audio characteristics
            import librosa
            
            score = 3.0  # Base score
            
            # Duration penalty
            if output.duration < 1.0 or output.duration > 15.0:
                score -= 0.5
            
            # Check for silence ratio
            rms = librosa.feature.rms(y=output.audio)[0]
            silence_ratio = np.sum(rms < 0.01) / len(rms)
            if silence_ratio > 0.3:
                score -= 0.5
            
            # Check for clipping
            clipping = np.sum(np.abs(output.audio) > 0.99) / len(output.audio)
            if clipping > 0.01:
                score -= 1.0
            
            scores.append(max(1.0, min(5.0, score)))
        
        return scores


def main():
    """Main entry point for inference."""
    import argparse
    
    parser = argparse.ArgumentParser(description="TTS Inference")
    parser.add_argument("--model-path", type=str, required=True, help="Path to model")
    parser.add_argument("--text", type=str, help="Text to synthesize")
    parser.add_argument("--text-file", type=str, help="File with texts to synthesize")
    parser.add_argument("--output-dir", type=str, default="./outputs", help="Output directory")
    parser.add_argument("--output", type=str, help="Output file path")
    parser.add_argument("--speed", type=float, default=1.0, help="Speech speed")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature")
    parser.add_argument("--evaluate", action="store_true", help="Run evaluation")
    
    args = parser.parse_args()
    
    # Setup logging
    from ..utils.config import setup_logging
    setup_logging("INFO")
    
    # Initialize
    inference = TTSInference(args.model_path)
    
    # Synthesize
    if args.text:
        output = inference.synthesize(
            args.text,
            speed=args.speed,
            temperature=args.temperature
        )
        
        output_path = args.output or os.path.join(args.output_dir, "output.wav")
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        output.save(output_path)
        
        logger.info(f"Generated {output.duration:.2f}s audio in {output.inference_time:.2f}s (RTF: {output.rtf:.2f})")
        logger.info(f"Saved to {output_path}")
        
    elif args.text_file:
        with open(args.text_file, "r", encoding="utf-8") as f:
            texts = [line.strip() for line in f if line.strip()]
        
        outputs = inference.synthesize_batch(
            texts,
            output_dir=args.output_dir,
            speed=args.speed,
            temperature=args.temperature
        )
        
        if args.evaluate:
            evaluator = TTSEvaluator()
            metrics = evaluator.evaluate_naturalness(outputs)
            logger.info(f"Evaluation metrics: {json.dumps(metrics, indent=2)}")
    else:
        # Interactive mode
        logger.info("Interactive mode. Type text to synthesize (Ctrl+C to exit)")
        try:
            while True:
                text = input("\nText: ").strip()
                if text:
                    output = inference.synthesize(text, speed=args.speed)
                    output_path = os.path.join(args.output_dir, f"interactive_{int(time.time())}.wav")
                    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
                    output.save(output_path)
                    logger.info(f"Saved to {output_path} (Duration: {output.duration:.2f}s)")
        except KeyboardInterrupt:
            logger.info("\nExiting...")


if __name__ == "__main__":
    main()
