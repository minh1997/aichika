"""
Main pipeline runner for Aichika-chan voice cloning
Orchestrates the complete workflow from YouTube to TTS
"""

import os
import json
import argparse
from pathlib import Path
from typing import Optional, List

from loguru import logger

from src.utils.config import load_config, ensure_directories, setup_logging
from src.extraction.youtube_downloader import YouTubeAudioExtractor
from src.transcription.whisper_transcriber import WhisperTranscriber, Transcript
from src.cleaning.data_cleaner import DataCleaner, CleanedSegment
from src.dataset.dataset_preparer import DatasetPreparer
from src.training.kanitts_trainer import KaniTTSTrainer
from src.inference.tts_inference import TTSInference, TTSEvaluator


class VoiceCloningPipeline:
    """Complete voice cloning pipeline."""
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize pipeline.
        
        Args:
            config_path: Path to configuration file
        """
        self.config = load_config(config_path)
        ensure_directories(self.config)
        
        # Initialize components (lazy loading)
        self._extractor = None
        self._transcriber = None
        self._cleaner = None
        self._preparer = None
        self._trainer = None
        self._inference = None
    
    @property
    def extractor(self) -> YouTubeAudioExtractor:
        if self._extractor is None:
            self._extractor = YouTubeAudioExtractor(self.config)
        return self._extractor
    
    @property
    def transcriber(self) -> WhisperTranscriber:
        if self._transcriber is None:
            self._transcriber = WhisperTranscriber(self.config)
        return self._transcriber
    
    @property
    def cleaner(self) -> DataCleaner:
        if self._cleaner is None:
            self._cleaner = DataCleaner(self.config)
        return self._cleaner
    
    @property
    def preparer(self) -> DatasetPreparer:
        if self._preparer is None:
            self._preparer = DatasetPreparer(self.config)
        return self._preparer
    
    @property
    def trainer(self) -> KaniTTSTrainer:
        if self._trainer is None:
            self._trainer = KaniTTSTrainer(self.config)
        return self._trainer
    
    def step_1_extract_audio(
        self,
        urls_file: Optional[str] = None,
        urls: Optional[List[str]] = None
    ) -> List[str]:
        """
        Step 1: Download and extract audio from YouTube.
        
        Args:
            urls_file: Path to file containing URLs
            urls: List of URLs
            
        Returns:
            List of downloaded audio paths
        """
        logger.info("=" * 60)
        logger.info("Step 1: Audio Extraction")
        logger.info("=" * 60)
        
        if urls_file:
            urls = self.extractor.load_urls_from_file(urls_file)
        elif urls is None:
            urls_file = Path(self.config.get("paths", {}).get("config", "./config")) / "video_urls.txt"
            if urls_file.exists():
                urls = self.extractor.load_urls_from_file(str(urls_file))
            else:
                raise ValueError("No URLs provided")
        
        audio_paths = self.extractor.download_batch(urls)
        
        # Process audio (normalize)
        for path in audio_paths:
            self.extractor.process_downloaded_audio(path, normalize=True)
        
        logger.info(f"Step 1 complete: {len(audio_paths)} audio files extracted")
        return audio_paths
    
    def step_2_transcribe(
        self,
        audio_paths: Optional[List[str]] = None
    ) -> List[Transcript]:
        """
        Step 2: Transcribe audio using Whisper.
        
        Args:
            audio_paths: List of audio file paths
            
        Returns:
            List of Transcript objects
        """
        logger.info("=" * 60)
        logger.info("Step 2: Transcription")
        logger.info("=" * 60)
        
        if audio_paths is None:
            raw_dir = Path(self.config["paths"]["raw_audio"])
            audio_paths = list(raw_dir.glob("*.wav"))
        
        output_dir = self.config["paths"]["transcripts"]
        transcripts = self.transcriber.transcribe_batch(
            [str(p) for p in audio_paths],
            output_dir=output_dir
        )
        
        logger.info(f"Step 2 complete: {len(transcripts)} files transcribed")
        return transcripts
    
    def step_3_clean_and_segment(
        self,
        transcripts: Optional[List[Transcript]] = None
    ) -> List[CleanedSegment]:
        """
        Step 3: Clean data and create segments.
        
        Args:
            transcripts: List of Transcript objects
            
        Returns:
            List of CleanedSegment objects
        """
        logger.info("=" * 60)
        logger.info("Step 3: Data Cleaning & Segmentation")
        logger.info("=" * 60)
        
        if transcripts is None:
            # Load from disk
            transcript_dir = Path(self.config["paths"]["transcripts"])
            transcripts = []
            for tf in transcript_dir.glob("*.json"):
                transcripts.append(Transcript.load(str(tf)))
        
        segments = self.cleaner.process_batch(transcripts)
        
        # Save segments for reference
        segments_path = Path(self.config["paths"]["wavs"]).parent / "segments.json"
        with open(segments_path, "w", encoding="utf-8") as f:
            json.dump([{
                "audio_path": s.audio_path,
                "text": s.text,
                "duration": s.duration,
                "segment_id": s.segment_id,
                "quality_score": s.quality_score
            } for s in segments], f, ensure_ascii=False, indent=2)
        
        logger.info(f"Step 3 complete: {len(segments)} segments created")
        return segments
    
    def step_4_prepare_dataset(
        self,
        segments: Optional[List[CleanedSegment]] = None
    ) -> str:
        """
        Step 4: Prepare dataset for training.
        
        Args:
            segments: List of CleanedSegment objects
            
        Returns:
            Path to prepared dataset
        """
        logger.info("=" * 60)
        logger.info("Step 4: Dataset Preparation")
        logger.info("=" * 60)
        
        if segments is None:
            # Load from disk
            segments_path = Path(self.config["paths"]["wavs"]).parent / "segments.json"
            with open(segments_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            segments = [CleanedSegment(**s, start_time=0, end_time=s["duration"], source_file="") for s in data]
        
        stats = self.preparer.prepare_from_segments(segments)
        
        # Export for KaniTTS
        kanitts_dir = Path(self.config["paths"]["wavs"]).parent / "kanitts_dataset"
        self.preparer.export_for_kanitts(str(kanitts_dir))
        
        logger.info(f"Step 4 complete: Dataset prepared with {stats.total_samples} samples")
        logger.info(str(stats))
        
        return str(kanitts_dir)
    
    def step_5_train(
        self,
        dataset_path: Optional[str] = None,
        resume_from: Optional[str] = None
    ) -> str:
        """
        Step 5: Fine-tune KaniTTS model.
        
        Args:
            dataset_path: Path to prepared dataset
            resume_from: Path to checkpoint to resume from
            
        Returns:
            Path to trained model
        """
        logger.info("=" * 60)
        logger.info("Step 5: Model Training")
        logger.info("=" * 60)
        
        if dataset_path is None:
            dataset_path = Path(self.config["paths"]["wavs"]).parent / "kanitts_dataset"
        
        dataset_path = Path(dataset_path)
        
        # Load model
        self.trainer.load_model()
        
        # Prepare datasets
        train_dataset, val_dataset = self.trainer.prepare_dataset(
            str(dataset_path / "train.csv"),
            str(dataset_path / "val.csv"),
            str(dataset_path / "wavs")
        )
        
        # Train
        best_checkpoint = self.trainer.train(
            train_dataset,
            val_dataset,
            resume_from=resume_from
        )
        
        logger.info(f"Step 5 complete: Model saved to {best_checkpoint}")
        return best_checkpoint
    
    def step_6_evaluate(
        self,
        model_path: str,
        test_texts: Optional[List[str]] = None
    ) -> dict:
        """
        Step 6: Evaluate the trained model.
        
        Args:
            model_path: Path to trained model
            test_texts: List of texts to synthesize for evaluation
            
        Returns:
            Evaluation metrics
        """
        logger.info("=" * 60)
        logger.info("Step 6: Evaluation")
        logger.info("=" * 60)
        
        if test_texts is None:
            test_texts = [
                "こんにちは、これは音声合成のテストです。",
                "今日はとても良い天気ですね。",
                "お元気ですか？",
                "ありがとうございます。",
                "また明日会いましょう。",
            ]
        
        inference = TTSInference(model_path, self.config)
        outputs = inference.synthesize_batch(
            test_texts,
            output_dir=str(Path(model_path) / "evaluation")
        )
        
        evaluator = TTSEvaluator()
        metrics = evaluator.evaluate_naturalness(outputs)
        
        # Save metrics
        metrics_path = Path(model_path) / "evaluation_metrics.json"
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)
        
        logger.info(f"Step 6 complete: Evaluation metrics saved to {metrics_path}")
        logger.info(f"Metrics: {json.dumps(metrics, indent=2)}")
        
        return metrics
    
    def run_full_pipeline(
        self,
        urls_file: Optional[str] = None,
        skip_download: bool = False,
        skip_transcription: bool = False,
        skip_training: bool = False
    ) -> str:
        """
        Run the complete pipeline.
        
        Args:
            urls_file: Path to file with YouTube URLs
            skip_download: Skip audio download step
            skip_transcription: Skip transcription step
            skip_training: Skip training step
            
        Returns:
            Path to final model
        """
        logger.info("=" * 60)
        logger.info("Starting Full Voice Cloning Pipeline")
        logger.info("=" * 60)
        
        # Step 1: Extract Audio
        if not skip_download:
            audio_paths = self.step_1_extract_audio(urls_file=urls_file)
        else:
            audio_paths = None
            logger.info("Skipping audio download")
        
        # Step 2: Transcribe
        if not skip_transcription:
            transcripts = self.step_2_transcribe(audio_paths)
        else:
            transcripts = None
            logger.info("Skipping transcription")
        
        # Step 3: Clean and Segment
        segments = self.step_3_clean_and_segment(transcripts)
        
        # Step 4: Prepare Dataset
        dataset_path = self.step_4_prepare_dataset(segments)
        
        # Step 5: Train
        if not skip_training:
            model_path = self.step_5_train(dataset_path)
        else:
            model_path = self.config["training"]["output_dir"]
            logger.info("Skipping training")
        
        # Step 6: Evaluate
        metrics = self.step_6_evaluate(model_path)
        
        logger.info("=" * 60)
        logger.info("Pipeline Complete!")
        logger.info(f"Model saved to: {model_path}")
        logger.info("=" * 60)
        
        return model_path


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Aichika-chan Voice Cloning Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run full pipeline
  python -m pipeline --urls-file config/video_urls.txt
  
  # Run specific steps
  python -m pipeline --step extract --urls-file config/video_urls.txt
  python -m pipeline --step transcribe
  python -m pipeline --step clean
  python -m pipeline --step prepare
  python -m pipeline --step train
  python -m pipeline --step evaluate --model-path checkpoints/final
  
  # Skip certain steps
  python -m pipeline --skip-download --skip-transcription
        """
    )
    
    parser.add_argument(
        "--step",
        type=str,
        choices=["extract", "transcribe", "clean", "prepare", "train", "evaluate", "all"],
        default="all",
        help="Pipeline step to run"
    )
    parser.add_argument(
        "--urls-file",
        type=str,
        default="config/video_urls.txt",
        help="Path to file containing YouTube URLs"
    )
    parser.add_argument(
        "--config",
        type=str,
        help="Path to configuration file"
    )
    parser.add_argument(
        "--model-path",
        type=str,
        help="Path to model (for evaluation)"
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip audio download"
    )
    parser.add_argument(
        "--skip-transcription",
        action="store_true",
        help="Skip transcription"
    )
    parser.add_argument(
        "--skip-training",
        action="store_true",
        help="Skip training"
    )
    parser.add_argument(
        "--resume-from",
        type=str,
        help="Resume training from checkpoint"
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(args.log_level)
    
    # Initialize pipeline
    pipeline = VoiceCloningPipeline(args.config)
    
    # Run appropriate step
    if args.step == "all":
        pipeline.run_full_pipeline(
            urls_file=args.urls_file,
            skip_download=args.skip_download,
            skip_transcription=args.skip_transcription,
            skip_training=args.skip_training
        )
    elif args.step == "extract":
        pipeline.step_1_extract_audio(urls_file=args.urls_file)
    elif args.step == "transcribe":
        pipeline.step_2_transcribe()
    elif args.step == "clean":
        pipeline.step_3_clean_and_segment()
    elif args.step == "prepare":
        pipeline.step_4_prepare_dataset()
    elif args.step == "train":
        pipeline.step_5_train(resume_from=args.resume_from)
    elif args.step == "evaluate":
        if not args.model_path:
            args.model_path = pipeline.config["training"]["output_dir"]
        pipeline.step_6_evaluate(args.model_path)


if __name__ == "__main__":
    main()
