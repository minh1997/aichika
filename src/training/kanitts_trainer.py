"""
KaniTTS Model Wrapper and Fine-tuning
Uses the nineninesix/kani-tts-450m-0.1-pt base model
"""

import os
import json
from pathlib import Path
from typing import Dict, List, Optional, Any, Union
from dataclasses import dataclass, field

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
from transformers import (
    AutoTokenizer,
    AutoModel,
    AutoProcessor,
    TrainingArguments,
    Trainer,
    get_scheduler,
)
from accelerate import Accelerator
from loguru import logger
from tqdm import tqdm

from ..utils.config import load_config, get_device
from ..utils.audio import load_audio, save_audio


@dataclass
class KaniTTSConfig:
    """Configuration for KaniTTS model."""
    model_name: str = "nineninesix/kani-tts-450m-0.1-pt"
    sample_rate: int = 24000
    max_text_length: int = 512
    max_audio_length: int = 30  # seconds
    
    # Training
    learning_rate: float = 1e-5
    batch_size: int = 4
    gradient_accumulation_steps: int = 4
    num_epochs: int = 100
    warmup_steps: int = 500
    weight_decay: float = 0.01
    
    # Mixed precision
    mixed_precision: str = "fp16"
    gradient_checkpointing: bool = True
    
    # Regularization
    dropout: float = 0.1
    
    @classmethod
    def from_config(cls, config: dict) -> "KaniTTSConfig":
        """Create from configuration dictionary."""
        training = config.get("training", {})
        model = config.get("model", {})
        
        return cls(
            model_name=model.get("base_model", cls.model_name),
            sample_rate=model.get("audio_encoder", {}).get("sample_rate", 24000),
            max_text_length=model.get("tokenizer", {}).get("max_length", 512),
            learning_rate=training.get("learning_rate", 1e-5),
            batch_size=training.get("batch_size", 4),
            gradient_accumulation_steps=training.get("gradient_accumulation_steps", 4),
            num_epochs=training.get("num_epochs", 100),
            warmup_steps=training.get("warmup_steps", 500),
            weight_decay=training.get("weight_decay", 0.01),
            mixed_precision=training.get("mixed_precision", "fp16"),
            gradient_checkpointing=training.get("gradient_checkpointing", True),
            dropout=training.get("dropout", 0.1),
        )


class TTSDataset(Dataset):
    """Dataset for TTS training."""
    
    def __init__(
        self,
        metadata_path: str,
        wavs_dir: str,
        tokenizer: Any,
        processor: Any,
        max_text_length: int = 512,
        sample_rate: int = 24000,
    ):
        """
        Initialize dataset.
        
        Args:
            metadata_path: Path to metadata CSV
            wavs_dir: Directory containing WAV files
            tokenizer: Text tokenizer
            processor: Audio processor
            max_text_length: Maximum text length
            sample_rate: Target sample rate
        """
        self.wavs_dir = Path(wavs_dir)
        self.tokenizer = tokenizer
        self.processor = processor
        self.max_text_length = max_text_length
        self.sample_rate = sample_rate
        
        # Load metadata
        self.samples = []
        with open(metadata_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split("|")
                if len(parts) >= 2:
                    self.samples.append({
                        "id": parts[0],
                        "text": parts[1]
                    })
        
        logger.info(f"Loaded {len(self.samples)} samples from {metadata_path}")
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]
        
        # Load audio
        wav_path = self.wavs_dir / f"{sample['id']}.wav"
        audio, sr = load_audio(str(wav_path), target_sr=self.sample_rate)
        
        # Process text
        text_inputs = self.tokenizer(
            sample["text"],
            max_length=self.max_text_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        
        # Process audio
        audio_inputs = self.processor(
            audio,
            sampling_rate=self.sample_rate,
            return_tensors="pt"
        )
        
        return {
            "input_ids": text_inputs["input_ids"].squeeze(0),
            "attention_mask": text_inputs["attention_mask"].squeeze(0),
            "audio_values": audio_inputs["input_values"].squeeze(0) if "input_values" in audio_inputs else audio_inputs["input_features"].squeeze(0),
        }


class KaniTTSTrainer:
    """Trainer for KaniTTS fine-tuning."""
    
    def __init__(
        self,
        config: Optional[Union[dict, KaniTTSConfig]] = None,
        output_dir: Optional[str] = None
    ):
        """
        Initialize trainer.
        
        Args:
            config: Configuration (dict or KaniTTSConfig)
            output_dir: Output directory for checkpoints
        """
        if config is None:
            config = load_config()
        
        if isinstance(config, dict):
            self.config = KaniTTSConfig.from_config(config)
            self.full_config = config
        else:
            self.config = config
            self.full_config = {}
        
        self.output_dir = Path(output_dir or self.full_config.get("training", {}).get("output_dir", "./checkpoints"))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.device = get_device()
        self.model = None
        self.tokenizer = None
        self.processor = None
        
    def load_model(self) -> None:
        """Load the base KaniTTS model."""
        logger.info(f"Loading model: {self.config.model_name}")
        
        try:
            # Try loading from HuggingFace
            from transformers import AutoModelForCausalLM
            
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.config.model_name,
                trust_remote_code=True
            )
            
            self.processor = AutoProcessor.from_pretrained(
                self.config.model_name,
                trust_remote_code=True
            )
            
            self.model = AutoModelForCausalLM.from_pretrained(
                self.config.model_name,
                trust_remote_code=True,
                torch_dtype=torch.float16 if self.config.mixed_precision == "fp16" else torch.float32,
            )
            
            if self.config.gradient_checkpointing:
                self.model.gradient_checkpointing_enable()
            
            self.model.to(self.device)
            logger.info("Model loaded successfully")
            
        except Exception as e:
            logger.warning(f"Could not load from HuggingFace: {e}")
            logger.info("Using alternative loading method...")
            self._load_model_alternative()
    
    def _load_model_alternative(self) -> None:
        """Alternative method to load model if HF fails."""
        # Fallback for custom model loading
        logger.info("Attempting alternative model loading...")
        
        # This would be customized based on the actual KaniTTS implementation
        # For now, we'll create a placeholder
        raise NotImplementedError(
            "Please install KaniTTS manually or check the model repository for loading instructions."
        )
    
    def prepare_dataset(
        self,
        train_metadata: str,
        val_metadata: str,
        wavs_dir: str
    ) -> tuple:
        """
        Prepare training and validation datasets.
        
        Args:
            train_metadata: Path to training metadata
            val_metadata: Path to validation metadata
            wavs_dir: Directory containing WAV files
            
        Returns:
            Tuple of (train_dataset, val_dataset)
        """
        train_dataset = TTSDataset(
            train_metadata,
            wavs_dir,
            self.tokenizer,
            self.processor,
            max_text_length=self.config.max_text_length,
            sample_rate=self.config.sample_rate,
        )
        
        val_dataset = TTSDataset(
            val_metadata,
            wavs_dir,
            self.tokenizer,
            self.processor,
            max_text_length=self.config.max_text_length,
            sample_rate=self.config.sample_rate,
        )
        
        return train_dataset, val_dataset
    
    def train(
        self,
        train_dataset: Dataset,
        val_dataset: Optional[Dataset] = None,
        resume_from: Optional[str] = None
    ) -> str:
        """
        Fine-tune the model.
        
        Args:
            train_dataset: Training dataset
            val_dataset: Validation dataset
            resume_from: Path to checkpoint to resume from
            
        Returns:
            Path to best checkpoint
        """
        if self.model is None:
            self.load_model()
        
        # Setup training arguments
        training_args = TrainingArguments(
            output_dir=str(self.output_dir),
            num_train_epochs=self.config.num_epochs,
            per_device_train_batch_size=self.config.batch_size,
            per_device_eval_batch_size=self.config.batch_size,
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
            learning_rate=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
            warmup_steps=self.config.warmup_steps,
            fp16=self.config.mixed_precision == "fp16",
            bf16=self.config.mixed_precision == "bf16",
            logging_steps=self.full_config.get("training", {}).get("logging_steps", 10),
            save_steps=self.full_config.get("training", {}).get("save_steps", 500),
            eval_steps=self.full_config.get("training", {}).get("eval_steps", 100),
            evaluation_strategy="steps" if val_dataset else "no",
            save_total_limit=self.full_config.get("training", {}).get("save_total_limit", 3),
            load_best_model_at_end=True if val_dataset else False,
            report_to="none",  # Disable wandb etc.
            dataloader_num_workers=self.full_config.get("hardware", {}).get("num_workers", 4),
            dataloader_pin_memory=self.full_config.get("hardware", {}).get("pin_memory", True),
        )
        
        # Create trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
        )
        
        # Train
        logger.info("Starting training...")
        if resume_from:
            trainer.train(resume_from_checkpoint=resume_from)
        else:
            trainer.train()
        
        # Save final model
        final_path = self.output_dir / "final"
        trainer.save_model(str(final_path))
        self.tokenizer.save_pretrained(str(final_path))
        if self.processor:
            self.processor.save_pretrained(str(final_path))
        
        logger.info(f"Training complete! Model saved to {final_path}")
        return str(final_path)
    
    def train_custom(
        self,
        train_dataset: Dataset,
        val_dataset: Optional[Dataset] = None
    ) -> str:
        """
        Custom training loop with more control.
        
        Args:
            train_dataset: Training dataset
            val_dataset: Validation dataset
            
        Returns:
            Path to best checkpoint
        """
        if self.model is None:
            self.load_model()
        
        # Setup accelerator
        accelerator = Accelerator(
            mixed_precision=self.config.mixed_precision,
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
        )
        
        # Dataloaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=4,
            pin_memory=True,
        )
        
        val_loader = None
        if val_dataset:
            val_loader = DataLoader(
                val_dataset,
                batch_size=self.config.batch_size,
                shuffle=False,
                num_workers=4,
                pin_memory=True,
            )
        
        # Optimizer
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        
        # Scheduler
        num_training_steps = len(train_loader) * self.config.num_epochs
        scheduler = get_scheduler(
            "cosine",
            optimizer=optimizer,
            num_warmup_steps=self.config.warmup_steps,
            num_training_steps=num_training_steps,
        )
        
        # Prepare with accelerator
        self.model, optimizer, train_loader, scheduler = accelerator.prepare(
            self.model, optimizer, train_loader, scheduler
        )
        if val_loader:
            val_loader = accelerator.prepare(val_loader)
        
        # Training loop
        best_loss = float("inf")
        best_checkpoint = None
        
        for epoch in range(self.config.num_epochs):
            self.model.train()
            total_loss = 0
            
            progress = tqdm(train_loader, desc=f"Epoch {epoch+1}/{self.config.num_epochs}")
            for step, batch in enumerate(progress):
                with accelerator.accumulate(self.model):
                    outputs = self.model(**batch)
                    loss = outputs.loss
                    
                    accelerator.backward(loss)
                    
                    if accelerator.sync_gradients:
                        accelerator.clip_grad_norm_(self.model.parameters(), 1.0)
                    
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                
                total_loss += loss.item()
                progress.set_postfix({"loss": loss.item()})
            
            avg_loss = total_loss / len(train_loader)
            logger.info(f"Epoch {epoch+1} - Average Loss: {avg_loss:.4f}")
            
            # Validation
            if val_loader:
                val_loss = self._validate(val_loader, accelerator)
                logger.info(f"Epoch {epoch+1} - Validation Loss: {val_loss:.4f}")
                
                if val_loss < best_loss:
                    best_loss = val_loss
                    best_checkpoint = self._save_checkpoint(epoch, accelerator)
            else:
                if avg_loss < best_loss:
                    best_loss = avg_loss
                    best_checkpoint = self._save_checkpoint(epoch, accelerator)
        
        return best_checkpoint or str(self.output_dir / "final")
    
    def _validate(self, val_loader: DataLoader, accelerator: Accelerator) -> float:
        """Run validation."""
        self.model.eval()
        total_loss = 0
        
        with torch.no_grad():
            for batch in val_loader:
                outputs = self.model(**batch)
                total_loss += outputs.loss.item()
        
        return total_loss / len(val_loader)
    
    def _save_checkpoint(self, epoch: int, accelerator: Accelerator) -> str:
        """Save checkpoint."""
        checkpoint_dir = self.output_dir / f"checkpoint-epoch-{epoch+1}"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        accelerator.wait_for_everyone()
        unwrapped_model = accelerator.unwrap_model(self.model)
        unwrapped_model.save_pretrained(str(checkpoint_dir))
        
        if self.tokenizer:
            self.tokenizer.save_pretrained(str(checkpoint_dir))
        if self.processor:
            self.processor.save_pretrained(str(checkpoint_dir))
        
        logger.info(f"Saved checkpoint to {checkpoint_dir}")
        return str(checkpoint_dir)


def main():
    """Main entry point for training."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Train KaniTTS model")
    parser.add_argument("--train-metadata", type=str, required=True)
    parser.add_argument("--val-metadata", type=str)
    parser.add_argument("--wavs-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="./checkpoints")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--resume-from", type=str)
    
    args = parser.parse_args()
    
    # Setup logging
    from ..utils.config import setup_logging
    setup_logging("INFO")
    
    # Load config
    config = load_config()
    config["training"]["num_epochs"] = args.epochs
    config["training"]["batch_size"] = args.batch_size
    config["training"]["learning_rate"] = args.learning_rate
    config["training"]["output_dir"] = args.output_dir
    
    # Initialize trainer
    trainer = KaniTTSTrainer(config, args.output_dir)
    trainer.load_model()
    
    # Prepare datasets
    train_dataset, val_dataset = trainer.prepare_dataset(
        args.train_metadata,
        args.val_metadata,
        args.wavs_dir
    )
    
    # Train
    best_checkpoint = trainer.train(
        train_dataset,
        val_dataset,
        resume_from=args.resume_from
    )
    
    logger.info(f"Training complete! Best checkpoint: {best_checkpoint}")


if __name__ == "__main__":
    main()
