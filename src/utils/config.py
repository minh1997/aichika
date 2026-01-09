"""
Configuration loader and utilities
"""

import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from loguru import logger


def get_project_root() -> Path:
    """Get the project root directory."""
    return Path(__file__).parent.parent.parent


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to config file. If None, uses default settings.yaml
        
    Returns:
        Configuration dictionary
    """
    if config_path is None:
        config_path = get_project_root() / "config" / "settings.yaml"
    
    config_path = Path(config_path)
    
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    
    # Resolve relative paths
    config = _resolve_paths(config, get_project_root())
    
    logger.info(f"Loaded configuration from {config_path}")
    return config


def _resolve_paths(config: Dict[str, Any], root: Path) -> Dict[str, Any]:
    """Resolve relative paths in configuration."""
    if "paths" in config:
        for key, value in config["paths"].items():
            if isinstance(value, str) and value.startswith("./"):
                config["paths"][key] = str(root / value[2:])
    
    if "training" in config and "output_dir" in config["training"]:
        output_dir = config["training"]["output_dir"]
        if output_dir.startswith("./"):
            config["training"]["output_dir"] = str(root / output_dir[2:])
    
    return config


def ensure_directories(config: Dict[str, Any]) -> None:
    """Create all necessary directories."""
    if "paths" in config:
        for key, path in config["paths"].items():
            if key != "metadata":  # Skip file paths
                Path(path).mkdir(parents=True, exist_ok=True)
                logger.debug(f"Ensured directory exists: {path}")


def setup_logging(log_level: str = "INFO", log_file: Optional[str] = None) -> None:
    """
    Setup logging configuration.
    
    Args:
        log_level: Logging level
        log_file: Optional log file path
    """
    logger.remove()  # Remove default handler
    
    # Console logging
    logger.add(
        sink=lambda msg: print(msg, end=""),
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
        level=log_level,
        colorize=True,
    )
    
    # File logging
    if log_file:
        logger.add(
            log_file,
            format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
            level=log_level,
            rotation="10 MB",
            retention="7 days",
        )


def get_device() -> str:
    """Get the best available device."""
    import torch
    
    if torch.cuda.is_available():
        device = "cuda"
        gpu_name = torch.cuda.get_device_name(0)
        logger.info(f"Using GPU: {gpu_name}")
    else:
        device = "cpu"
        logger.warning("CUDA not available, using CPU")
    
    return device
