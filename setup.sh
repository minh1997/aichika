#!/bin/bash
# ============================================================
# Aichika-chan Setup Script for Linux/Mac
# Automatically creates venv and installs dependencies with CUDA
# ============================================================

set -e

echo ""
echo "========================================"
echo "  Aichika-chan Voice Cloning Setup"
echo "========================================"
echo ""

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Check Python version
if ! command -v python3 &> /dev/null; then
    echo -e "${RED}[ERROR] Python3 is not installed${NC}"
    echo "Please install Python 3.10+ first"
    exit 1
fi

PYVER=$(python3 --version 2>&1 | cut -d' ' -f2)
echo -e "${GREEN}[INFO]${NC} Found Python $PYVER"

# Create virtual environment
if [ ! -d ".venv" ]; then
    echo -e "${GREEN}[INFO]${NC} Creating virtual environment..."
    python3 -m venv .venv
    echo -e "${GREEN}[OK]${NC} Virtual environment created"
else
    echo -e "${GREEN}[INFO]${NC} Virtual environment already exists"
fi

# Activate virtual environment
echo -e "${GREEN}[INFO]${NC} Activating virtual environment..."
source .venv/bin/activate

# Upgrade pip
echo -e "${GREEN}[INFO]${NC} Upgrading pip..."
pip install --upgrade pip

# Check for NVIDIA GPU
echo -e "${GREEN}[INFO]${NC} Checking for NVIDIA GPU..."
if command -v nvidia-smi &> /dev/null; then
    echo -e "${GREEN}[OK]${NC} NVIDIA GPU detected"
    TORCH_INDEX="https://download.pytorch.org/whl/cu121"
else
    echo -e "${YELLOW}[WARN]${NC} NVIDIA GPU not detected, installing CPU-only PyTorch"
    TORCH_INDEX="https://download.pytorch.org/whl/cpu"
fi

# Install PyTorch with CUDA first
echo -e "${GREEN}[INFO]${NC} Installing PyTorch..."
pip install torch torchaudio --index-url $TORCH_INDEX

# Verify CUDA
python -c "import torch; print('[OK] CUDA available:', torch.cuda.is_available())"

# Install other dependencies
echo -e "${GREEN}[INFO]${NC} Installing other dependencies..."
pip install yt-dlp pydub librosa soundfile scipy noisereduce
pip install openai-whisper faster-whisper
pip install transformers accelerate datasets einops safetensors
pip install encodec vocos phonemizer
pip install fastapi uvicorn websockets python-multipart
pip install numpy pandas tqdm pyyaml python-dotenv loguru typer rich

# Check ffmpeg
echo -e "${GREEN}[INFO]${NC} Checking for ffmpeg..."
if ! command -v ffmpeg &> /dev/null; then
    echo -e "${YELLOW}[WARN]${NC} ffmpeg not found. Please install it:"
    echo "       - Ubuntu/Debian: sudo apt install ffmpeg"
    echo "       - Mac: brew install ffmpeg"
    echo "       - Arch: sudo pacman -S ffmpeg"
fi

echo ""
echo "========================================"
echo "  Setup Complete!"
echo "========================================"
echo ""
echo "To activate the environment, run:"
echo "  source .venv/bin/activate"
echo ""
echo "To start, run:"
echo "  python run.py --help"
echo ""
