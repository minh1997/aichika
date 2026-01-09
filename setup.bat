@echo off
REM ============================================================
REM Aichika-chan Setup Script for Windows
REM Automatically creates venv and installs dependencies with CUDA
REM ============================================================

echo.
echo ========================================
echo   Aichika-chan Voice Cloning Setup
echo ========================================
echo.

REM Check Python version
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python is not installed or not in PATH
    echo Please install Python 3.10+ from https://python.org
    pause
    exit /b 1
)

REM Get Python version
for /f "tokens=2" %%i in ('python --version 2^>^&1') do set PYVER=%%i
echo [INFO] Found Python %PYVER%

REM Create virtual environment
if not exist ".venv" (
    echo [INFO] Creating virtual environment...
    python -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment
        pause
        exit /b 1
    )
    echo [OK] Virtual environment created
) else (
    echo [INFO] Virtual environment already exists
)

REM Activate virtual environment
echo [INFO] Activating virtual environment...
call .venv\Scripts\activate.bat

REM Upgrade pip
echo [INFO] Upgrading pip...
python -m pip install --upgrade pip

REM Check for NVIDIA GPU
echo [INFO] Checking for NVIDIA GPU...
nvidia-smi >nul 2>&1
if errorlevel 1 (
    echo [WARN] NVIDIA GPU not detected, installing CPU-only PyTorch
    set TORCH_INDEX=https://download.pytorch.org/whl/cpu
) else (
    echo [OK] NVIDIA GPU detected
    set TORCH_INDEX=https://download.pytorch.org/whl/cu121
)

REM Install PyTorch with CUDA first
echo [INFO] Installing PyTorch...
pip install torch torchaudio --index-url %TORCH_INDEX%
if errorlevel 1 (
    echo [ERROR] Failed to install PyTorch
    pause
    exit /b 1
)

REM Verify CUDA
python -c "import torch; print('[OK] CUDA available:', torch.cuda.is_available())"

REM Install other dependencies
echo [INFO] Installing other dependencies...
pip install yt-dlp pydub librosa soundfile scipy noisereduce
pip install openai-whisper faster-whisper
pip install transformers accelerate datasets einops safetensors
pip install encodec vocos phonemizer
pip install fastapi uvicorn websockets python-multipart
pip install numpy pandas tqdm pyyaml python-dotenv loguru typer rich

REM Install ffmpeg check
echo [INFO] Checking for ffmpeg...
ffmpeg -version >nul 2>&1
if errorlevel 1 (
    echo [WARN] ffmpeg not found. Please install it:
    echo        - Using chocolatey: choco install ffmpeg
    echo        - Or download from: https://ffmpeg.org/download.html
)

echo.
echo ========================================
echo   Setup Complete!
echo ========================================
echo.
echo To activate the environment, run:
echo   .venv\Scripts\activate
echo.
echo To start, run:
echo   python run.py --help
echo.
pause
