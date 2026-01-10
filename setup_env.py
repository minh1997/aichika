"""
Cross-platform setup script for Aichika-chan
Run with: python setup_env.py
"""

import os
import sys
import subprocess
import platform
from pathlib import Path


def run_command(cmd, check=True):
    """Run a command and return output."""
    print(f"  > {cmd}")
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if check and result.returncode != 0:
        print(f"Error: {result.stderr}")
        return False
    return True


def check_python_version():
    """Check Python version is 3.10+."""
    version = sys.version_info
    print(f"[INFO] Python version: {version.major}.{version.minor}.{version.micro}")
    
    if version.major < 3 or (version.major == 3 and version.minor < 10):
        print("[ERROR] Python 3.10 or higher is required")
        return False
    return True


def check_nvidia_gpu():
    """Check if NVIDIA GPU is available."""
    try:
        result = subprocess.run(
            "nvidia-smi", 
            shell=True, 
            capture_output=True, 
            text=True
        )
        if result.returncode == 0:
            # Extract GPU name
            for line in result.stdout.split('\n'):
                if 'NVIDIA' in line and 'GeForce' in line or 'RTX' in line or 'GTX' in line:
                    print(f"[OK] GPU detected: {line.strip()}")
                    return True
            print("[OK] NVIDIA GPU detected")
            return True
    except Exception:
        pass
    
    print("[WARN] No NVIDIA GPU detected - will use CPU")
    return False


def create_venv():
    """Create virtual environment."""
    venv_path = Path(".venv")
    
    if venv_path.exists():
        print("[INFO] Virtual environment already exists")
        return True
    
    print("[INFO] Creating virtual environment...")
    if not run_command(f"{sys.executable} -m venv .venv"):
        return False
    
    print("[OK] Virtual environment created")
    return True


def get_pip_path():
    """Get the pip executable path for the venv."""
    if platform.system() == "Windows":
        return str(Path(".venv/Scripts/pip.exe"))
    return str(Path(".venv/bin/pip"))


def get_python_path():
    """Get the Python executable path for the venv."""
    if platform.system() == "Windows":
        return str(Path(".venv/Scripts/python.exe"))
    return str(Path(".venv/bin/python"))


def install_pytorch(has_gpu: bool):
    """Install PyTorch with or without CUDA."""
    pip = get_pip_path()
    
    print("[INFO] Installing PyTorch...")
    
    if has_gpu:
        index_url = "https://download.pytorch.org/whl/cu121"
        print("[INFO] Using CUDA 12.1 version")
    else:
        index_url = "https://download.pytorch.org/whl/cpu"
        print("[INFO] Using CPU-only version")
    
    cmd = f"{pip} install torch torchaudio --index-url {index_url}"
    return run_command(cmd)


def install_dependencies():
    """Install all other dependencies."""
    pip = get_pip_path()
    
    packages = [
        # Audio processing
        "yt-dlp pydub librosa soundfile scipy noisereduce",
        # Transcription
        "openai-whisper faster-whisper",
        # ML
        "transformers accelerate datasets einops safetensors",
        # TTS
        "encodec vocos phonemizer",
        # API
        "fastapi uvicorn websockets python-multipart aiohttp",
        # Utils
        "numpy pandas tqdm pyyaml python-dotenv loguru typer rich",
    ]
    
    print("[INFO] Installing dependencies...")
    
    for pkg_group in packages:
        if not run_command(f"{pip} install {pkg_group}"):
            print(f"[WARN] Some packages in '{pkg_group}' failed to install")
    
    return True


def verify_installation():
    """Verify the installation."""
    python = get_python_path()
    
    print("\n[INFO] Verifying installation...")
    
    # Check PyTorch and CUDA
    check_script = """
import torch
print(f"  PyTorch: {torch.__version__}")
print(f"  CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"  GPU: {torch.cuda.get_device_name(0)}")
"""
    subprocess.run(f'{python} -c "{check_script}"', shell=True)
    
    # Check Whisper
    check_whisper = """
try:
    import whisper
    print(f"  Whisper: {whisper.__version__}")
except: pass
try:
    from faster_whisper import WhisperModel
    print("  faster-whisper: OK")
except: pass
"""
    subprocess.run(f'{python} -c "{check_whisper}"', shell=True)


def install_ffmpeg_windows():
    """Install ffmpeg on Windows."""
    # Try winget first (Windows 10/11)
    print("[INFO] Attempting to install ffmpeg with winget...")
    result = subprocess.run("winget install Gyan.FFmpeg --accept-package-agreements --accept-source-agreements", 
                          shell=True, capture_output=True, text=True)
    if result.returncode == 0:
        print("[OK] ffmpeg installed via winget")
        print("[INFO] You may need to restart your terminal for ffmpeg to be available")
        return True
    
    # Try chocolatey
    print("[INFO] winget failed, trying chocolatey...")
    result = subprocess.run("choco install ffmpeg -y", shell=True, capture_output=True, text=True)
    if result.returncode == 0:
        print("[OK] ffmpeg installed via chocolatey")
        return True
    
    # Manual download as fallback
    print("[INFO] Downloading ffmpeg manually...")
    try:
        import urllib.request
        import zipfile
        
        ffmpeg_url = "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip"
        ffmpeg_zip = Path("ffmpeg.zip")
        ffmpeg_dir = Path("ffmpeg")
        
        print(f"  Downloading from {ffmpeg_url}...")
        urllib.request.urlretrieve(ffmpeg_url, ffmpeg_zip)
        
        print("  Extracting...")
        with zipfile.ZipFile(ffmpeg_zip, 'r') as zip_ref:
            zip_ref.extractall(ffmpeg_dir)
        
        # Find the bin folder
        for item in ffmpeg_dir.rglob("ffmpeg.exe"):
            bin_path = item.parent
            print(f"[OK] ffmpeg extracted to: {bin_path.absolute()}")
            print(f"[INFO] Add this to your PATH: {bin_path.absolute()}")
            
            # Try to add to PATH for current session
            os.environ["PATH"] = str(bin_path.absolute()) + os.pathsep + os.environ["PATH"]
            break
        
        # Cleanup zip
        ffmpeg_zip.unlink()
        return True
        
    except Exception as e:
        print(f"[ERROR] Manual download failed: {e}")
        return False


def check_ffmpeg():
    """Check if ffmpeg is installed, install if missing."""
    result = subprocess.run("ffmpeg -version", shell=True, capture_output=True)
    if result.returncode != 0:
        print("\n[WARN] ffmpeg not found!")
        
        if platform.system() == "Windows":
            if not install_ffmpeg_windows():
                print("[ERROR] Could not install ffmpeg automatically")
                print("  Please install manually from: https://ffmpeg.org/download.html")
                return False
        elif platform.system() == "Darwin":
            print("[INFO] Installing ffmpeg with Homebrew...")
            if not run_command("brew install ffmpeg"):
                print("[ERROR] Failed to install ffmpeg")
                print("  Please install manually: brew install ffmpeg")
                return False
            print("[OK] ffmpeg installed")
        else:
            print("[INFO] Installing ffmpeg with apt...")
            if not run_command("sudo apt update && sudo apt install -y ffmpeg"):
                print("[ERROR] Failed to install ffmpeg")
                print("  Please install manually: sudo apt install ffmpeg")
                return False
            print("[OK] ffmpeg installed")
    else:
        print("[OK] ffmpeg is installed")
    
    return True


def main():
    print("")
    print("=" * 50)
    print("  Aichika-chan Voice Cloning Setup")
    print("=" * 50)
    print("")
    
    # Check Python
    if not check_python_version():
        sys.exit(1)
    
    # Check GPU
    has_gpu = check_nvidia_gpu()
    
    # Create venv
    if not create_venv():
        print("[ERROR] Failed to create virtual environment")
        sys.exit(1)
    
    # Upgrade pip
    pip = get_pip_path()
    run_command(f"{pip} install --upgrade pip")
    
    # Install PyTorch
    if not install_pytorch(has_gpu):
        print("[ERROR] Failed to install PyTorch")
        sys.exit(1)
    
    # Install other dependencies
    install_dependencies()
    
    # Check ffmpeg
    check_ffmpeg()
    
    # Verify
    verify_installation()
    
    print("")
    print("=" * 50)
    print("  Setup Complete!")
    print("=" * 50)
    print("")
    
    if platform.system() == "Windows":
        print("To activate the environment:")
        print("  .venv\\Scripts\\activate")
    else:
        print("To activate the environment:")
        print("  source .venv/bin/activate")
    
    print("")
    print("To get started:")
    print("  python run.py --help")
    print("")


if __name__ == "__main__":
    main()
