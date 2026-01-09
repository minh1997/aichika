"""
Real-time TTS API Server
FastAPI server with WebSocket support for streaming audio
"""

import os
import io
import json
import time
import asyncio
import wave
from pathlib import Path
from typing import Optional, Dict, Any
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, BackgroundTasks
from fastapi.responses import StreamingResponse, FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from loguru import logger

# Import inference engine
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.utils.config import load_config, setup_logging
from src.inference.tts_inference import TTSInference, TTSOutput


# Configuration
config = load_config()
api_config = config.get("api", {})

# Global TTS engine
tts_engine: Optional[TTSInference] = None


# Request/Response models
class SynthesizeRequest(BaseModel):
    """Request model for text synthesis."""
    text: str = Field(..., min_length=1, max_length=500, description="Japanese text to synthesize")
    speed: float = Field(default=1.0, ge=0.5, le=2.0, description="Speech speed")
    temperature: float = Field(default=0.7, ge=0.1, le=2.0, description="Sampling temperature")
    format: str = Field(default="wav", description="Output format (wav, mp3)")


class SynthesizeResponse(BaseModel):
    """Response model for synthesis metadata."""
    success: bool
    duration: float
    inference_time: float
    rtf: float
    text: str
    audio_url: Optional[str] = None


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model_loaded: bool
    gpu_available: bool
    version: str


# Lifespan management
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifespan."""
    global tts_engine
    
    # Startup
    setup_logging("INFO")
    logger.info("Starting TTS API server...")
    
    # Load model
    model_path = os.environ.get("TTS_MODEL_PATH", config.get("training", {}).get("output_dir", "./checkpoints/final"))
    
    if Path(model_path).exists():
        try:
            tts_engine = TTSInference(model_path, config)
            tts_engine.load_model()
            logger.info(f"Model loaded from {model_path}")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            tts_engine = None
    else:
        logger.warning(f"Model path not found: {model_path}")
        tts_engine = None
    
    yield
    
    # Shutdown
    logger.info("Shutting down TTS API server...")
    tts_engine = None


# Create FastAPI app
app = FastAPI(
    title="Aichika-chan TTS API",
    description="Real-time Japanese Text-to-Speech API",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Utility functions
def numpy_to_wav_bytes(audio: np.ndarray, sample_rate: int) -> bytes:
    """Convert numpy array to WAV bytes."""
    buffer = io.BytesIO()
    
    # Normalize and convert to int16
    audio_int16 = (audio * 32767).astype(np.int16)
    
    with wave.open(buffer, 'wb') as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)  # 16-bit
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(audio_int16.tobytes())
    
    buffer.seek(0)
    return buffer.read()


# API Endpoints
@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Check API health status."""
    import torch
    
    return HealthResponse(
        status="healthy" if tts_engine is not None else "degraded",
        model_loaded=tts_engine is not None,
        gpu_available=torch.cuda.is_available(),
        version="1.0.0"
    )


@app.post("/synthesize", response_model=SynthesizeResponse)
async def synthesize_text(request: SynthesizeRequest):
    """
    Synthesize speech from text.
    Returns metadata and audio file URL.
    """
    if tts_engine is None:
        raise HTTPException(status_code=503, detail="TTS model not loaded")
    
    try:
        output = tts_engine.synthesize(
            request.text,
            speed=request.speed,
            temperature=request.temperature
        )
        
        # Save to temp file
        output_dir = Path("./temp_audio")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        filename = f"tts_{int(time.time() * 1000)}.wav"
        output_path = output_dir / filename
        output.save(str(output_path))
        
        return SynthesizeResponse(
            success=True,
            duration=output.duration,
            inference_time=output.inference_time,
            rtf=output.rtf,
            text=request.text,
            audio_url=f"/audio/{filename}"
        )
        
    except Exception as e:
        logger.error(f"Synthesis error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/synthesize/stream")
async def synthesize_stream(request: SynthesizeRequest):
    """
    Synthesize speech and stream audio directly.
    Returns audio as streaming response.
    """
    if tts_engine is None:
        raise HTTPException(status_code=503, detail="TTS model not loaded")
    
    try:
        output = tts_engine.synthesize(
            request.text,
            speed=request.speed,
            temperature=request.temperature
        )
        
        audio_bytes = numpy_to_wav_bytes(output.audio, output.sample_rate)
        
        return StreamingResponse(
            io.BytesIO(audio_bytes),
            media_type="audio/wav",
            headers={
                "Content-Disposition": "attachment; filename=output.wav",
                "X-Duration": str(output.duration),
                "X-Inference-Time": str(output.inference_time),
            }
        )
        
    except Exception as e:
        logger.error(f"Streaming synthesis error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/audio/{filename}")
async def get_audio(filename: str):
    """Retrieve generated audio file."""
    file_path = Path("./temp_audio") / filename
    
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Audio file not found")
    
    return FileResponse(
        file_path,
        media_type="audio/wav",
        filename=filename
    )


# WebSocket for real-time streaming
class ConnectionManager:
    """Manage WebSocket connections."""
    
    def __init__(self):
        self.active_connections: list[WebSocket] = []
    
    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)
        logger.info(f"WebSocket connected. Total: {len(self.active_connections)}")
    
    def disconnect(self, websocket: WebSocket):
        self.active_connections.remove(websocket)
        logger.info(f"WebSocket disconnected. Total: {len(self.active_connections)}")
    
    async def send_audio(self, websocket: WebSocket, audio_bytes: bytes):
        await websocket.send_bytes(audio_bytes)
    
    async def send_json(self, websocket: WebSocket, data: dict):
        await websocket.send_json(data)


manager = ConnectionManager()


@app.websocket("/ws/synthesize")
async def websocket_synthesize(websocket: WebSocket):
    """
    WebSocket endpoint for real-time TTS streaming.
    
    Protocol:
    1. Client sends JSON: {"text": "...", "speed": 1.0, "temperature": 0.7}
    2. Server sends JSON: {"status": "processing", "text": "..."}
    3. Server sends binary: audio chunks
    4. Server sends JSON: {"status": "complete", "duration": ..., "rtf": ...}
    """
    await manager.connect(websocket)
    
    try:
        while True:
            # Receive request
            data = await websocket.receive_text()
            request = json.loads(data)
            
            text = request.get("text", "")
            speed = request.get("speed", 1.0)
            temperature = request.get("temperature", 0.7)
            
            if not text:
                await manager.send_json(websocket, {"error": "No text provided"})
                continue
            
            if tts_engine is None:
                await manager.send_json(websocket, {"error": "Model not loaded"})
                continue
            
            # Send processing status
            await manager.send_json(websocket, {
                "status": "processing",
                "text": text
            })
            
            try:
                # Generate audio
                output = tts_engine.synthesize(text, speed=speed, temperature=temperature)
                
                # Stream audio in chunks
                chunk_size = api_config.get("streaming", {}).get("chunk_size", 4096)
                audio_bytes = numpy_to_wav_bytes(output.audio, output.sample_rate)
                
                for i in range(0, len(audio_bytes), chunk_size):
                    chunk = audio_bytes[i:i + chunk_size]
                    await manager.send_audio(websocket, chunk)
                    await asyncio.sleep(0.001)  # Small delay to prevent overwhelming
                
                # Send completion status
                await manager.send_json(websocket, {
                    "status": "complete",
                    "duration": output.duration,
                    "inference_time": output.inference_time,
                    "rtf": output.rtf
                })
                
            except Exception as e:
                logger.error(f"WebSocket synthesis error: {e}")
                await manager.send_json(websocket, {"error": str(e)})
                
    except WebSocketDisconnect:
        manager.disconnect(websocket)
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
        manager.disconnect(websocket)


# Batch synthesis endpoint
class BatchRequest(BaseModel):
    """Request for batch synthesis."""
    texts: list[str] = Field(..., min_items=1, max_items=100)
    speed: float = Field(default=1.0)
    temperature: float = Field(default=0.7)


@app.post("/synthesize/batch")
async def synthesize_batch(request: BatchRequest, background_tasks: BackgroundTasks):
    """
    Queue batch synthesis job.
    Returns job ID for status checking.
    """
    if tts_engine is None:
        raise HTTPException(status_code=503, detail="TTS model not loaded")
    
    job_id = f"batch_{int(time.time() * 1000)}"
    
    # In production, this would be queued to a task worker
    # For now, we'll process synchronously
    
    results = []
    for i, text in enumerate(request.texts):
        try:
            output = tts_engine.synthesize(
                text,
                speed=request.speed,
                temperature=request.temperature
            )
            
            # Save audio
            output_dir = Path("./temp_audio") / job_id
            output_dir.mkdir(parents=True, exist_ok=True)
            
            filename = f"{i:04d}.wav"
            output.save(str(output_dir / filename))
            
            results.append({
                "index": i,
                "text": text,
                "duration": output.duration,
                "audio_url": f"/audio/{job_id}/{filename}"
            })
            
        except Exception as e:
            results.append({
                "index": i,
                "text": text,
                "error": str(e)
            })
    
    return {
        "job_id": job_id,
        "total": len(request.texts),
        "completed": len([r for r in results if "error" not in r]),
        "results": results
    }


@app.get("/audio/{job_id}/{filename}")
async def get_batch_audio(job_id: str, filename: str):
    """Retrieve audio from batch job."""
    file_path = Path("./temp_audio") / job_id / filename
    
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Audio file not found")
    
    return FileResponse(
        file_path,
        media_type="audio/wav",
        filename=filename
    )


# Cleanup endpoint
@app.delete("/cleanup")
async def cleanup_temp_files():
    """Clean up temporary audio files."""
    import shutil
    
    temp_dir = Path("./temp_audio")
    if temp_dir.exists():
        shutil.rmtree(temp_dir)
        temp_dir.mkdir()
    
    return {"status": "cleaned"}


def run_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    reload: bool = False
):
    """Run the API server."""
    import uvicorn
    
    uvicorn.run(
        "src.api.server:app",
        host=host,
        port=port,
        reload=reload,
        log_level="info"
    )


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="TTS API Server")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model-path", type=str, help="Path to TTS model")
    parser.add_argument("--reload", action="store_true")
    
    args = parser.parse_args()
    
    if args.model_path:
        os.environ["TTS_MODEL_PATH"] = args.model_path
    
    run_server(args.host, args.port, args.reload)
