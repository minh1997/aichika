"""
WebSocket client for real-time TTS streaming
Example client for the TTS API
"""

import asyncio
import json
import wave
import io
from pathlib import Path
from typing import Optional, Callable

import websockets
from loguru import logger


class TTSWebSocketClient:
    """WebSocket client for real-time TTS."""
    
    def __init__(
        self,
        server_url: str = "ws://localhost:8000/ws/synthesize",
        on_audio_chunk: Optional[Callable[[bytes], None]] = None,
        on_complete: Optional[Callable[[dict], None]] = None
    ):
        """
        Initialize client.
        
        Args:
            server_url: WebSocket server URL
            on_audio_chunk: Callback for audio chunks
            on_complete: Callback when synthesis completes
        """
        self.server_url = server_url
        self.on_audio_chunk = on_audio_chunk
        self.on_complete = on_complete
        self.websocket = None
        self.audio_buffer = bytearray()
        
    async def connect(self) -> None:
        """Connect to the server."""
        self.websocket = await websockets.connect(self.server_url)
        logger.info(f"Connected to {self.server_url}")
    
    async def disconnect(self) -> None:
        """Disconnect from the server."""
        if self.websocket:
            await self.websocket.close()
            logger.info("Disconnected")
    
    async def synthesize(
        self,
        text: str,
        speed: float = 1.0,
        temperature: float = 0.7
    ) -> bytes:
        """
        Synthesize text to speech.
        
        Args:
            text: Japanese text to synthesize
            speed: Speech speed
            temperature: Sampling temperature
            
        Returns:
            Complete audio as bytes
        """
        if not self.websocket:
            await self.connect()
        
        # Send request
        request = {
            "text": text,
            "speed": speed,
            "temperature": temperature
        }
        await self.websocket.send(json.dumps(request))
        
        # Receive responses
        self.audio_buffer = bytearray()
        
        while True:
            message = await self.websocket.recv()
            
            if isinstance(message, bytes):
                # Audio chunk
                self.audio_buffer.extend(message)
                if self.on_audio_chunk:
                    self.on_audio_chunk(message)
            else:
                # JSON message
                data = json.loads(message)
                
                if data.get("status") == "complete":
                    if self.on_complete:
                        self.on_complete(data)
                    break
                elif "error" in data:
                    raise Exception(data["error"])
        
        return bytes(self.audio_buffer)
    
    async def synthesize_stream(
        self,
        text: str,
        speed: float = 1.0,
        temperature: float = 0.7
    ):
        """
        Stream synthesized audio chunks.
        
        Args:
            text: Japanese text to synthesize
            speed: Speech speed
            temperature: Sampling temperature
            
        Yields:
            Audio chunks as bytes
        """
        if not self.websocket:
            await self.connect()
        
        # Send request
        request = {
            "text": text,
            "speed": speed,
            "temperature": temperature
        }
        await self.websocket.send(json.dumps(request))
        
        # Receive responses
        while True:
            message = await self.websocket.recv()
            
            if isinstance(message, bytes):
                yield message
            else:
                data = json.loads(message)
                if data.get("status") == "complete":
                    break
                elif "error" in data:
                    raise Exception(data["error"])


class TTSHTTPClient:
    """HTTP client for TTS API."""
    
    def __init__(self, base_url: str = "http://localhost:8000"):
        """
        Initialize client.
        
        Args:
            base_url: API base URL
        """
        self.base_url = base_url.rstrip("/")
    
    async def synthesize(
        self,
        text: str,
        speed: float = 1.0,
        temperature: float = 0.7
    ) -> bytes:
        """
        Synthesize text and get audio.
        
        Args:
            text: Japanese text
            speed: Speech speed
            temperature: Sampling temperature
            
        Returns:
            Audio bytes
        """
        import aiohttp
        
        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"{self.base_url}/synthesize/stream",
                json={
                    "text": text,
                    "speed": speed,
                    "temperature": temperature
                }
            ) as response:
                if response.status != 200:
                    error = await response.text()
                    raise Exception(f"API error: {error}")
                
                return await response.read()
    
    async def health_check(self) -> dict:
        """Check API health."""
        import aiohttp
        
        async with aiohttp.ClientSession() as session:
            async with session.get(f"{self.base_url}/health") as response:
                return await response.json()
    
    def synthesize_sync(
        self,
        text: str,
        speed: float = 1.0,
        temperature: float = 0.7
    ) -> bytes:
        """Synchronous version of synthesize."""
        import requests
        
        response = requests.post(
            f"{self.base_url}/synthesize/stream",
            json={
                "text": text,
                "speed": speed,
                "temperature": temperature
            }
        )
        
        if response.status_code != 200:
            raise Exception(f"API error: {response.text}")
        
        return response.content


def save_audio(audio_bytes: bytes, output_path: str) -> None:
    """Save audio bytes to file."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as f:
        f.write(audio_bytes)
    logger.info(f"Saved to {output_path}")


async def main():
    """Example usage of TTS clients."""
    import argparse
    
    parser = argparse.ArgumentParser(description="TTS Client")
    parser.add_argument("--text", type=str, required=True, help="Text to synthesize")
    parser.add_argument("--output", type=str, default="output.wav", help="Output file")
    parser.add_argument("--server", type=str, default="localhost:8000", help="Server address")
    parser.add_argument("--websocket", action="store_true", help="Use WebSocket instead of HTTP")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=0.7)
    
    args = parser.parse_args()
    
    if args.websocket:
        client = TTSWebSocketClient(f"ws://{args.server}/ws/synthesize")
        try:
            audio = await client.synthesize(
                args.text,
                speed=args.speed,
                temperature=args.temperature
            )
            save_audio(audio, args.output)
        finally:
            await client.disconnect()
    else:
        client = TTSHTTPClient(f"http://{args.server}")
        audio = await client.synthesize(
            args.text,
            speed=args.speed,
            temperature=args.temperature
        )
        save_audio(audio, args.output)


if __name__ == "__main__":
    asyncio.run(main())
