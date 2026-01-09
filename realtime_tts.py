"""
Real-time Japanese TTS - Plays audio directly through speakers
"""

import asyncio
import io
import sys

print("=" * 60)
print("Real-time Japanese TTS")
print("=" * 60)

# Install required packages if needed
try:
    import edge_tts
    import pygame
except ImportError:
    print("Installing required packages...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "edge-tts", "pygame", "-q"])
    import edge_tts
    import pygame

# Initialize pygame mixer for audio playback
pygame.mixer.init()

async def speak_japanese(text: str, voice: str = "ja-JP-NanamiNeural"):
    """Speak Japanese text in real-time"""
    print(f"\n🎤 Speaking: {text}")
    print(f"   Voice: {voice}")
    
    # Generate audio to memory buffer
    communicate = edge_tts.Communicate(text, voice)
    audio_data = b""
    
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            audio_data += chunk["data"]
    
    # Play from memory buffer
    audio_buffer = io.BytesIO(audio_data)
    pygame.mixer.music.load(audio_buffer, "mp3")
    pygame.mixer.music.play()
    
    # Wait for playback to finish
    while pygame.mixer.music.get_busy():
        await asyncio.sleep(0.1)
    
    print("   ✓ Done!")

async def interactive_mode():
    """Interactive TTS - type text and hear it spoken"""
    print("\n" + "=" * 60)
    print("Interactive Mode - Type Japanese text to hear it!")
    print("Commands: 'quit' to exit, 'voice X' to change voice")
    print("=" * 60)
    
    voices = {
        "1": "ja-JP-NanamiNeural",   # Female
        "2": "ja-JP-KeitaNeural",    # Male
    }
    
    print("\nAvailable voices:")
    for num, name in voices.items():
        print(f"  {num}: {name}")
    
    current_voice = "ja-JP-NanamiNeural"
    print(f"\nCurrent voice: {current_voice}")
    print("-" * 60)
    
    while True:
        try:
            text = input("\n📝 Enter text (or 'quit'): ").strip()
            
            if text.lower() == 'quit':
                print("👋 Goodbye!")
                break
            
            if text.lower().startswith('voice '):
                voice_num = text.split()[1]
                if voice_num in voices:
                    current_voice = voices[voice_num]
                    print(f"   Changed to: {current_voice}")
                else:
                    print(f"   Unknown voice. Use 1 or 2.")
                continue
            
            if text:
                await speak_japanese(text, current_voice)
                
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break

async def demo():
    """Demo with sample Japanese phrases"""
    phrases = [
        "こんにちは！私はアイチカです。",
        "今日はとても良い天気ですね。",
        "何かお手伝いできることはありますか？",
        "ありがとうございます！またお話しましょう。",
    ]
    
    print("\n🎵 Playing demo phrases...")
    
    for phrase in phrases:
        await speak_japanese(phrase)
        await asyncio.sleep(0.5)

if __name__ == "__main__":
    print("\nChoose mode:")
    print("  1. Demo (play sample phrases)")
    print("  2. Interactive (type your own text)")
    
    choice = input("\nEnter choice (1/2): ").strip()
    
    if choice == "1":
        asyncio.run(demo())
    else:
        asyncio.run(interactive_mode())
    
    pygame.mixer.quit()
