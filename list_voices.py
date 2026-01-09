"""List all available Japanese voices"""
import asyncio
import edge_tts

async def main():
    voices = await edge_tts.list_voices()
    jp_voices = [v for v in voices if v['Locale'].startswith('ja-JP')]
    print("Available Japanese voices:")
    for v in jp_voices:
        print(f"  {v['ShortName']} - {v['Gender']}")

asyncio.run(main())
