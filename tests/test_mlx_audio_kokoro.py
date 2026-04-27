"""Test mlx-audio Kokoro TTS."""
import sys
sys.path.insert(0, "/Users/sourik/Projects/ACE-Step-1.5")

try:
    from mlx_audio.tts.models.kokoro import KokoroPipeline
    print("mlx-audio KokoroPipeline imported")
except Exception as e:
    print(f"Import failed: {e}")
    import traceback
    traceback.print_exc()
