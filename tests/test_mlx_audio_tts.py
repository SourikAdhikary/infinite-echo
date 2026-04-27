"""Test mlx-audio Kokoro TTS generation."""
import sys
sys.path.insert(0, "/Users/sourik/Projects/ACE-Step-1.5")

import numpy as np

try:
    from mlx_audio.tts.models.kokoro import KokoroPipeline
    from huggingface_hub import hf_hub_download

    print("Loading Kokoro model...")
    # Download model files
    repo_id = "mlxaudio/Kokoro-82M"
    try:
        model_path = hf_hub_download(repo_id=repo_id, filename="kokoro-82M-v1.0-mlx.npz")
        config_path = hf_hub_download(repo_id=repo_id, filename="config.json")
        print(f"Model: {model_path}")
        print(f"Config: {config_path}")
    except Exception as e:
        print(f"Download error: {e}")
        # Try alternative repo
        repo_id = "hexgrad/Kokoro-82M"

    # Alternative: use the simpler generate API
    from mlx_audio.tts import generate as tts_generate
    print("Using mlx_audio.tts.generate")

    text = "Welcome to Infinite Echo."
    print(f"Synthesizing: '{text}'")

    result = tts_generate(
        text=text,
        model_path=repo_id,
        voice="af_bella",
        speed=1.0,
        lang_code="a",
    )
    print(f"Result type: {type(result)}")
    if hasattr(result, 'audio'):
        audio = result.audio
        print(f"Audio shape: {audio.shape if hasattr(audio, 'shape') else len(audio)}, dtype: {audio.dtype if hasattr(audio, 'dtype') else type(audio)}")
    elif isinstance(result, tuple):
        sr, audio = result
        print(f"Sample rate: {sr}, samples: {len(audio)}")
    else:
        print(f"Result: {result}")

except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
