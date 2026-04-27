"""Test mlx-audio Kokoro TTS generation v2."""
import sys
sys.path.insert(0, "/Users/sourik/Projects/ACE-Step-1.5")

import time
import numpy as np

try:
    from mlx_audio.tts.utils import load_model
    from mlx_audio.tts.generate import remove_silence_on_both_ends

    print("Loading Kokoro model from HF...")
    model = load_model("prince-canuma/Kokoro-82M")
    print(f"Model loaded: sample_rate={model.config.sample_rate}")

    text = "Welcome to Infinite Echo. Your autonomous AI radio station."
    print(f"Synthesizing: '{text}'")

    t0 = time.time()
    results = list(model.generate(text=text, voice="af_bella", speed=1.0, lang_code="a"))
    t1 = time.time()

    print(f"Generated {len(results)} segments in {t1-t0:.2f}s")

    all_audio = []
    for r in results:
        print(f"  Segment {r.segment_idx}: {r.audio_duration}, RTF={r.real_time_factor}")
        # r.audio is mx.array, convert to numpy
        audio_np = np.array(r.audio)
        all_audio.append(audio_np)

    if all_audio:
        full_audio = np.concatenate(all_audio)
        print(f"Total audio: {len(full_audio)} samples @ {results[0].sample_rate}Hz = {len(full_audio)/results[0].sample_rate:.2f}s")
        print(f"Audio range: [{full_audio.min():.4f}, {full_audio.max():.4f}]")

except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
