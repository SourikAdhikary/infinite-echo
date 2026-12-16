"""
Real DJ test: Load Qwen3-4B + Kokoro and generate one interstitial.

This validates the full DJ pipeline with actual models.
Expected memory: ~2.8GB (Qwen3-4B-4bit + Kokoro-82M)
"""
import sys
sys.path.insert(0, "/Users/sourik/Projects/infinite-echo")

import numpy as np
import time

from pipeline.broadcast import CHANNELS, SAMPLE_RATE
from pipeline.dj_interstitial import DJInterstitial
from pipeline.scheduler import Track


def main():
    print("=" * 60)
    print("Real DJ Pipeline Test")
    print("=" * 60)

    t0 = time.time()

    # Load DJ with real models (resident mode -- loads at init)
    dj = DJInterstitial(
        model_path="mlx-community/Qwen3-4B-4bit",
        backend="mlx",
        tts_backend="mlx",
        mode="resident",
    )

    t1 = time.time()
    print(f"Model load time: {t1-t0:.1f}s")

    # Generate an interstitial
    current = Track(title="Midnight Rain", audio_samples=np.zeros(100, dtype=np.float32), duration_seconds=180.0, mood="ambient")
    next_track = Track(title="Solar Flare", audio_samples=np.zeros(100, dtype=np.float32), duration_seconds=180.0, mood="energetic")

    script = dj.generate(current, next_track)

    t2 = time.time()
    print(f"Generation time: {t2-t1:.1f}s")
    print(f"Total elapsed: {t2-t0:.1f}s")

    print(f"\nDJ said: '{script.text}'")
    print(f"Audio: {script.duration_seconds:.2f}s, samples={len(script.audio_samples)}, sr={SAMPLE_RATE} stereo")
    print(f"Audio range: [{script.audio_samples.min():.4f}, {script.audio_samples.max():.4f}]")

    # Save to file for listening validation
    import wave
    with wave.open("/Users/sourik/Projects/infinite-echo/tests/dj_test_output.wav", "w") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(2)  # int16
        wf.setframerate(SAMPLE_RATE)
        int16_audio = (script.audio_samples * 32767).astype(np.int16)
        wf.writeframes(int16_audio.tobytes())
    print("Saved to tests/dj_test_output.wav")

    print("\n[OK] Real DJ test complete")


if __name__ == "__main__":
    main()
