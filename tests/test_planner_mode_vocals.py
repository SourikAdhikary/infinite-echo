"""
Test ACE-Step 1.5 in Planner Mode (thinking=True with LM).
Goal: Determine if vocals emerge when the 5Hz LM generates a blueprint
before the DiT renders the audio.

Uses short duration (30s) for fast iteration.
"""

from __future__ import annotations

import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import soundfile as sf

from pipeline.broadcast import CHANNELS, SAMPLE_RATE
from pipeline.music_gen import MusicGenerator, GenerationMetrics

# Structured lyrics with section tags
TEST_LYRICS = """\
[Verse 1]
Walking down the neon street
Echoes of a distant beat
In my heart a melody
That only you can hear

[Chorus]
We are the sound of the night
Dancing in the pale moonlight
Every step a symphony
You and me we are free
"""

PROMPT = "Dreamy synthpop with intimate lead vocals, wide chorus, 80s beat"
GENRE = "synthpop"
MOOD = "introspective"
VOCAL_LANGUAGE = "en"
DURATION_SECONDS = 30.0
INFERENCE_STEPS = 8  # turbo default; can increase later
OUTPUT_PATH = Path("outputs/planner_mode_vocals_30s.wav")


def main():
    print("=" * 60)
    print("Planner Mode Vocal Test: LM-enabled blueprint generation")
    print("=" * 60)
    print(f"Duration target: {DURATION_SECONDS}s")
    print(f"Lyrics lines: {len(TEST_LYRICS.splitlines())}")
    print(f"Inference steps: {INFERENCE_STEPS}")
    print()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    gen = MusicGenerator(
        config_path="acestep-v15-turbo",
        backend="mlx",
        device="mps",
        init_llm=True,   # <<< KEY: enable 5Hz LM for planner mode
    )

    t0 = time.perf_counter()

    try:
        track, metrics = gen.generate(
            prompt=PROMPT,
            duration_seconds=DURATION_SECONDS,
            genre=GENRE,
            mood=MOOD,
            lyrics=TEST_LYRICS,
            instrumental=False,
            vocal_language=VOCAL_LANGUAGE,
            inference_steps=INFERENCE_STEPS,
        )
    except Exception as e:
        print(f"[FAIL] Generation error: {e}")
        traceback.print_exc()
        gen.unload()
        return 1

    t1 = time.perf_counter()
    wall_time = t1 - t0

    samples = track.audio_samples
    if samples is None or len(samples) == 0:
        print("[FAIL] No audio samples produced")
        gen.unload()
        return 1

    # De-interleave stereo
    stereo = samples.reshape(-1, CHANNELS).T
    sf.write(str(OUTPUT_PATH), stereo.T, samplerate=SAMPLE_RATE, subtype="PCM_16")

    actual_duration = len(samples) / (SAMPLE_RATE * CHANNELS)
    rtf = wall_time / DURATION_SECONDS

    print()
    print("=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(f"Target duration:   {DURATION_SECONDS:.1f}s")
    print(f"Actual duration:   {actual_duration:.1f}s")
    print(f"Wall-clock time:   {wall_time:.1f}s")
    print(f"RTF:               {rtf:.2f}")
    print(f"Peak memory:       {metrics.peak_memory_gb:.2f}GB")
    print(f"Output file:       {OUTPUT_PATH}")
    print()

    if rtf > 1.0:
        print(f"[WARN] RTF > 1.0: {rtf:.2f}. May not sustain real-time in broadcast.")
    else:
        print(f"[PASS] RTF OK: {rtf:.2f}")

    print()
    print("[RESULT] Generation complete. LISTEN to the output.")
    print("Key question: Are there sung vocals, or still instrumental only?")
    gen.unload()
    return 0


if __name__ == "__main__":
    sys.exit(main())
