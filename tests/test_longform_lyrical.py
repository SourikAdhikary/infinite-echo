"""
Longform lyrical test for ACE-Step 1.5.

Single-track generation with fixed lyrics at 90s duration.
No scheduler, no broadcast stream, no DJ. Just music generation + save to file.

Usage:
    uv run python tests/test_longform_lyrical.py

Abort criteria (check after generation):
- Output < 80s duration → ACE-Step truncated. Cap duration.
- Vocals unintelligible / repetitive after 45s → lyric mode degrades. Cap duration.
- Generation time > 150s → non-linear scaling. Investigate before scaling up.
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


# Fixed lyrics for 90s test. Structured with section tags that ACE-Step's lyric encoder uses.
FIXED_LYRICS_90S = """\
[Verse 1]
The city hums a secret underneath the streetlights glow
We are chasing every shadow where the midnight rivers flow
In the quiet between heartbeats I can hear you call my name
Let the static lift us higher let it burn away the shame

[Chorus]
We are more than echoes in the dark
More than flicker more than spark
If the world forgets our song
We will sing it twice as long

[Verse 2]
Every rooftop holds a story every alley holds a dream
We are stitching broken moments into something that can gleam
With a pocket full of starlight and a head full of the past
We are building bridges out of every shadow that we cast

[Chorus]
We are more than echoes in the dark
More than flicker more than spark
If the world forgets our song
We will sing it twice as long

[Bridge]
Hold your breath and count the seconds
Hold the line against the night
Every ending is a doorway
Every silence holds the light

[Chorus]
We are more than echoes in the dark
More than flicker more than spark
If the world forgets our song
We will sing it twice as long

[Outro]
And the echo finds us
And the echo finds us
And the echo finds us home
"""

PROMPT = "Dreamy synthpop with intimate vocals, wide chorus, and a driving 80s beat"
GENRE = "synthpop"
MOOD = "introspective"
VOCAL_LANGUAGE = "en"
DURATION_SECONDS = 90.0
INFERENCE_STEPS = 8
OUTPUT_PATH = Path("outputs/longform_lyrical_90s.wav")


def main():
    print("=" * 60)
    print("Longform Lyrical Test: 90s with fixed lyrics")
    print("=" * 60)
    print(f"Duration target: {DURATION_SECONDS}s")
    print(f"Lyrics: {len(FIXED_LYRICS_90S)} chars, {len(FIXED_LYRICS_90S.splitlines())} lines")
    print()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    gen = MusicGenerator(
        config_path="acestep-v15-turbo",
        backend="mlx",
        device="mps",
        init_llm=False,
    )

    t0 = time.perf_counter()

    try:
        track, metrics = gen.generate(
            prompt=PROMPT,
            duration_seconds=DURATION_SECONDS,
            genre=GENRE,
            mood=MOOD,
            lyrics=FIXED_LYRICS_90S,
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

    # Save output
    samples = track.audio_samples
    if samples is None or len(samples) == 0:
        print("[FAIL] No audio samples produced")
        gen.unload()
        return 1

    # De-interleave stereo: samples is [L0, R0, L1, R1, ...] float32
    stereo = samples.reshape(-1, CHANNELS).T  # shape [2, n_frames]
    sf.write(str(OUTPUT_PATH), stereo.T, samplerate=SAMPLE_RATE, subtype="PCM_16")

    actual_duration = len(samples) / (SAMPLE_RATE * CHANNELS)
    rtf = wall_time / DURATION_SECONDS

    print()
    print("=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(f"Target duration:     {DURATION_SECONDS:.1f}s")
    print(f"Actual duration:     {actual_duration:.1f}s")
    print(f"Wall-clock time:     {wall_time:.1f}s")
    print(f"RTF:                 {rtf:.2f}")
    print(f"Peak memory (reported): {metrics.peak_memory_gb:.2f}GB")
    print(f"Output file:         {OUTPUT_PATH}")
    print()

    # Abort criteria check
    print("=" * 60)
    print("ABORT CHECK")
    print("=" * 60)
    failed = False

    if actual_duration < 80:
        print(f"[FAIL] Output truncated: {actual_duration:.1f}s < 80s")
        failed = True
    else:
        print(f"[PASS] Duration OK: {actual_duration:.1f}s")

    if rtf > 1.0:
        print(f"[FAIL] RTF > 1.0: {rtf:.2f}. Cannot sustain real-time.")
        failed = True
    else:
        print(f"[PASS] RTF OK: {rtf:.2f}")

    if wall_time > 150:
        print(f"[WARN] Wall time very high: {wall_time:.1f}s. Non-linear scaling?")
    else:
        print(f"[PASS] Wall time reasonable: {wall_time:.1f}s")

    print()
    if failed:
        print("[RESULT] Test FAILED. Do not scale up. Investigate and retry.")
        return 1
    else:
        print("[RESULT] Test PASSED. Safe to scale up (try 120s next).")
        print("Listen to the output and check vocal coherence before scaling.")
        return 0

    gen.unload()


if __name__ == "__main__":
    sys.exit(main())
