"""
Vocal Prompting Hypothesis Test for ACE-Step 1.5 Turbo.

Tests 4 variants in a single run to isolate why vocals are missing.
All use 90s duration, 8 steps, turbo model.

Variant A: Control — current prompt + lyrics WITH section headers ([Verse 1], etc.)
Variant B: Strip headers — same lyrics, plain text only (line breaks preserved)
Variant C: Aggressive vocal prompt — explicit "lead vocal" language + plain lyrics
Variant D: Negative control — explicit "no vocals, instrumental only" caption + empty lyrics

Hypotheses:
H1: Section headers ([Verse 1]) tokenize as <unk> and corrupt the lyric embedding signal.
H2: Caption specificity matters — "intimate vocals" is too weak vs "clear lead vocal".
H3: 8-step turbo simply cannot render intelligible vocals regardless of prompting.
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
from pipeline.music_gen import MusicGenerator

# Shared base lyrics (the content from test_longform_lyrical.py)
LYRICS_WITH_HEADERS = """\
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

LYRICS_PLAIN = """\
The city hums a secret underneath the streetlights glow
We are chasing every shadow where the midnight rivers flow
In the quiet between heartbeats I can hear you call my name
Let the static lift us higher let it burn away the shame

We are more than echoes in the dark
More than flicker more than spark
If the world forgets our song
We will sing it twice as long

Every rooftop holds a story every alley holds a dream
We are stitching broken moments into something that can gleam
With a pocket full of starlight and a head full of the past
We are building bridges out of every shadow that we cast

We are more than echoes in the dark
More than flicker more than spark
If the world forgets our song
We will sing it twice as long

Hold your breath and count the seconds
Hold the line against the night
Every ending is a doorway
Every silence holds the light

We are more than echoes in the dark
More than flicker more than spark
If the world forgets our song
We will sing it twice as long

And the echo finds us
And the echo finds us
And the echo finds us home
"""

# Test matrix
VARIANTS = [
    {
        "id": "A",
        "name": "With section headers (control)",
        "prompt": "Dreamy synthpop with intimate vocals, wide chorus, and a driving 80s beat",
        "lyrics": LYRICS_WITH_HEADERS,
        "instrumental": False,
    },
    {
        "id": "B",
        "name": "Plain lyrics (no headers)",
        "prompt": "Dreamy synthpop with intimate vocals, wide chorus, and a driving 80s beat",
        "lyrics": LYRICS_PLAIN,
        "instrumental": False,
    },
    {
        "id": "C",
        "name": "Aggressive vocal prompt",
        "prompt": "Dreamy synthpop song featuring a clear powerful lead vocal performance singing English lyrics, wide chorus, driving 80s beat",
        "lyrics": LYRICS_PLAIN,
        "instrumental": False,
    },
    {
        "id": "D",
        "name": "Negative control (instrumental)",
        "prompt": "Dreamy synthpop instrumental track, no vocals, purely instrumental",
        "lyrics": "[Instrumental]",
        "instrumental": True,
    },
]

DURATION_SECONDS = 90.0
INFERENCE_STEPS = 8
OUTPUT_DIR = Path("outputs/vocal_tests")


def analyze_vocal_presence(wav_path: Path) -> dict:
    """Quick spectral analysis to detect potential vocal formants."""
    import librosa
    
    try:
        y, sr = librosa.load(str(wav_path), sr=22050, mono=True)
        
        # Compute mel spectrogram
        S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, fmax=8000)
        S_db = librosa.power_to_db(S, ref=np.max)
        
        # Vocal formants typically sit in 300-3400 Hz range
        # In mel bins, this is roughly bins 10-60 (depends on n_mels)
        freq_bins = librosa.mel_frequencies(n_mels=128, fmax=8000)
        vocal_mask = (freq_bins >= 300) & (freq_bins <= 3400)
        non_vocal_mask = (freq_bins >= 4000) & (freq_bins <= 8000)
        
        vocal_energy = np.mean(S_db[vocal_mask, :])
        non_vocal_energy = np.mean(S_db[non_vocal_mask, :])
        
        # Zero crossings: vocals have moderate ZCR (consonants), 
        # pure instruments like synth pads have very low ZCR
        zcr = np.mean(librosa.feature.zero_crossing_rate(y))
        
        # Spectral centroid: vocals tend to have moderate centroid
        centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
        
        return {
            "vocal_band_energy_db": float(vocal_energy),
            "high_band_energy_db": float(non_vocal_energy),
            "energy_ratio": float(vocal_energy - non_vocal_energy),
            "zero_crossing_rate": float(zcr),
            "spectral_centroid_hz": float(centroid),
            "duration_s": float(len(y) / sr),
        }
    except Exception as e:
        return {"error": str(e)}


def generate_variant(gen: MusicGenerator, variant: dict) -> dict:
    """Generate one variant and return results dict."""
    vid = variant["id"]
    print(f"\n{'='*60}")
    print(f"Variant {vid}: {variant['name']}")
    print(f"{'='*60}")
    print(f"Prompt: {variant['prompt']}")
    print(f"Lyrics: {len(variant['lyrics'])} chars")
    print(f"Instrumental: {variant['instrumental']}")
    
    output_path = OUTPUT_DIR / f"variant_{vid}_{DURATION_SECONDS:.0f}s.wav"
    
    t0 = time.perf_counter()
    try:
        track, metrics = gen.generate(
            prompt=variant["prompt"],
            duration_seconds=DURATION_SECONDS,
            genre="synthpop",
            mood="introspective",
            lyrics=variant["lyrics"],
            instrumental=variant["instrumental"],
            vocal_language="en",
            inference_steps=INFERENCE_STEPS,
        )
    except Exception as e:
        print(f"[FAIL] Generation error: {e}")
        traceback.print_exc()
        return {"id": vid, "success": False, "error": str(e)}
    
    t1 = time.perf_counter()
    wall_time = t1 - t0
    
    samples = track.audio_samples
    if samples is None or len(samples) == 0:
        print("[FAIL] No audio samples produced")
        return {"id": vid, "success": False, "error": "No audio samples"}
    
    # Save WAV
    stereo = samples.reshape(-1, CHANNELS).T
    sf.write(str(output_path), stereo.T, samplerate=SAMPLE_RATE, subtype="PCM_16")
    
    # Analyze
    analysis = analyze_vocal_presence(output_path)
    
    result = {
        "id": vid,
        "name": variant["name"],
        "success": True,
        "output_path": str(output_path),
        "wall_time": wall_time,
        "rtf": wall_time / DURATION_SECONDS,
        "actual_duration": len(samples) / (SAMPLE_RATE * CHANNELS),
        **analysis,
    }
    
    print(f"[DONE] RTF={result['rtf']:.2f}, wall={wall_time:.1f}s")
    print(f"[ANALYSIS] vocal_band={result.get('vocal_band_energy_db', 'N/A'):.1f}dB, "
          f"zcr={result.get('zero_crossing_rate', 'N/A'):.4f}, "
          f"centroid={result.get('spectral_centroid_hz', 'N/A'):.0f}Hz")
    
    return result


def main():
    print("=" * 60)
    print("VOCAL PROMPTING HYPOTHESIS TEST")
    print("=" * 60)
    print(f"Duration: {DURATION_SECONDS}s | Steps: {INFERENCE_STEPS} | Model: turbo")
    print(f"Output dir: {OUTPUT_DIR}")
    print()
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    gen = MusicGenerator(
        config_path="acestep-v15-turbo",
        backend="mlx",
        device="mps",
        init_llm=False,
    )
    
    results = []
    for variant in VARIANTS:
        result = generate_variant(gen, variant)
        results.append(result)
    
    gen.unload()
    
    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    for r in results:
        print(f"\nVariant {r['id']} ({r['name']}):")
        if not r.get("success"):
            print(f"  [FAIL] {r.get('error')}")
            continue
        print(f"  RTF: {r['rtf']:.2f} | Duration: {r['actual_duration']:.1f}s")
        print(f"  Vocal band energy: {r.get('vocal_band_energy_db', 'N/A'):.1f} dB")
        print(f"  Energy ratio: {r.get('energy_ratio', 'N/A'):.1f} dB")
        print(f"  ZCR: {r.get('zero_crossing_rate', 'N/A'):.4f}")
        print(f"  Spectral centroid: {r.get('spectral_centroid_hz', 'N/A'):.0f} Hz")
        print(f"  File: {r['output_path']}")
    
    print("\n" + "=" * 60)
    print("INTERPRETATION GUIDE")
    print("=" * 60)
    print("""
Compare the four outputs. Listen to each WAV file.

If A (with headers) has no vocals but B (plain) DOES:
  -> H1 CONFIRMED: Section headers break lyric tokenization.

If B has no vocals but C (aggressive prompt) DOES:
  -> H2 CONFIRMED: Caption specificity is the bottleneck.

If B and C both have no vocals, but D also has no vocals:
  -> H3 LIKELY: 8-step turbo cannot render vocals. Test at 16 steps.

If ALL have vocals including D:
  -> Something else is wrong (check model weights, VAE decode, etc.)

Energy ratio > 10 dB and ZCR > 0.05 suggests vocal formants present.
Spectral centroid 800-2500 Hz is typical for sung vocals.
""")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
