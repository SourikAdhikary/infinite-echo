#!/usr/bin/env python3
"""Quick test: Does MLX DiT diffusion work in ACE-Step?"""
import sys, time
sys.path.insert(0, '.')
from pipeline.music_gen import MusicGenerator

print("Loading ACE-Step (backend=mlx)...")
gen = MusicGenerator(
    config_path='acestep-v15-turbo',
    backend='mlx',
    device='mps',
    init_llm=True,
)
print("Generating 10s track with 8 inference steps...")
t0 = time.time()
track, metrics = gen.generate(
    prompt='Ambient lo-fi with soft piano',
    duration_seconds=10.0,
    inference_steps=8,
)
t1 = time.time()
print(f"  Track: {track.title}")
print(f"  Duration: {track.duration_seconds:.1f}s")
print(f"  Samples: {len(track.audio_samples)}")
print(f"  Gen time: {metrics.generation_time_seconds:.1f}s")
print(f"  RTF: {metrics.rtf:.2f}")
print(f"  Wall time: {t1-t0:.1f}s")
gen.unload()
print("Done.")
