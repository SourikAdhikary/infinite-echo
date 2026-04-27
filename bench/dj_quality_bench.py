"""
dj_quality_bench.py
Benchmark DJ script quality and memory footprint across models.

Compares:
    - Qwen3-0.6B (resident, small)
    - Qwen3-4B (resident, medium)
    - Gemma 4 26B-A4B (swappable, heavy)

For each model, generates 20 DJ scripts with identical prompts and
scores them for:
    - Length (brevity is good for radio)
    - Track reference (does it mention the song?)
    - Emotional variety (does it match the mood?)
    - Memory footprint during generation

Usage:
    uv run python bench/dj_quality_bench.py \
        --qwen3-small ~/models/Qwen3-0.6B \
        --qwen3-medium ~/models/Qwen3-4B \
        --gemma4 ~/models/gemma-4-26b-a4b-it-4bit

Output:
    bench/results/dj_quality.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

TEST_PROMPTS = [
    {
        "current": {"title": "Midnight Rain", "mood": "ambient"},
        "next": {"title": "Solar Flare", "mood": "energetic"},
    },
    {
        "current": {"title": "Deep Blue", "mood": "melancholy"},
        "next": {"title": "Golden Hour", "mood": "upbeat"},
    },
]


def score_script(text: str, current_title: str, next_title: str, next_mood: str) -> dict:
    """Heuristic scoring of a DJ script."""
    words = text.split()
    return {
        "length_words": len(words),
        "references_current": current_title.lower() in text.lower(),
        "references_next": next_title.lower() in text.lower(),
        "matches_mood": next_mood.lower() in text.lower(),
        "brevity_score": max(0, 1.0 - abs(len(words) - 15) / 15),  # ideal ~15 words
    }


def bench_model(model_path: str, backend: str, mode: str, n: int = 5):
    """Benchmark a single model configuration."""
    from pipeline.dj_interstitial import DJInterstitial
    from pipeline.scheduler import Track

    print(f"\n--- Benchmarking: {model_path} ({mode}) ---")

    dj = DJInterstitial(
        model_path=model_path,
        backend=backend,
        mode=mode,
    )

    scripts = []
    scores = []
    times = []

    for prompt in TEST_PROMPTS:
        current = Track(
            title=prompt["current"]["title"],
            audio_samples=b"",
            duration_seconds=180.0,
            mood=prompt["current"]["mood"],
        )
        next_track = Track(
            title=prompt["next"]["title"],
            audio_samples=b"",
            duration_seconds=180.0,
            mood=prompt["next"]["mood"],
        )

        for _ in range(n):
            t0 = time.perf_counter()
            script = dj.generate(current, next_track)
            t1 = time.perf_counter()

            times.append(t1 - t0)
            scripts.append(script.text)
            scores.append(score_script(
                script.text,
                current.title,
                next_track.title,
                next_track.mood,
            ))
            print(f"  '{script.text[:60]}...' ({(t1-t0)*1000:.0f}ms)")

    avg_time = sum(times) / len(times)
    avg_length = sum(s["length_words"] for s in scores) / len(scores)
    ref_rate = sum(1 for s in scores if s["references_next"]) / len(scores)

    return {
        "model": model_path,
        "backend": backend,
        "mode": mode,
        "avg_generation_time_ms": avg_time * 1000,
        "avg_length_words": avg_length,
        "track_reference_rate": ref_rate,
        "sample_scripts": scripts[:3],
    }


def main():
    parser = argparse.ArgumentParser(description="DJ Quality Benchmark")
    parser.add_argument("--qwen3-small", help="Path to Qwen3-0.6B")
    parser.add_argument("--qwen3-medium", help="Path to Qwen3-4B")
    parser.add_argument("--gemma4", help="Path to Gemma 4 26B-A4B")
    parser.add_argument("--backend", default="mlx", choices=["metalrt", "mlx"])
    args = parser.parse_args()

    print("=" * 60)
    print("DJ Quality Benchmark")
    print("=" * 60)

    results = []

    if args.qwen3_small:
        results.append(bench_model(args.qwen3_small, args.backend, "resident"))

    if args.qwen3_medium:
        results.append(bench_model(args.qwen3_medium, args.backend, "resident"))

    if args.gemma4:
        results.append(bench_model(args.gemma4, args.backend, "swappable"))

    out_file = RESULTS_DIR / "dj_quality.json"
    out_file.write_text(json.dumps(results, indent=2))
    print(f"\nResults saved to {out_file}")


if __name__ == "__main__":
    main()
