"""
stt_bench.py
Benchmark Speech-to-Text: MetalRT vs mlx-whisper

Usage:
    uv run python bench/stt_bench.py --audio samples/test_10s.wav --runs 10

Requires:
    - MetalRT installed (for MetalRT path)
    - mlx-whisper installed (for baseline path)
    - A test audio file (WAV, mono, 16kHz recommended for Whisper)

Output:
    Prints latency statistics and writes results to bench/results/stt.json
"""

import argparse
import json
import sys
import time
import wave
from pathlib import Path
from typing import List

# Add parent to path for infra imports
sys.path.insert(0, str(Path(__file__).parent.parent))

RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def load_audio_float32(path: str) -> List[float]:
    """Load a WAV file and return normalized float32 samples [-1, 1]."""
    with wave.open(path, "rb") as wf:
        nchannels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)

    if sampwidth == 2:
        import array
        samples = array.array("h", raw)
        return [s / 32768.0 for s in samples]
    else:
        raise ValueError(f"Unsupported sample width: {sampwidth}")


def bench_metalrt(audio_samples: List[float], runs: int):
    """Benchmark MetalRT Whisper Tiny."""
    try:
        from infra.metalrt_bindings import MetalRTManager
    except RuntimeError as e:
        print(f"[MetalRT] SKIP: {e}")
        return None

    mgr = MetalRTManager()
    # TODO: update model_path to actual downloaded weights
    model_path = str(Path.home() / "models" / "whisper-tiny-4bit-metalrt")

    print(f"[MetalRT] Loading Whisper from {model_path} ...")
    try:
        mgr.load_model("whisper", model_path, "stt")
    except MetalRTManager.__class__:
        print(f"[MetalRT] SKIP: model not found at {model_path}")
        return None

    times = []
    for i in range(runs):
        t0 = time.perf_counter()
        text = mgr.transcribe("whisper", audio_samples)
        t1 = time.perf_counter()
        lat = (t1 - t0) * 1000
        times.append(lat)
        print(f"  Run {i+1}/{runs}: {lat:.1f} ms -> '{text[:60]}...'")

    mgr.unload_model("whisper")
    return {
        "engine": "metalrt",
        "runs": runs,
        "mean_ms": sum(times) / len(times),
        "min_ms": min(times),
        "max_ms": max(times),
    }


def bench_mlx_whisper(audio_path: str, runs: int):
    """Benchmark mlx-whisper (Apple MLX)."""
    try:
        import mlx_whisper
    except ImportError:
        print("[mlx-whisper] SKIP: mlx-whisper not installed")
        return None

    times = []
    for i in range(runs):
        t0 = time.perf_counter()
        result = mlx_whisper.transcribe(audio_path)
        t1 = time.perf_counter()
        lat = (t1 - t0) * 1000
        times.append(lat)
        text = result.get("text", "")
        print(f"  Run {i+1}/{runs}: {lat:.1f} ms -> '{text[:60]}...'")

    return {
        "engine": "mlx_whisper",
        "runs": runs,
        "mean_ms": sum(times) / len(times),
        "min_ms": min(times),
        "max_ms": max(times),
    }


def main():
    parser = argparse.ArgumentParser(description="STT Benchmark")
    parser.add_argument("--audio", required=True, help="Path to test WAV file")
    parser.add_argument("--runs", type=int, default=10, help="Number of benchmark runs")
    args = parser.parse_args()

    audio_path = Path(args.audio)
    if not audio_path.exists():
        print(f"ERROR: Audio file not found: {audio_path}")
        sys.exit(1)

    print("=" * 60)
    print("STT Benchmark: MetalRT vs mlx-whisper")
    print("=" * 60)
    print(f"Audio file: {audio_path}")
    print(f"Runs: {args.runs}")
    print()

    audio_samples = load_audio_float32(str(audio_path))
    print(f"Loaded {len(audio_samples)} samples ({len(audio_samples)/16000:.1f}s @ 16kHz)")
    print()

    results = []

    print("--- MetalRT ---")
    r1 = bench_metalrt(audio_samples, args.runs)
    if r1:
        results.append(r1)
        print(f"Mean: {r1['mean_ms']:.1f} ms | Min: {r1['min_ms']:.1f} ms | Max: {r1['max_ms']:.1f} ms")
    print()

    print("--- mlx-whisper ---")
    r2 = bench_mlx_whisper(str(audio_path), args.runs)
    if r2:
        results.append(r2)
        print(f"Mean: {r2['mean_ms']:.1f} ms | Min: {r2['min_ms']:.1f} ms | Max: {r2['max_ms']:.1f} ms")
    print()

    out_file = RESULTS_DIR / "stt.json"
    out_file.write_text(json.dumps(results, indent=2))
    print(f"Results saved to {out_file}")


if __name__ == "__main__":
    main()
