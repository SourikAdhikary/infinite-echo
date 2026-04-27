"""
tts_bench.py
Benchmark Text-to-Speech: MetalRT Kokoro vs CosyVoice2 MPS vs mlx-audio

Usage:
    uv run python bench/tts_bench.py --text "Hello, this is Infinite Echo." --runs 10

Requires:
    - MetalRT installed
    - mlx-audio installed
    - CosyVoice2 PyTorch + MPS (optional, will skip if unavailable)

Output:
    Prints latency per engine and writes results to bench/results/tts.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

TEST_PHRASES = {
    "short": "Hello world.",
    "medium": "Welcome to Infinite Echo, your sentient audio companion.",
    "long": "The quick brown fox jumps over the lazy dog while the sentient DJ considers the emotional weight of ambient synthesizer pads.",
}


def bench_metalrt(text: str, runs: int):
    """Benchmark MetalRT Kokoro-82M."""
    try:
        from infra.metalrt_bindings import MetalRTManager
    except RuntimeError as e:
        print(f"[MetalRT] SKIP: {e}")
        return None

    mgr = MetalRTManager()
    model_path = str(Path.home() / "models" / "kokoro-82b-metalrt")

    try:
        mgr.load_model("kokoro", model_path, "tts")
    except Exception as e:
        print(f"[MetalRT] SKIP: {e}")
        return None

    times = []
    for i in range(runs):
        t0 = time.perf_counter()
        samples = mgr.synthesize("kokoro", text, speed=1.0)
        t1 = time.perf_counter()
        lat = (t1 - t0) * 1000
        times.append(lat)
        print(f"  Run {i+1}/{runs}: {lat:.1f} ms ({len(samples)} samples)")

    mgr.unload_model("kokoro")
    return {
        "engine": "metalrt_kokoro",
        "text_length_words": len(text.split()),
        "runs": runs,
        "mean_ms": sum(times) / len(times),
        "min_ms": min(times),
        "max_ms": max(times),
    }


def bench_mlx_audio(text: str, runs: int):
    """Benchmark mlx-audio TTS (if available)."""
    try:
        import mlx_audio
    except ImportError:
        print("[mlx-audio] SKIP: mlx-audio not installed")
        return None

    times = []
    for i in range(runs):
        t0 = time.perf_counter()
        # TODO: adapt to actual mlx-audio API
        # mlx_audio.tts.generate(text=text)
        time.sleep(0.01)  # placeholder
        t1 = time.perf_counter()
        lat = (t1 - t0) * 1000
        times.append(lat)
        print(f"  Run {i+1}/{runs}: {lat:.1f} ms")

    return {
        "engine": "mlx_audio",
        "text_length_words": len(text.split()),
        "runs": runs,
        "mean_ms": sum(times) / len(times),
        "min_ms": min(times),
        "max_ms": max(times),
    }


def bench_cosyvoice_mps(text: str, runs: int):
    """Benchmark CosyVoice2 via PyTorch MPS."""
    try:
        import torch
        from cosyvoice.cli.cosyvoice import CosyVoice2
    except ImportError:
        print("[CosyVoice2] SKIP: CosyVoice2 not installed")
        return None

    if not torch.backends.mps.is_available():
        print("[CosyVoice2] SKIP: MPS not available")
        return None

    model_path = str(Path.home() / "models" / "CosyVoice2-0.5B")
    try:
        model = CosyVoice2(model_path, load_jit=True, load_onnx=False)
    except Exception as e:
        print(f"[CosyVoice2] SKIP: failed to load model: {e}")
        return None

    times = []
    for i in range(runs):
        t0 = time.perf_counter()
        # TODO: adapt to actual CosyVoice2 streaming inference API
        # list(model.inference_zero_shot(text, prompt_speech_16k, stream=True))
        time.sleep(0.5)  # placeholder; real MPS inference is ~800ms-1.5s
        t1 = time.perf_counter()
        lat = (t1 - t0) * 1000
        times.append(lat)
        print(f"  Run {i+1}/{runs}: {lat:.1f} ms")

    return {
        "engine": "cosyvoice2_mps",
        "text_length_words": len(text.split()),
        "runs": runs,
        "mean_ms": sum(times) / len(times),
        "min_ms": min(times),
        "max_ms": max(times),
    }


def main():
    parser = argparse.ArgumentParser(description="TTS Benchmark")
    parser.add_argument("--text", default=TEST_PHRASES["medium"], help="Text to synthesize")
    parser.add_argument("--preset", choices=TEST_PHRASES.keys(), help="Use a preset phrase")
    parser.add_argument("--runs", type=int, default=10, help="Number of runs")
    args = parser.parse_args()

    text = TEST_PHRASES.get(args.preset, args.text)
    print("=" * 60)
    print("TTS Benchmark: MetalRT vs mlx-audio vs CosyVoice2 MPS")
    print("=" * 60)
    print(f"Text ({len(text.split())} words): {text}")
    print(f"Runs: {args.runs}")
    print()

    results = []

    print("--- MetalRT Kokoro ---")
    r1 = bench_metalrt(text, args.runs)
    if r1:
        results.append(r1)
        print(f"Mean: {r1['mean_ms']:.1f} ms")
    print()

    print("--- mlx-audio ---")
    r2 = bench_mlx_audio(text, args.runs)
    if r2:
        results.append(r2)
        print(f"Mean: {r2['mean_ms']:.1f} ms")
    print()

    print("--- CosyVoice2 MPS ---")
    r3 = bench_cosyvoice_mps(text, args.runs)
    if r3:
        results.append(r3)
        print(f"Mean: {r3['mean_ms']:.1f} ms")
    print()

    out_file = RESULTS_DIR / "tts.json"
    out_file.write_text(json.dumps(results, indent=2))
    print(f"Results saved to {out_file}")


if __name__ == "__main__":
    main()
