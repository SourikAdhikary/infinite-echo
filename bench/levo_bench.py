"""
levo_bench.py
Benchmark LeVo music generation on Apple Silicon under 16GB constraint.

Measures:
    - Model load time and peak memory
    - Generation speed (tokens/sec or RTF)
    - Memory pressure during long-generation runs

CRITICAL: LeVo must fit within the 16GB total budget alongside Qwen3-4B
(~2.5GB) and Kokoro (~0.3GB). Use base-new (10GB) or smaller. Large
variants (22GB) are impossible.

Usage:
    uv run python bench/levo_bench.py --model ~/models/levo-base-new --backend mps --quant 4

Output:
    Prints metrics and writes results to bench/results/levo.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def profile_memory():
    """Get current memory usage in GB."""
    try:
        import psutil
        proc = psutil.Process()
        return proc.memory_info().rss / (1024 ** 3)
    except ImportError:
        return 0.0


def bench_load(model_path: str, backend: str, quant: int):
    """Benchmark model loading."""
    from pipeline.music_gen import MusicGenerator

    mem_before = profile_memory()
    t0 = time.perf_counter()
    gen = MusicGenerator(model_path=model_path, backend=backend, quant_bits=quant)
    t1 = time.perf_counter()
    mem_after = profile_memory()

    return {
        "load_time_seconds": t1 - t0,
        "memory_delta_gb": mem_after - mem_before,
        "backend": backend,
        "quant_bits": quant,
    }


def bench_generation(gen, duration: float, runs: int):
    """Benchmark track generation speed."""
    results = []
    for i in range(runs):
        t0 = time.perf_counter()
        track, metrics = gen.generate(
            prompt="Ambient lo-fi with soft piano",
            duration_seconds=duration,
        )
        t1 = time.perf_counter()
        results.append({
            "run": i + 1,
            "rtf": metrics.rtf,
            "generation_time": metrics.generation_time_seconds,
            "peak_memory_gb": metrics.peak_memory_gb,
        })
        print(f"  Run {i+1}: RTF={metrics.rtf:.2f}, time={metrics.generation_time_seconds:.1f}s")
    return results


def main():
    parser = argparse.ArgumentParser(description="LeVo Music Generation Benchmark")
    parser.add_argument("--model", required=True, help="Path to LeVo weights")
    parser.add_argument("--backend", default="mps", choices=["mps", "mlx", "cpu"])
    parser.add_argument("--quant", type=int, default=4, choices=[4, 8, 16])
    parser.add_argument("--duration", type=float, default=30.0, help="Track duration in seconds")
    parser.add_argument("--runs", type=int, default=3, help="Number of generation runs")
    args = parser.parse_args()

    print("=" * 60)
    print("LeVo Music Generation Benchmark")
    print("=" * 60)
    print(f"Model: {args.model}")
    print(f"Backend: {args.backend}, Quant: {args.quant}-bit")
    print(f"Track duration: {args.duration}s, Runs: {args.runs}")
    print()

    # Load benchmark
    print("--- Model Load ---")
    load_metrics = bench_load(args.model, args.backend, args.quant)
    print(f"Load time: {load_metrics['load_time_seconds']:.1f}s")
    print(f"Memory delta: {load_metrics['memory_delta_gb']:.1f} GB")
    print()

    # Generation benchmark
    from pipeline.music_gen import MusicGenerator
    gen = MusicGenerator(model_path=args.model, backend=args.backend, quant_bits=args.quant)

    print("--- Generation Speed ---")
    gen_results = bench_generation(gen, args.duration, args.runs)

    avg_rtf = sum(r["rtf"] for r in gen_results) / len(gen_results)
    print(f"\nAverage RTF: {avg_rtf:.2f}")
    print(f"Interpretation: Generation is {'faster' if avg_rtf < 1 else 'slower'} than real-time")

    # Save results
    output = {
        "load": load_metrics,
        "generation": gen_results,
        "average_rtf": avg_rtf,
        "viable_for_broadcast": avg_rtf < 1.0,
    }
    out_file = RESULTS_DIR / "levo.json"
    out_file.write_text(json.dumps(output, indent=2))
    print(f"\nResults saved to {out_file}")

    gen.unload()


if __name__ == "__main__":
    main()
