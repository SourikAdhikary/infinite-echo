"""
llm_bench.py
Benchmark LLM decode: MetalRT vs mlx-lm

Usage:
    uv run python bench/llm_bench.py --model-path ~/models/Qwen3-4B-4bit --prompt "Explain quantum computing" --runs 10

Requires:
    - MetalRT installed
    - mlx-lm installed (for baseline)

Output:
    Prints tok/s and latency per engine. Writes to bench/results/llm.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def bench_metalrt(model_path: str, prompt: str, max_tokens: int, runs: int):
    """Benchmark MetalRT LLM decode."""
    try:
        from infra.metalrt_bindings import MetalRTManager
    except RuntimeError as e:
        print(f"[MetalRT] SKIP: {e}")
        return None

    mgr = MetalRTManager()
    try:
        mgr.load_model("llm", model_path, "llm")
    except Exception as e:
        print(f"[MetalRT] SKIP: {e}")
        return None

    times = []
    token_counts = []
    for i in range(runs):
        t0 = time.perf_counter()
        text = mgr.generate("llm", prompt, temperature=0.7, max_tokens=max_tokens)
        t1 = time.perf_counter()
        lat = (t1 - t0) * 1000
        times.append(lat)
        tokens = len(text.split())  # rough proxy
        token_counts.append(tokens)
        print(f"  Run {i+1}/{runs}: {lat:.1f} ms | ~{tokens} tokens | '{text[:60]}...'")

    mgr.unload_model("llm")
    mean_tok_s = (sum(token_counts) / sum(times)) * 1000 if sum(times) > 0 else 0
    return {
        "engine": "metalrt",
        "mean_ms": sum(times) / len(times),
        "min_ms": min(times),
        "max_ms": max(times),
        "mean_tokens": sum(token_counts) / len(token_counts),
        "tok_per_sec": mean_tok_s,
    }


def bench_mlx_lm(model_path: str, prompt: str, max_tokens: int, runs: int):
    """Benchmark mlx-lm decode."""
    try:
        from mlx_lm import load, generate
    except ImportError:
        print("[mlx-lm] SKIP: mlx-lm not installed")
        return None

    print(f"[mlx-lm] Loading model from {model_path} ...")
    model, tokenizer = load(model_path)

    times = []
    token_counts = []
    for i in range(runs):
        t0 = time.perf_counter()
        text = generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens, verbose=False)
        t1 = time.perf_counter()
        lat = (t1 - t0) * 1000
        times.append(lat)
        tokens = len(tokenizer.encode(text))
        token_counts.append(tokens)
        print(f"  Run {i+1}/{runs}: {lat:.1f} ms | {tokens} tokens | '{text[:60]}...'")

    mean_tok_s = (sum(token_counts) / sum(times)) * 1000 if sum(times) > 0 else 0
    return {
        "engine": "mlx_lm",
        "mean_ms": sum(times) / len(times),
        "min_ms": min(times),
        "max_ms": max(times),
        "mean_tokens": sum(token_counts) / len(token_counts),
        "tok_per_sec": mean_tok_s,
    }


def main():
    parser = argparse.ArgumentParser(description="LLM Decode Benchmark")
    parser.add_argument("--model-path", required=True, help="Path to 4-bit model")
    parser.add_argument("--prompt", default="Explain quantum computing in simple terms:", help="Prompt text")
    parser.add_argument("--max-tokens", type=int, default=128, help="Max tokens to generate")
    parser.add_argument("--runs", type=int, default=10, help="Number of runs")
    args = parser.parse_args()

    print("=" * 60)
    print("LLM Decode Benchmark: MetalRT vs mlx-lm")
    print("=" * 60)
    print(f"Model: {args.model_path}")
    print(f"Prompt: {args.prompt}")
    print(f"Max tokens: {args.max_tokens}")
    print(f"Runs: {args.runs}")
    print()

    results = []

    print("--- MetalRT ---")
    r1 = bench_metalrt(args.model_path, args.prompt, args.max_tokens, args.runs)
    if r1:
        results.append(r1)
        print(f"Mean: {r1['mean_ms']:.1f} ms | tok/s: {r1['tok_per_sec']:.1f}")
    print()

    print("--- mlx-lm ---")
    r2 = bench_mlx_lm(args.model_path, args.prompt, args.max_tokens, args.runs)
    if r2:
        results.append(r2)
        print(f"Mean: {r2['mean_ms']:.1f} ms | tok/s: {r2['tok_per_sec']:.1f}")
    print()

    out_file = RESULTS_DIR / "llm.json"
    out_file.write_text(json.dumps(results, indent=2))
    print(f"Results saved to {out_file}")


if __name__ == "__main__":
    main()
