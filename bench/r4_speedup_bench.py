"""
r4_speedup_bench.py
Live RTF & stage-latency benchmark for Milestone 4 ACE-Step optimizations:
  1. Instruction-prefix KV cache + prompt LRU (`infer_text_embeddings`)
  2. Instrumental lyric embedding shortcut (`infer_lyric_embeddings`)
  3. Non-tiled MLX VAE decode for 30-60s tracks (`mlx_vae_chunk_size >= 1536`)

Runs an unmeasured warmup pass at each target duration on `acestep-v15-turbo`
before measuring Baseline (`enable_acestep_opt=False`) vs Optimized (`enable_acestep_opt=True`)
with a distinct caption on the measured pass so prefix KV caching (not just exact LRU)
is exercised alongside non-tiled VAE decode.

Outputs:
  - `bench/r4_speedup_results.json`
  - `bench/r4_speedup_results.md`
"""

from __future__ import annotations

import argparse
from functools import wraps
import json
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipeline.music_gen import ACESTEP_REPO, MusicGenerator


WARMUP_PROMPT = "Warm analog synthwave with lush midnight pads and steady pulse"
MEASURED_PROMPTS = [
    "Deep nocturnal ambient electronic with shimmering bell textures and sub bass",
    "Crisp downtempo lo-fi chillout with Rhodes electric piano and vinyl warmth",
]


def _install_stage_timers(dit_handler: Any) -> dict[str, float]:
    """Attach lightweight non-intrusive timers around text/lyric embed and VAE decode."""
    timings = {
        "text_embed_s": 0.0,
        "lyric_embed_s": 0.0,
        "vae_decode_s": 0.0,
    }
    if dit_handler is None:
        return timings

    if hasattr(dit_handler, "infer_text_embeddings"):
        orig_text = dit_handler.infer_text_embeddings

        @wraps(orig_text)
        def _timed_text(*args, **kwargs):
            t0 = time.perf_counter()
            try:
                return orig_text(*args, **kwargs)
            finally:
                timings["text_embed_s"] += time.perf_counter() - t0

        dit_handler.infer_text_embeddings = _timed_text

    if hasattr(dit_handler, "infer_lyric_embeddings"):
        orig_lyric = dit_handler.infer_lyric_embeddings

        @wraps(orig_lyric)
        def _timed_lyric(*args, **kwargs):
            t0 = time.perf_counter()
            try:
                return orig_lyric(*args, **kwargs)
            finally:
                timings["lyric_embed_s"] += time.perf_counter() - t0

        dit_handler.infer_lyric_embeddings = _timed_lyric

    if hasattr(dit_handler, "tiled_decode"):
        orig_decode = dit_handler.tiled_decode

        @wraps(orig_decode)
        def _timed_decode(*args, **kwargs):
            t0 = time.perf_counter()
            try:
                return orig_decode(*args, **kwargs)
            finally:
                timings["vae_decode_s"] += time.perf_counter() - t0

        dit_handler.tiled_decode = _timed_decode

    return timings


def _reset_timings(timings: dict[str, float]) -> None:
    for k in list(timings.keys()):
        timings[k] = 0.0


def _run_single_mode(
    enable_opt: bool,
    durations: list[float],
    checkpoint_dir: str,
) -> list[dict[str, Any]]:
    ckpt_path = Path(checkpoint_dir)
    mode_name = "optimized" if enable_opt else "baseline"
    print("=" * 70)
    print(f"[R4 Bench] Loading MusicGenerator (enable_acestep_opt={enable_opt})")
    print("=" * 70)
    gen = MusicGenerator(
        config_path="acestep-v15-turbo",
        backend="mlx",
        device="mps",
        init_llm=False,
        checkpoint_dir=str(ckpt_path),
        enable_acestep_opt=enable_opt,
    )
    if not gen._initialized:
        gen.unload()
        raise RuntimeError(f"MusicGenerator failed to initialize in {mode_name} mode")

    timings = _install_stage_timers(gen._dit_handler)
    mode_results: list[dict[str, Any]] = []

    try:
        for idx, dur in enumerate(durations):
            print(f"\n[R4 Bench] ({mode_name}) Unmeasured warmup pass at {dur:.0f}s...")
            w_t0 = time.perf_counter()
            gen.generate(
                prompt=WARMUP_PROMPT,
                duration_seconds=dur,
                genre="electronic",
                mood="calm",
                lyrics="[Instrumental]",
                instrumental=True,
                inference_steps=8,
                title=f"Warmup {mode_name} {dur:.0f}s",
            )
            print(
                f"[R4 Bench] ({mode_name}) Warmup {dur:.0f}s complete in "
                f"{time.perf_counter() - w_t0:.2f}s"
            )

            _reset_timings(timings)
            prompt = MEASURED_PROMPTS[idx % len(MEASURED_PROMPTS)]
            print(f"[R4 Bench] ({mode_name}) Measured pass at {dur:.0f}s...")
            track, metrics = gen.generate(
                prompt=prompt,
                duration_seconds=dur,
                genre="ambient",
                mood="nocturnal",
                lyrics="[Instrumental]",
                instrumental=True,
                inference_steps=8,
                title=f"Bench {mode_name} {dur:.0f}s",
            )
            opt_stats = dict(getattr(gen._dit_handler, "_ie_opt_stats", {}) or {})
            entry = {
                "mode": mode_name,
                "enable_acestep_opt": enable_opt,
                "target_duration_s": float(dur),
                "actual_duration_s": float(metrics.duration_seconds),
                "generation_time_s": float(metrics.generation_time_seconds),
                "rtf": float(metrics.rtf),
                "text_conditioning_time_s": round(
                    float(timings["text_embed_s"] + timings["lyric_embed_s"]), 4
                ),
                "text_embed_time_s": round(float(timings["text_embed_s"]), 4),
                "lyric_embed_time_s": round(float(timings["lyric_embed_s"]), 4),
                "vae_decode_time_s": round(float(timings["vae_decode_s"]), 4),
                "mlx_vae_chunk_size": int(getattr(gen._dit_handler, "mlx_vae_chunk_size", 512)),
                "peak_memory_gb": float(metrics.peak_memory_gb),
                "mlx_peak_memory_gb": float(metrics.mlx_peak_memory_gb),
                "process_rss_gb": float(metrics.process_rss_gb),
                "active_backend": metrics.active_backend,
                "vae_backend": metrics.vae_backend,
                "mlx_cliff_detected": bool(metrics.mlx_cliff_detected),
                "opt_stats": opt_stats,
                "audio_rms": float((track.audio_samples ** 2).mean() ** 0.5),
            }
            mode_results.append(entry)
            print(
                f"[R4 Bench] ({mode_name} {dur:.0f}s) "
                f"RTF={entry['rtf']:.3f}, gen={entry['generation_time_s']:.2f}s, "
                f"text={entry['text_conditioning_time_s']:.3f}s, "
                f"vae={entry['vae_decode_time_s']:.2f}s (chunk={entry['mlx_vae_chunk_size']}), "
                f"mem={entry['peak_memory_gb']:.2f}GB (mlx={entry['mlx_peak_memory_gb']:.2f}GB)"
            )
    finally:
        gen.unload()

    return mode_results


def run_benchmark(
    durations: list[float],
    checkpoint_dir: str,
    out_json: Path,
    out_md: Path,
    isolate_processes: bool = True,
) -> dict[str, Any]:
    import subprocess
    import tempfile

    ckpt_path = Path(checkpoint_dir)
    if not (ckpt_path / "acestep-v15-turbo").exists():
        raise RuntimeError(f"acestep-v15-turbo checkpoint not found at {ckpt_path}")

    out_json.parent.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    if isolate_processes:
        with tempfile.TemporaryDirectory() as tmpdir:
            for enable_opt in (False, True):
                mode_name = "optimized" if enable_opt else "baseline"
                tmp_out = Path(tmpdir) / f"{mode_name}.json"
                cmd = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--durations",
                    *[str(d) for d in durations],
                    "--checkpoint-dir",
                    str(ckpt_path),
                    "--_worker-mode",
                    mode_name,
                    "--_worker-out",
                    str(tmp_out),
                ]
                proc = subprocess.run(cmd, check=True)
                if proc.returncode != 0 or not tmp_out.exists():
                    raise RuntimeError(f"Benchmark worker failed for {mode_name}")
                results.extend(json.loads(tmp_out.read_text(encoding="utf-8")))
    else:
        for enable_opt in (False, True):
            results.extend(_run_single_mode(enable_opt, durations, str(ckpt_path)))

    comparisons: list[dict[str, Any]] = []
    for dur in durations:
        base = next((r for r in results if not r["enable_acestep_opt"] and abs(r["target_duration_s"] - dur) < 1.0), None)
        opt = next((r for r in results if r["enable_acestep_opt"] and abs(r["target_duration_s"] - dur) < 1.0), None)
        if base and opt:
            rtf_speedup = base["rtf"] / max(opt["rtf"], 1e-6)
            time_saved_s = base["generation_time_s"] - opt["generation_time_s"]
            vae_saved_s = base["vae_decode_time_s"] - opt["vae_decode_time_s"]
            text_saved_s = base["text_conditioning_time_s"] - opt["text_conditioning_time_s"]
            comparisons.append(
                {
                    "duration_s": float(dur),
                    "baseline_rtf": base["rtf"],
                    "optimized_rtf": opt["rtf"],
                    "rtf_speedup": round(rtf_speedup, 3),
                    "time_saved_s": round(time_saved_s, 3),
                    "vae_time_saved_s": round(vae_saved_s, 3),
                    "text_time_saved_s": round(text_saved_s, 4),
                }
            )

    payload = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "checkpoint_dir": str(ckpt_path),
        "durations": [float(d) for d in durations],
        "results": results,
        "comparisons": comparisons,
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# Milestone 4 ACE-Step Speedup Benchmark",
        "",
        f"- **Timestamp**: `{payload['timestamp']}`",
        f"- **Model**: `acestep-v15-turbo` (MLX DiT + MLX VAE, `init_llm=False`)",
        "",
        "| Mode | Target (s) | Gen Time (s) | RTF | Text Cond (s) | VAE Decode (s) | VAE Chunk | Peak Mem (GB) | MLX Peak (GB) | Backend |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for r in results:
        lines.append(
            f"| {r['mode']} | {r['target_duration_s']:.0f} | {r['generation_time_s']:.2f} | "
            f"{r['rtf']:.3f} | {r['text_conditioning_time_s']:.3f} | {r['vae_decode_time_s']:.2f} | "
            f"{r['mlx_vae_chunk_size']} | {r['peak_memory_gb']:.2f} | {r['mlx_peak_memory_gb']:.2f} | "
            f"{r['active_backend']} |"
        )
    if comparisons:
        lines.extend(["", "## Before vs After Summary", ""])
        for c in comparisons:
            lines.append(
                f"- **{c['duration_s']:.0f}s**: RTF `{c['baseline_rtf']:.3f}` -> `{c['optimized_rtf']:.3f}` "
                f"(`{c['rtf_speedup']:.2f}x`), total saved `{c['time_saved_s']:.2f}s` "
                f"(VAE saved `{c['vae_time_saved_s']:.2f}s`, text cond saved `{c['text_time_saved_s']:.3f}s`)"
            )

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))
    print(f"\nSaved JSON -> {out_json}")
    print(f"Saved Markdown -> {out_md}")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark R4 ACE-Step optimizations (before vs after)")
    parser.add_argument("--durations", type=float, nargs="+", default=[30.0, 60.0])
    parser.add_argument("--checkpoint-dir", default=str(ACESTEP_REPO / "checkpoints"))
    parser.add_argument("--out-json", default=str(REPO_ROOT / "bench" / "r4_speedup_results.json"))
    parser.add_argument("--out-md", default=str(REPO_ROOT / "bench" / "r4_speedup_results.md"))
    parser.add_argument("--_worker-mode", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_worker-out", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args._worker_mode is not None:
        enable_opt = args._worker_mode == "optimized"
        res = _run_single_mode(enable_opt, args.durations, args.checkpoint_dir)
        Path(args._worker_out).write_text(json.dumps(res, indent=2), encoding="utf-8")
        return 0

    run_benchmark(
        durations=args.durations,
        checkpoint_dir=args.checkpoint_dir,
        out_json=Path(args.out_json),
        out_md=Path(args.out_md),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
