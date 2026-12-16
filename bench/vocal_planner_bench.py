"""
Benchmark Planner Mode (init_llm=True: acestep-v15-turbo + acestep-5Hz-lm-1.7B)
vs DiT-only (init_llm=False: acestep-v15-turbo) on 60s and 90s lyrical tracks.

Runs an unmeasured warmup pass at each target duration so mx.compile cold-start
does not skew warm RTF, then records RTF, memory, duration, backend telemetry,
and spectral vocal-formant metrics (analyze_vocal_presence).
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import soundfile as sf

from pipeline.broadcast import CHANNELS, SAMPLE_RATE
from pipeline.music_gen import ACESTEP_REPO, MusicGenerator
from tests.test_vocal_hypotheses import analyze_vocal_presence

BENCH_LYRICS = """\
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

[Verse 2]
City lights reflect the rain
Calling out your name again
Through the static and the glow
We will never let it go

[Chorus]
We are the sound of the night
Dancing in the pale moonlight
Every step a symphony
You and me we are free
"""

BENCH_PROMPT = (
    "Dreamy synthpop song featuring clear expressive lead vocals singing English lyrics, "
    "wide chorus, warm analog synths, driving 80s beat"
)


def _measure_single(
    gen: MusicGenerator,
    duration_seconds: float,
    use_llm: bool,
    wav_dir: Path,
    tag: str,
) -> dict[str, Any]:
    track, metrics = gen.generate(
        prompt=BENCH_PROMPT,
        duration_seconds=duration_seconds,
        genre="synthpop",
        mood="dreamy",
        lyrics=BENCH_LYRICS,
        instrumental=False,
        vocal_language="en",
        inference_steps=8,
        title=f"Bench {tag}",
        use_llm=use_llm,
    )

    wav_path = wav_dir / f"{tag}_{int(duration_seconds)}s.wav"
    stereo = track.audio_samples.reshape(-1, CHANNELS)
    sf.write(str(wav_path), stereo, samplerate=SAMPLE_RATE, subtype="PCM_16")
    spectral = analyze_vocal_presence(wav_path)

    return {
        "mode": "planner_llm" if use_llm else "dit_only",
        "init_llm": use_llm,
        "target_duration_s": float(duration_seconds),
        "actual_duration_s": float(metrics.duration_seconds),
        "generation_time_s": float(metrics.generation_time_seconds),
        "rtf": float(metrics.rtf),
        "peak_memory_gb": float(metrics.peak_memory_gb),
        "mlx_peak_memory_gb": float(metrics.mlx_peak_memory_gb),
        "process_rss_gb": float(metrics.process_rss_gb),
        "active_backend": metrics.active_backend,
        "vae_backend": metrics.vae_backend,
        "mlx_cliff_detected": bool(metrics.mlx_cliff_detected),
        "wav_path": str(wav_path),
        "spectral": spectral,
    }


def _evaluate_clean_vocals(spectral: dict[str, Any]) -> bool:
    if not spectral or "error" in spectral:
        return False
    energy_ratio = float(spectral.get("energy_ratio", 0.0))
    zcr = float(spectral.get("zero_crossing_rate", 0.0))
    centroid = float(spectral.get("spectral_centroid_hz", 0.0))
    return energy_ratio > 10.0 and zcr > 0.04 and 700.0 <= centroid <= 2800.0


def run_benchmark(
    durations: list[float],
    checkpoint_dir: str,
    out_json: Path,
    out_md: Path,
    wav_dir: Path,
) -> dict[str, Any]:
    ckpt_path = Path(checkpoint_dir)
    base_present = (ckpt_path / "acestep-v15-base").exists()
    turbo_present = (ckpt_path / "acestep-v15-turbo").exists()
    lm_present = (ckpt_path / "acestep-5Hz-lm-1.7B").exists()

    if not turbo_present:
        raise RuntimeError(f"acestep-v15-turbo checkpoint not found at {ckpt_path}")

    wav_dir.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    configs_to_run = [False]
    if lm_present:
        configs_to_run.append(True)
    else:
        print("[Bench] WARNING: acestep-5Hz-lm-1.7B not present; skipping init_llm=True")

    for init_llm in configs_to_run:
        mode_name = "planner_llm" if init_llm else "dit_only"
        print("=" * 70)
        print(f"[Bench] Loading MusicGenerator (config=acestep-v15-turbo, init_llm={init_llm})")
        print("=" * 70)
        gen = MusicGenerator(
            config_path="acestep-v15-turbo",
            backend="mlx",
            device="mps",
            init_llm=init_llm,
            checkpoint_dir=str(ckpt_path),
        )
        if not gen._initialized:
            gen.unload()
            raise RuntimeError(f"MusicGenerator failed to initialize for {mode_name}")

        try:
            for dur in durations:
                print(f"\n[Bench] ({mode_name}) Unmeasured warmup pass at {dur:.0f}s...")
                w_t0 = time.perf_counter()
                gen.generate(
                    prompt=BENCH_PROMPT,
                    duration_seconds=dur,
                    genre="synthpop",
                    mood="dreamy",
                    lyrics=BENCH_LYRICS,
                    instrumental=False,
                    vocal_language="en",
                    inference_steps=8,
                    title=f"Warmup {mode_name} {dur:.0f}s",
                    use_llm=init_llm,
                )
                print(f"[Bench] ({mode_name}) Warmup {dur:.0f}s complete in {time.perf_counter() - w_t0:.2f}s")

                print(f"[Bench] ({mode_name}) Measured pass at {dur:.0f}s...")
                entry = _measure_single(
                    gen=gen,
                    duration_seconds=dur,
                    use_llm=init_llm,
                    wav_dir=wav_dir,
                    tag=mode_name,
                )
                entry["clean_vocals_heuristic"] = _evaluate_clean_vocals(entry["spectral"])
                results.append(entry)
                sp = entry["spectral"]
                print(
                    f"[Bench] ({mode_name} {dur:.0f}s) "
                    f"RTF={entry['rtf']:.3f}, gen={entry['generation_time_s']:.2f}s, "
                    f"mem={entry['peak_memory_gb']:.2f}GB (mlx={entry['mlx_peak_memory_gb']:.2f}GB), "
                    f"backend={entry['active_backend']}, "
                    f"vocal_band={sp.get('vocal_band_energy_db', float('nan')):.1f}dB, "
                    f"ratio={sp.get('energy_ratio', float('nan')):.1f}dB, "
                    f"zcr={sp.get('zero_crossing_rate', float('nan')):.4f}, "
                    f"centroid={sp.get('spectral_centroid_hz', float('nan')):.0f}Hz"
                )
        finally:
            gen.unload()

    planner_90 = next(
        (r for r in results if r["init_llm"] and abs(r["target_duration_s"] - 90.0) < 1.0),
        None,
    )
    planner_default_ok = bool(
        planner_90 is not None
        and planner_90["rtf"] < 0.8
        and planner_90.get("clean_vocals_heuristic", False)
    )

    payload = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "checkpoint_dir": str(ckpt_path),
        "checkpoints_present": {
            "acestep-v15-turbo": turbo_present,
            "acestep-5Hz-lm-1.7B": lm_present,
            "acestep-v15-base": base_present,
        },
        "planner_mode_lyrical_default_recommended": planner_default_ok,
        "gate_rule": "PLANNER_MODE_LYRICAL_DEFAULT = True iff 90s Planner Mode has clean vocals and RTF < 0.8",
        "results": results,
    }

    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# Lyrical Vocal Planner Mode Benchmark",
        "",
        f"- **Timestamp**: `{payload['timestamp']}`",
        f"- **Checkpoints**: turbo=`{turbo_present}`, 5Hz-lm-1.7B=`{lm_present}`, base=`{base_present}`",
        f"- **Gate Rule**: `{payload['gate_rule']}`",
        f"- **Recommended `PLANNER_MODE_LYRICAL_DEFAULT`**: `{planner_default_ok}`",
        "",
        "| Mode | Target (s) | Actual (s) | Gen Time (s) | RTF | Peak Mem (GB) | MLX Peak (GB) | Backend | Vocal Band (dB) | Ratio (dB) | ZCR | Centroid (Hz) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        sp = r["spectral"]
        lines.append(
            f"| {r['mode']} | {r['target_duration_s']:.0f} | {r['actual_duration_s']:.1f} | "
            f"{r['generation_time_s']:.2f} | {r['rtf']:.3f} | {r['peak_memory_gb']:.2f} | "
            f"{r['mlx_peak_memory_gb']:.2f} | {r['active_backend']} | "
            f"{sp.get('vocal_band_energy_db', 0.0):.1f} | {sp.get('energy_ratio', 0.0):.1f} | "
            f"{sp.get('zero_crossing_rate', 0.0):.4f} | {sp.get('spectral_centroid_hz', 0.0):.0f} |"
        )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n" + "\n".join(lines))
    print(f"\nSaved JSON -> {out_json}")
    print(f"Saved Markdown -> {out_md}")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark ACE-Step Planner Mode vs DiT-only on 60s & 90s tracks")
    parser.add_argument("--durations", type=float, nargs="+", default=[60.0, 90.0])
    parser.add_argument("--checkpoint-dir", default=str(ACESTEP_REPO / "checkpoints"))
    parser.add_argument("--out-json", default=str(REPO_ROOT / "bench" / "vocal_planner_results.json"))
    parser.add_argument("--out-md", default=str(REPO_ROOT / "bench" / "vocal_planner_results.md"))
    parser.add_argument("--wav-dir", default=str(REPO_ROOT / "outputs" / "vocal_bench"))
    args = parser.parse_args(argv)

    run_benchmark(
        durations=args.durations,
        checkpoint_dir=args.checkpoint_dir,
        out_json=Path(args.out_json),
        out_md=Path(args.out_md),
        wav_dir=Path(args.wav_dir),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
