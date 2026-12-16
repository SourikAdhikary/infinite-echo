"""
Live vocal generation test for ACE-Step 1.5 (supports acestep-v15-turbo and acestep-v15-base).

Initializes both AceStepHandler (via initialize_service) and optional 5Hz LLMHandler
(via initialize), checks enable_generate and result.success / result.audios, and
skips gracefully when the requested checkpoint config is absent locally unless
--allow-download is passed.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
ACESTEP_REPO = Path.home() / "Projects" / "ACE-Step-1.5"

LYRICS = """[Verse 1]
Walking down the neon street
Echoes of a distant beat
In my heart, a melody
That only you can hear

[Chorus]
We are the sound of the night
Dancing in the pale moonlight
Every step, a symphony
You and me, we are free"""


def _ensure_paths() -> None:
    if str(ACESTEP_REPO) not in sys.path:
        sys.path.insert(0, str(ACESTEP_REPO))
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))


def analyze_audio_vocal_presence(audio_np, sample_rate: int = 48000) -> dict[str, float]:
    """Compute lightweight spectral vocal-formant metrics on an in-memory waveform."""
    import librosa
    import numpy as np

    arr = np.asarray(audio_np, dtype=np.float32)
    if arr.ndim == 2:
        mono = arr.mean(axis=0 if arr.shape[0] <= 2 else 1)
    else:
        mono = arr
    if sample_rate != 22050:
        mono = librosa.resample(mono, orig_sr=sample_rate, target_sr=22050)
    sr = 22050

    mel = librosa.feature.melspectrogram(y=mono, sr=sr, n_mels=128, fmax=8000)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    freq_bins = librosa.mel_frequencies(n_mels=128, fmax=8000)
    vocal_mask = (freq_bins >= 300) & (freq_bins <= 3400)
    high_mask = (freq_bins >= 4000) & (freq_bins <= 8000)

    vocal_energy = float(np.mean(mel_db[vocal_mask, :]))
    high_energy = float(np.mean(mel_db[high_mask, :]))
    zcr = float(np.mean(librosa.feature.zero_crossing_rate(mono)))
    centroid = float(np.mean(librosa.feature.spectral_centroid(y=mono, sr=sr)))
    return {
        "vocal_band_energy_db": vocal_energy,
        "high_band_energy_db": high_energy,
        "energy_ratio_db": vocal_energy - high_energy,
        "zero_crossing_rate": zcr,
        "spectral_centroid_hz": centroid,
        "duration_s": float(len(mono) / sr),
    }


def run_vocal_test(
    *,
    config_name: str = "acestep-v15-base",
    duration: float = 30.0,
    steps: Optional[int] = None,
    thinking: bool = True,
    allow_download: bool = False,
    checkpoint_dir: Optional[str] = None,
    backend: str = "mlx",
    device: str = "mps",
    output_dir: str = "outputs/vocal_tests",
) -> int:
    _ensure_paths()

    ckpt_root = Path(checkpoint_dir) if checkpoint_dir else (ACESTEP_REPO / "checkpoints")
    config_dir = ckpt_root / config_name
    if not config_dir.exists() and not allow_download:
        print(
            f"[SKIP] Checkpoint '{config_name}' not found at {config_dir}. "
            "Pass --allow-download to fetch weights or --config acestep-v15-turbo to use local turbo weights."
        )
        return 0

    import os
    os.environ["ACESTEP_CHECKPOINTS_DIR"] = str(ckpt_root)

    from acestep.gpu_config import get_gpu_config, set_global_gpu_config
    from acestep.handler import AceStepHandler
    from acestep.inference import GenerationConfig, GenerationParams, generate_music
    from acestep.llm_inference import LLMHandler

    set_global_gpu_config(get_gpu_config())

    effective_steps = steps if steps is not None else (8 if "turbo" in config_name else 50)
    effective_guidance = 1.0 if "turbo" in config_name else 4.5

    t0 = time.perf_counter()
    dit_handler = AceStepHandler()
    init_status, enable_generate = dit_handler.initialize_service(
        project_root=str(ACESTEP_REPO),
        config_path=config_name,
        device=device,
        use_flash_attention=False,
        compile_model=True,
        offload_to_cpu=False,
        offload_dit_to_cpu=False,
        quantization=None,
        prefer_source=None,
        use_mlx_dit=(backend == "mlx"),
    )
    print(f"[DiT Init] enable_generate={enable_generate} | {init_status}")
    if not enable_generate:
        print(f"[FAIL] DiT initialization failed: {init_status}")
        return 1

    llm_handler = None
    if thinking:
        candidate_llm = LLMHandler()
        available_lm = candidate_llm.get_available_5hz_lm_models()
        if available_lm:
            lm_name = available_lm[0]
            lm_dir = ckpt_root / lm_name
            if not lm_dir.exists() and not allow_download:
                print(
                    f"[WARN] LM weights '{lm_name}' not found locally at {lm_dir}; "
                    "continuing without 5Hz LM."
                )
            else:
                lm_status, lm_ok = candidate_llm.initialize(
                    checkpoint_dir=str(ckpt_root),
                    lm_model_path=lm_name,
                    backend=backend,
                    device=device,
                    offload_to_cpu=False,
                    dtype=None,
                )
                print(f"[LM Init] ok={lm_ok} | {lm_status}")
                if lm_ok:
                    llm_handler = candidate_llm
        else:
            print("[WARN] No 5Hz LM models listed by LLMHandler.")

    use_lm = llm_handler is not None
    gen_config = GenerationConfig(
        batch_size=1,
        allow_lm_batch=False,
        use_random_seed=False,
        seeds=[42],
    )
    params = GenerationParams(
        task_type="text2music",
        caption="Dreamy synthpop song with clear intimate lead vocals, wide chorus, 80s beat",
        lyrics=LYRICS,
        instrumental=False,
        vocal_language="en",
        duration=float(duration),
        inference_steps=effective_steps,
        guidance_scale=effective_guidance,
        thinking=use_lm,
        use_cot_caption=use_lm,
        use_cot_metas=use_lm,
        use_cot_language=use_lm,
        seed=42,
    )

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    gen_t0 = time.perf_counter()
    result = generate_music(
        dit_handler=dit_handler,
        llm_handler=llm_handler,
        params=params,
        config=gen_config,
        save_dir=str(out_path),
    )
    gen_elapsed = time.perf_counter() - gen_t0

    if not getattr(result, "success", False) or not getattr(result, "audios", None):
        err = getattr(result, "error", None) or getattr(result, "status_message", "unknown error")
        print(f"[FAIL] generate_music failed: {err}")
        return 1

    print(
        f"[PASS] Generated {len(result.audios)} audio(s) in {gen_elapsed:.2f}s "
        f"(RTF={gen_elapsed / max(duration, 1e-6):.3f})"
    )
    for idx, item in enumerate(result.audios):
        audio_path = item.get("path")
        tensor = item.get("tensor")
        sr = int(item.get("sample_rate") or 48000)
        print(f"  Audio[{idx}]: path={audio_path}, sr={sr}")
        if tensor is not None:
            arr = tensor.detach().cpu().float().numpy() if hasattr(tensor, "detach") else tensor
            metrics = analyze_audio_vocal_presence(arr, sample_rate=sr)
            print(
                f"  Spectral: duration={metrics['duration_s']:.1f}s, "
                f"vocal_band={metrics['vocal_band_energy_db']:.1f}dB, "
                f"ratio={metrics['energy_ratio_db']:.1f}dB, "
                f"zcr={metrics['zero_crossing_rate']:.4f}, "
                f"centroid={metrics['spectral_centroid_hz']:.0f}Hz"
            )

    if llm_handler is not None:
        llm_handler.unload()
    print(f"Total wall time: {time.perf_counter() - t0:.1f}s")
    return 0


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ACE-Step 1.5 lyrical vocal generation check")
    parser.add_argument("--config", default="acestep-v15-base", help="Checkpoint config name")
    parser.add_argument("--duration", type=float, default=30.0, help="Target duration in seconds")
    parser.add_argument("--steps", type=int, default=None, help="DiT inference steps")
    parser.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=True,
                        help="Enable 5Hz LM Planner Mode when weights are available")
    parser.add_argument("--allow-download", action="store_true",
                        help="Allow downloading missing checkpoints (default: skip if absent)")
    parser.add_argument("--checkpoint-dir", default=None, help="ACE-Step checkpoints directory")
    parser.add_argument("--backend", default="mlx", choices=["mlx", "mps", "cpu"])
    parser.add_argument("--device", default="mps", choices=["mps", "cpu"])
    parser.add_argument("--output-dir", default="outputs/vocal_tests")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    return run_vocal_test(
        config_name=args.config,
        duration=args.duration,
        steps=args.steps,
        thinking=args.thinking,
        allow_download=args.allow_download,
        checkpoint_dir=args.checkpoint_dir,
        backend=args.backend,
        device=args.device,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    sys.exit(main())
