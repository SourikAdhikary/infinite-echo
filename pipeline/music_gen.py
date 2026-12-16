"""
music_gen.py
Music generation interface for ACE-Step 1.5 at native 48kHz stereo.

Responsibility:
    - Load and manage ACE-Step 1.5 (DiT + VAE + optional 5Hz LM)
    - Generate full tracks into numpy audio buffers (48kHz stereo float32, no resampling)
    - Extract and decode 64-dim 25Hz VAE latent embeddings for FusionEngine
    - Track real memory (MLX peak + process RSS), active backend, and MLX Cliff events

Dependencies:
    - ACE-Step 1.5 inference code (from ~/Projects/ACE-Step-1.5)
    - MLX backend for Apple Silicon acceleration
    - numpy, psutil, torch
"""

import gc
import hashlib
import os
import sys
import time
import traceback
from functools import wraps
from pathlib import Path
from typing import Optional

import numpy as np

# Add ACE-Step repo to path
ACESTEP_REPO = Path.home() / "Projects" / "ACE-Step-1.5"
if str(ACESTEP_REPO) not in sys.path:
    sys.path.insert(0, str(ACESTEP_REPO))

sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline.broadcast import CHANNELS, DTYPE, SAMPLE_RATE
from pipeline.lyrics import is_instrumental_lyrics
from pipeline.scheduler import GenerationMetrics, Track

# Conditional default for --song-mode lyrical / mixed when --music-use-llm / --no-music-llm
# is not explicitly passed. Measured 90s Planner Mode benchmark (acestep-v15-turbo +
# acestep-5Hz-lm-1.7B) achieved clean vocal formants (ratio=12.8dB, zcr=0.0667) at
# warm RTF=1.412 (> 0.8 threshold, 15.49GB peak), so default remains False.
PLANNER_MODE_LYRICAL_DEFAULT: bool = False

_TITLE_ADJECTIVES = (
    "Velvet", "Midnight", "Amber", "Silver", "Neon", "Solar", "Quiet",
    "Golden", "Crystal", "Distant", "Hollow", "Electric", "Drifting", "Faded",
    "Lucid", "Glass", "Warm", "Northern", "Deep", "Floating",
)
_TITLE_NOUNS = (
    "Horizon", "Echo", "Pulse", "Mirage", "Current", "Signal", "Afterglow",
    "Tide", "Skyline", "Reverie", "Compass", "Static", "Harbor", "Lantern",
    "Orbit", "Shadow", "Breeze", "Memory", "Cascade", "Dawn",
)


def derive_track_title(
    prompt: str,
    genre: Optional[str] = None,
    mood: Optional[str] = None,
) -> str:
    """Derive a concise, evocative track title without slicing prompt[:50]."""
    seed_src = f"{prompt}|{genre or ''}|{mood or ''}".encode("utf-8")
    digest = hashlib.sha256(seed_src).digest()
    adj = _TITLE_ADJECTIVES[int.from_bytes(digest[:2], "big") % len(_TITLE_ADJECTIVES)]
    noun = _TITLE_NOUNS[int.from_bytes(digest[2:4], "big") % len(_TITLE_NOUNS)]
    title = f"{adj} {noun}"
    if prompt and title == prompt[:50]:
        noun = _TITLE_NOUNS[(int.from_bytes(digest[2:4], "big") + 1) % len(_TITLE_NOUNS)]
        title = f"{adj} {noun}"
    return title


def get_mlx_peak_memory_gb() -> float:
    """Return MLX peak GPU memory in GiB (0.0 if MLX unavailable)."""
    try:
        import mlx.core as mx

        fn = getattr(mx, "get_peak_memory", None)
        if callable(fn):
            return float(fn()) / (1024 ** 3)
        metal_mod = getattr(mx, "metal", None)
        metal_fn = getattr(metal_mod, "get_peak_memory", None) if metal_mod is not None else None
        if callable(metal_fn):
            return float(metal_fn()) / (1024 ** 3)
    except Exception:
        pass
    return 0.0


def get_process_rss_gb() -> float:
    """Return current process RSS memory in GiB."""
    try:
        import psutil
        return float(psutil.Process().memory_info().rss) / (1024 ** 3)
    except Exception:
        return 0.0


def _interleave_stereo(audio_np: np.ndarray) -> np.ndarray:
    """Normalize a 1D/2D waveform array to 1D interleaved [L0, R0, L1, R1, ...] float32."""
    arr = np.asarray(audio_np, dtype=DTYPE)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=0)
    elif arr.ndim == 2:
        if arr.shape[0] != CHANNELS and arr.shape[1] == CHANNELS:
            arr = arr.T
        elif arr.shape[0] == 1:
            arr = np.repeat(arr, CHANNELS, axis=0)
        elif arr.shape[0] > CHANNELS:
            arr = arr[:CHANNELS]
    else:
        arr = arr.reshape(-1, CHANNELS).T if arr.shape[-1] == CHANNELS else arr.reshape(CHANNELS, -1)
    return np.asfortranarray(arr, dtype=DTYPE).ravel(order="K")


class MusicGenerator:
    """
    Unified interface for music generation via ACE-Step 1.5 at native 48kHz stereo.
    """

    def __init__(
        self,
        config_path: str = "acestep-v15-turbo",
        backend: str = "mlx",
        device: str = "mps",
        init_llm: bool = True,
        checkpoint_dir: Optional[str] = None,
        enable_acestep_opt: bool = True,
    ):
        self.config_path = config_path
        self.backend = backend
        self.device = device
        self.init_llm = init_llm
        self.checkpoint_dir = checkpoint_dir or str(ACESTEP_REPO / "checkpoints")
        self.enable_acestep_opt = bool(enable_acestep_opt)

        self._dit_handler = None
        self._llm_handler = None
        self._initialized = False
        self._call_backend_state: dict[str, object] = {
            "dit": None,
            "vae": None,
            "cliff": False,
        }

        os.makedirs(self.checkpoint_dir, exist_ok=True)
        os.environ.setdefault("ACESTEP_CHECKPOINTS_DIR", self.checkpoint_dir)

        self._load_model()

    def _install_backend_hooks(self) -> None:
        """Instrument DiT/VAE calls to record active backend and MLX Cliff fallbacks."""
        handler = self._dit_handler
        if handler is None:
            return

        if hasattr(handler, "_mlx_run_diffusion") and not getattr(
            handler._mlx_run_diffusion, "_ie_hooked", False
        ):
            orig_mlx_diff = handler._mlx_run_diffusion

            @wraps(orig_mlx_diff)
            def _wrapped_mlx_diff(*args, **kwargs):
                self._call_backend_state["dit"] = "mlx"
                try:
                    return orig_mlx_diff(*args, **kwargs)
                except Exception as exc:
                    self._call_backend_state["cliff"] = True
                    print(f"[WARN] MLX Cliff detected in DiT diffusion ({exc}); falling back to PyTorch")
                    raise

            _wrapped_mlx_diff._ie_hooked = True  # type: ignore[attr-defined]
            handler._mlx_run_diffusion = _wrapped_mlx_diff

        if hasattr(handler, "_mlx_vae_decode") and not getattr(
            handler._mlx_vae_decode, "_ie_hooked", False
        ):
            orig_mlx_vae = handler._mlx_vae_decode

            @wraps(orig_mlx_vae)
            def _wrapped_mlx_vae(*args, **kwargs):
                self._call_backend_state["vae"] = "mlx"
                try:
                    return orig_mlx_vae(*args, **kwargs)
                except Exception as exc:
                    self._call_backend_state["cliff"] = True
                    print(f"[WARN] MLX Cliff detected in VAE decode ({exc}); falling back to PyTorch")
                    raise

            _wrapped_mlx_vae._ie_hooked = True  # type: ignore[attr-defined]
            handler._mlx_vae_decode = _wrapped_mlx_vae

        model = getattr(handler, "model", None)
        if model is not None and hasattr(model, "generate_audio") and not getattr(
            model.generate_audio, "_ie_hooked", False
        ):
            orig_pt_gen = model.generate_audio

            @wraps(orig_pt_gen)
            def _wrapped_pt_gen(*args, **kwargs):
                pt_backend = f"pytorch_{self.device}"
                self._call_backend_state["dit"] = pt_backend
                if getattr(handler, "use_mlx_dit", False) and getattr(handler, "mlx_decoder", None) is not None:
                    self._call_backend_state["cliff"] = True
                    print(f"[WARN] MLX Cliff detected: DiT fell back to {pt_backend}")
                return orig_pt_gen(*args, **kwargs)

            _wrapped_pt_gen._ie_hooked = True  # type: ignore[attr-defined]
            model.generate_audio = _wrapped_pt_gen

    def _load_model(self):
        """Load ACE-Step 1.5 weights and prepare for inference."""
        print(f"[MusicGen] Loading ACE-Step 1.5: config={self.config_path}, backend={self.backend}, device={self.device}")

        try:
            from acestep.handler import AceStepHandler
            from acestep.llm_inference import LLMHandler
            from acestep.model_downloader import ensure_lm_model
            from acestep.gpu_config import get_gpu_config, set_global_gpu_config

            gpu_config = get_gpu_config()
            set_global_gpu_config(gpu_config)

            self._dit_handler = AceStepHandler()
            init_status, enable_generate = self._dit_handler.initialize_service(
                project_root=str(ACESTEP_REPO),
                config_path=self.config_path,
                device=self.device,
                use_flash_attention=False,
                compile_model=True,
                offload_to_cpu=False,
                offload_dit_to_cpu=False,
                quantization=None,
                prefer_source=None,
                use_mlx_dit=(self.backend == "mlx"),
            )

            if not enable_generate:
                raise RuntimeError(f"DiT initialization failed: {init_status}")

            print(f"[MusicGen] DiT initialized: {init_status}")
            self._install_backend_hooks()
            if self.enable_acestep_opt:
                try:
                    from pipeline.acestep_optimizations import (
                        install_acestep_optimizations,
                        recommended_mlx_vae_chunk_size,
                    )

                    opt_stats = install_acestep_optimizations(
                        self._dit_handler,
                        vae_chunk_size=recommended_mlx_vae_chunk_size(),
                    )
                    print(
                        "[MusicGen] ACE-Step optimizations installed "
                        f"(vae_chunk={opt_stats.get('active_mlx_vae_chunk_size')}, "
                        f"prefix_cache={opt_stats.get('prefix_cache_enabled')})"
                    )
                except Exception as opt_exc:
                    print(f"[MusicGen] ACE-Step optimization hook warning: {opt_exc}")

            if self.init_llm:
                self._llm_handler = LLMHandler()
                available_lm_models = self._llm_handler.get_available_5hz_lm_models()
                if available_lm_models:
                    lm_model_path = available_lm_models[0]
                    print(f"[MusicGen] Using LM model: {lm_model_path}")

                    try:
                        ensure_lm_model(
                            model_name=lm_model_path,
                            checkpoints_dir=self.checkpoint_dir,
                            prefer_source=None,
                        )
                    except Exception as e:
                        print(f"[MusicGen] LM download warning: {e}")

                    lm_status, lm_success = self._llm_handler.initialize(
                        checkpoint_dir=self.checkpoint_dir,
                        lm_model_path=lm_model_path,
                        backend=self.backend,
                        device=self.device,
                        offload_to_cpu=False,
                        dtype=None,
                    )
                    if lm_success:
                        print(f"[MusicGen] LM initialized: {lm_status}")
                    else:
                        print(f"[MusicGen] LM init failed: {lm_status}")
                        self._llm_handler = None
                else:
                    print("[MusicGen] No LM models available, running without CoT")
                    self._llm_handler = None

            self._initialized = True
            print("[MusicGen] Model loaded successfully")

        except Exception as e:
            print(f"[MusicGen] FAILED to load ACE-Step: {e}")
            traceback.print_exc()
            print("[MusicGen] Falling back to MOCK mode")
            self._initialized = False

    def generate(
        self,
        prompt: str,
        duration_seconds: float = 120.0,
        genre: Optional[str] = None,
        mood: Optional[str] = None,
        lyrics: str = "[Instrumental]",
        instrumental: Optional[bool] = None,
        vocal_language: str = "unknown",
        inference_steps: int = 8,
        title: Optional[str] = None,
        bpm: Optional[int] = None,
        keyscale: Optional[str] = None,
        use_llm: Optional[bool] = None,
        arc_phase: Optional[str] = None,
    ) -> tuple[Track, GenerationMetrics]:
        """
        Generate a track from a text prompt at native 48kHz stereo float32.
        """
        print(f"[MusicGen] Generating track: '{prompt}' ({duration_seconds}s)")
        t0 = time.perf_counter()

        effective_instrumental = (
            is_instrumental_lyrics(lyrics) if instrumental is None else bool(instrumental)
        )
        resolved_title = title.strip() if (title and title.strip()) else derive_track_title(
            prompt, genre=genre, mood=mood
        )
        coerced_keyscale = keyscale or ""

        if not self._initialized:
            return self._generate_mock(
                prompt=prompt,
                duration_seconds=duration_seconds,
                mood=mood,
                lyrics=lyrics,
                genre=genre,
                title=resolved_title,
                bpm=bpm,
                keyscale=coerced_keyscale,
                instrumental=effective_instrumental,
                vocal_language=vocal_language,
                arc_phase=arc_phase,
            )

        try:
            from acestep.inference import GenerationConfig, GenerationParams, generate_music

            has_llm = self.init_llm and self._llm_handler is not None
            effective_use_llm = (
                ((not effective_instrumental) if use_llm is None else bool(use_llm))
                and has_llm
            )

            params = GenerationParams(
                caption=prompt,
                lyrics=lyrics,
                instrumental=effective_instrumental,
                vocal_language=vocal_language,
                bpm=bpm,
                keyscale=coerced_keyscale,
                duration=duration_seconds,
                inference_steps=inference_steps,
                guidance_scale=1.0,
                thinking=effective_use_llm,
                use_cot_caption=effective_use_llm,
                use_cot_metas=effective_use_llm,
                use_cot_language=effective_use_llm,
                task_type="text2music",
            )

            config = GenerationConfig(
                batch_size=1,
                use_random_seed=True,
            )

            self._call_backend_state = {"dit": None, "vae": None, "cliff": False}

            result = generate_music(
                dit_handler=self._dit_handler,
                llm_handler=self._llm_handler if effective_use_llm else None,
                params=params,
                config=config,
            )

            if not result.success or not result.audios:
                raise RuntimeError(f"Generation failed: {result.error or result.status_message}")

            audio_dict = result.audios[0]
            audio_tensor = audio_dict.get("tensor")
            audio_path = audio_dict.get("path")
            audio_sr = int(audio_dict.get("sample_rate") or SAMPLE_RATE)

            if audio_tensor is not None:
                if hasattr(audio_tensor, "numpy"):
                    audio_np = audio_tensor.detach().cpu().float().numpy()
                else:
                    audio_np = np.asarray(audio_tensor, dtype=DTYPE)
                if audio_sr != SAMPLE_RATE:
                    import soxr
                    if audio_np.ndim == 1:
                        audio_np = soxr.resample(audio_np, audio_sr, SAMPLE_RATE)
                    else:
                        audio_np = np.stack(
                            [soxr.resample(ch, audio_sr, SAMPLE_RATE) for ch in audio_np],
                            axis=0,
                        )
                samples = _interleave_stereo(audio_np)
            elif audio_path and Path(audio_path).exists():
                import soundfile as sf
                data, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
                audio_np = data.T
                if sr != SAMPLE_RATE:
                    import soxr
                    audio_np = np.stack(
                        [soxr.resample(ch, sr, SAMPLE_RATE) for ch in audio_np],
                        axis=0,
                    )
                samples = _interleave_stereo(audio_np)
            else:
                raise RuntimeError("No audio file or tensor produced")

            latents = self._extract_latents_from_result(result)

            t1 = time.perf_counter()
            gen_time = t1 - t0
            actual_duration = len(samples) / (SAMPLE_RATE * CHANNELS)
            rtf = gen_time / max(actual_duration, 1e-6)

            mlx_peak_gb = get_mlx_peak_memory_gb()
            rss_gb = get_process_rss_gb()
            peak_mem_gb = max(mlx_peak_gb, rss_gb)

            active_backend = str(
                self._call_backend_state["dit"]
                or (
                    "mlx"
                    if (
                        getattr(self._dit_handler, "use_mlx_dit", False)
                        and getattr(self._dit_handler, "mlx_decoder", None) is not None
                    )
                    else f"pytorch_{self.device}"
                )
            )
            vae_backend = str(
                self._call_backend_state["vae"]
                or (
                    "mlx"
                    if (
                        getattr(self._dit_handler, "use_mlx_vae", False)
                        and getattr(self._dit_handler, "mlx_vae", None) is not None
                    )
                    else "pytorch"
                )
            )
            cliff_detected = bool(self._call_backend_state["cliff"])
            if not cliff_detected and self.backend == "mlx" and active_backend.startswith("pytorch"):
                cliff_detected = True
                print(f"[WARN] MLX Cliff detected: active backend switched to {active_backend}")

            metrics = GenerationMetrics(
                duration_seconds=actual_duration,
                generation_time_seconds=gen_time,
                rtf=rtf,
                peak_memory_gb=peak_mem_gb,
                mlx_peak_memory_gb=mlx_peak_gb,
                process_rss_gb=rss_gb,
                active_backend=active_backend,
                vae_backend=vae_backend,
                mlx_cliff_detected=cliff_detected,
            )

            track = Track(
                title=resolved_title,
                audio_samples=samples,
                duration_seconds=actual_duration,
                latent_embeddings=latents,
                lyrics=lyrics,
                mood=mood or "neutral",
                genre=genre,
                bpm=bpm,
                keyscale=coerced_keyscale or None,
                prompt=prompt,
                vocal_language=vocal_language,
                instrumental=effective_instrumental,
                arc_phase=arc_phase,
                metrics=metrics,
            )

            print(
                f"[MusicGen] Done. RTF={rtf:.2f} (gen_time={gen_time:.1f}s, "
                f"backend={active_backend}, mem={peak_mem_gb:.2f}GB)"
            )
            return track, metrics

        except Exception as e:
            print(f"[MusicGen] Generation error: {e}")
            traceback.print_exc()
            return self._generate_mock(
                prompt=prompt,
                duration_seconds=duration_seconds,
                mood=mood,
                lyrics=lyrics,
                genre=genre,
                title=resolved_title,
                bpm=bpm,
                keyscale=coerced_keyscale,
                instrumental=effective_instrumental,
                vocal_language=vocal_language,
                arc_phase=arc_phase,
            )

    def _generate_mock(
        self,
        prompt: str,
        duration_seconds: float,
        mood: Optional[str],
        lyrics: str = "[Instrumental]",
        genre: Optional[str] = None,
        title: Optional[str] = None,
        bpm: Optional[int] = None,
        keyscale: Optional[str] = None,
        instrumental: Optional[bool] = None,
        vocal_language: str = "unknown",
        arc_phase: Optional[str] = None,
    ) -> tuple[Track, GenerationMetrics]:
        """Generate a 48kHz stereo mock track when ACE-Step is unavailable."""
        print("[MusicGen] Using MOCK generation")
        t0 = time.perf_counter()

        n_frames = max(1, int(round(duration_seconds * SAMPLE_RATE)))
        t = np.linspace(0, duration_seconds, n_frames, endpoint=False, dtype=DTYPE)
        base = np.sin(2 * np.pi * 220 * t) * 0.05
        melody = np.sin(2 * np.pi * 440 * (t * 1.5)) * 0.03
        mono = (base + melody).astype(DTYPE)
        samples = np.repeat(mono[:, None], CHANNELS, axis=1).ravel()

        t1 = time.perf_counter()
        gen_time = t1 - t0
        actual_duration = len(samples) / (SAMPLE_RATE * CHANNELS)
        rtf = gen_time / max(actual_duration, 1e-6)

        mlx_peak_gb = get_mlx_peak_memory_gb()
        rss_gb = get_process_rss_gb()
        peak_mem_gb = max(mlx_peak_gb, rss_gb)

        metrics = GenerationMetrics(
            duration_seconds=actual_duration,
            generation_time_seconds=gen_time,
            rtf=rtf,
            peak_memory_gb=peak_mem_gb,
            mlx_peak_memory_gb=mlx_peak_gb,
            process_rss_gb=rss_gb,
            active_backend="mock",
            vae_backend="mock",
            mlx_cliff_detected=False,
        )

        resolved_title = title.strip() if (title and title.strip()) else derive_track_title(
            prompt, genre=genre, mood=mood
        )
        effective_instrumental = (
            is_instrumental_lyrics(lyrics) if instrumental is None else bool(instrumental)
        )

        track = Track(
            title=resolved_title,
            audio_samples=samples,
            duration_seconds=actual_duration,
            latent_embeddings=np.random.randn(max(4, int(round(actual_duration * 25))), 64).astype(np.float32),
            lyrics=lyrics,
            mood=mood or "neutral",
            genre=genre,
            bpm=bpm,
            keyscale=keyscale or None,
            prompt=prompt,
            vocal_language=vocal_language,
            instrumental=effective_instrumental,
            arc_phase=arc_phase,
            metrics=metrics,
        )

        print(f"[MusicGen] Mock done. RTF={rtf:.2f}")
        return track, metrics

    def _extract_latents_from_result(self, result) -> Optional[np.ndarray]:
        """Extract [T, 64] float32 VAE latent embeddings from generation result."""
        extra = getattr(result, "extra_outputs", None)
        if not isinstance(extra, dict):
            return None
        pred_latents = extra.get("pred_latents")
        if pred_latents is None:
            return None
        if hasattr(pred_latents, "detach"):
            arr = pred_latents.detach().cpu().float().numpy()
        else:
            arr = np.asarray(pred_latents, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[0]
        return np.ascontiguousarray(arr, dtype=np.float32)

    def extract_latents_from_audio(
        self,
        audio_samples: np.ndarray,
        edge_seconds: Optional[float] = None,
    ) -> np.ndarray:
        """
        Encode 48kHz interleaved stereo audio to [T, 64] float32 VAE latents at 25Hz.
        If edge_seconds is provided (>0 for head, <0 for tail), slices only that span.
        """
        if not self._initialized or self._dit_handler is None:
            return np.random.randn(128, 64).astype(np.float32)

        try:
            import torch

            arr = np.asarray(audio_samples, dtype=DTYPE).ravel()
            rem = len(arr) % CHANNELS
            if rem != 0:
                arr = arr[: len(arr) - rem]

            if edge_seconds is not None and edge_seconds != 0:
                edge_samples = int(round(abs(edge_seconds) * SAMPLE_RATE)) * CHANNELS
                if edge_samples > 0 and len(arr) > edge_samples:
                    arr = arr[-edge_samples:] if edge_seconds < 0 else arr[:edge_samples]

            if len(arr) == 0:
                return np.random.randn(4, 64).astype(np.float32)

            stereo = arr.reshape(-1, CHANNELS).T  # [2, N]
            audio_tensor = torch.from_numpy(np.ascontiguousarray(stereo, dtype=np.float32)).unsqueeze(0)
            latents_tensor = self._dit_handler.tiled_encode(audio_tensor)

            if hasattr(latents_tensor, "detach"):
                latents_np = latents_tensor.detach().cpu().float().numpy()
            else:
                latents_np = np.asarray(latents_tensor, dtype=np.float32)

            if latents_np.ndim == 3:
                latents_np = latents_np[0]  # [64, T]
            if latents_np.shape[0] == 64 and latents_np.shape[1] != 64:
                latents_np = latents_np.T  # [T, 64]
            return np.ascontiguousarray(latents_np, dtype=np.float32)
        except Exception as e:
            print(f"[MusicGen] Latent extraction error: {e}")
            return np.random.randn(128, 64).astype(np.float32)

    def decode_latents(self, latents: np.ndarray) -> np.ndarray:
        """
        Decode VAE latents ([T, 64], [1, T, 64], or [1, 64, T]) to 48kHz stereo interleaved float32.
        """
        if not self._initialized or self._dit_handler is None:
            return np.zeros(SAMPLE_RATE * CHANNELS * 3, dtype=DTYPE)

        try:
            import torch

            arr = np.asarray(latents, dtype=np.float32)
            if arr.ndim == 2:
                if arr.shape[1] == 64:
                    arr = arr.T[None, :, :]  # [1, 64, T]
                elif arr.shape[0] == 64:
                    arr = arr[None, :, :]
                else:
                    arr = arr.T[None, :, :]
            elif arr.ndim == 3:
                if arr.shape[2] == 64 and arr.shape[1] != 64:
                    arr = np.transpose(arr, (0, 2, 1))
            else:
                raise ValueError(f"Unexpected latent shape: {arr.shape}")

            z = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))
            wav_tensor = self._dit_handler.tiled_decode(z)

            if hasattr(wav_tensor, "detach"):
                wav_np = wav_tensor.detach().cpu().float().numpy()
            else:
                wav_np = np.asarray(wav_tensor, dtype=DTYPE)

            if wav_np.ndim == 3:
                wav_np = wav_np[0]  # [2, samples]
            samples = _interleave_stereo(wav_np)
            return np.clip(samples, -1.0, 1.0).astype(DTYPE)
        except Exception as e:
            print(f"[MusicGen] Latent decode error: {e}")
            return np.zeros(SAMPLE_RATE * CHANNELS * 3, dtype=DTYPE)

    def generate_latent_preview(self, prompt: str) -> np.ndarray:
        """Generate only latent embeddings (not audio) for planning."""
        return np.zeros((128, 64), dtype=np.float32)

    def unload(self):
        """Free model memory."""
        print("[MusicGen] Unloading model...")
        self._dit_handler = None
        self._llm_handler = None
        self._initialized = False
        gc.collect()
        try:
            import mlx.core as mx
            mx.clear_cache()
        except Exception:
            pass
        try:
            import torch
            if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                torch.mps.empty_cache()
        except Exception:
            pass
        print("[MusicGen] Unloaded")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.unload()


# --- Self-test ---
if __name__ == "__main__":
    print("MusicGenerator self-test")
    gen = MusicGenerator()
    track, metrics = gen.generate("Ambient lo-fi with soft piano", duration_seconds=10.0)
    print(f"Track: {track.title}, {track.duration_seconds:.1f}s, samples={len(track.audio_samples)}")
    print(f"Metrics: RTF={metrics.rtf:.2f}, gen_time={metrics.generation_time_seconds:.1f}s")
    gen.unload()
