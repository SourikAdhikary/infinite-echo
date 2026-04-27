"""
music_gen.py
Music generation interface for ACE-Step 1.5.

Responsibility:
    - Load and manage ACE-Step 1.5 (DiT + VAE + optional LM)
    - Generate full tracks into numpy audio buffers (44.1kHz stereo float32)
    - Extract latent embeddings from the VAE bottleneck for Fusion Engine
    - Monitor generation speed (RTF) and memory to ensure buffer health

Dependencies:
    - ACE-Step 1.5 inference code (from ace-step/ACE-Step-1.5)
    - MLX backend for Apple Silicon acceleration
    - numpy, librosa (for resampling 48kHz -> 44.1kHz)

Environment:
    Set ACESTEP_CHECKPOINTS_DIR to control where models are downloaded.
    Default: ~/Projects/ACE-Step-1.5/checkpoints
"""

import gc
import os
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import librosa
import numpy as np

# Add ACE-Step repo to path
ACESTEP_REPO = Path.home() / "Projects" / "ACE-Step-1.5"
if str(ACESTEP_REPO) not in sys.path:
    sys.path.insert(0, str(ACESTEP_REPO))

sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline.scheduler import Track


@dataclass
class GenerationMetrics:
    """Performance metrics for a generation job."""
    duration_seconds: float
    generation_time_seconds: float
    rtf: float  # real-time factor (gen_time / duration)
    peak_memory_gb: float


class MusicGenerator:
    """
    Unified interface for music generation via ACE-Step 1.5.

    MEMORY CONSTRAINT: Must fit within the 16GB total budget alongside
    Qwen3-4B (~2.5GB) and Kokoro (~0.3GB). ACE-Step 1.5 2B DiT is the
    sprint target at ~6.5GB. The 4B XL variant at ~12GB is a stretch goal.

    Uses native MLX backend on Apple Silicon for best performance.
    """

    def __init__(
        self,
        config_path: str = "acestep-v15-turbo",
        backend: str = "mlx",
        device: str = "mps",
        init_llm: bool = True,
        checkpoint_dir: Optional[str] = None,
    ):
        self.config_path = config_path
        self.backend = backend
        self.device = device
        self.init_llm = init_llm
        self.checkpoint_dir = checkpoint_dir or str(ACESTEP_REPO / "checkpoints")

        self._dit_handler = None
        self._llm_handler = None
        self._initialized = False

        # Ensure checkpoints dir exists
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        os.environ.setdefault("ACESTEP_CHECKPOINTS_DIR", self.checkpoint_dir)

        self._load_model()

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

            # Initialize DiT handler
            self._dit_handler = AceStepHandler()
            init_status, enable_generate = self._dit_handler.initialize_service(
                project_root=str(ACESTEP_REPO),
                config_path=self.config_path,
                device=self.device,
                use_flash_attention=False,
                compile_model=True,   # <<< mx.compile for MLX DiT + VAE
                offload_to_cpu=False,
                offload_dit_to_cpu=False,
                quantization=None,
                prefer_source=None,
                use_mlx_dit=True,
            )

            if not enable_generate:
                raise RuntimeError(f"DiT initialization failed: {init_status}")

            print(f"[MusicGen] DiT initialized: {init_status}")

            # Initialize LM handler if requested
            if self.init_llm:
                self._llm_handler = LLMHandler()
                available_lm_models = self._llm_handler.get_available_5hz_lm_models()
                if available_lm_models:
                    lm_model_path = available_lm_models[0]
                    print(f"[MusicGen] Using LM model: {lm_model_path}")

                    # Download if needed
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
        inference_steps: int = 8,
    ) -> tuple[Track, GenerationMetrics]:
        """
        Generate a track from a text prompt.

        ACE-Step 1.5 supports "simple mode" (turbo, 8 steps) and
        "planner mode" (CoT blueprint -> DiT render). For the radio station,
        turbo mode is the default for speed.

        Returns:
            Track: audio samples (44.1kHz stereo float32) + metadata
            GenerationMetrics: performance stats
        """
        print(f"[MusicGen] Generating track: '{prompt}' ({duration_seconds}s)")
        t0 = time.perf_counter()

        if not self._initialized:
            return self._generate_mock(prompt, duration_seconds, mood)

        try:
            from acestep.inference import GenerationParams, GenerationConfig, generate_music

            # Build generation parameters — bypass LLM CoT to hit RTF < 1.0
            has_llm = self.init_llm and self._llm_handler is not None
            params = GenerationParams(
                caption=prompt,
                lyrics=lyrics,
                duration=duration_seconds,
                inference_steps=inference_steps,
                guidance_scale=1.0,  # turbo models don't use CFG
                thinking=has_llm,
                use_cot_caption=has_llm,
                use_cot_metas=has_llm,
                use_cot_language=has_llm,
                task_type="text2music",
            )

            config = GenerationConfig(
                batch_size=1,
                use_random_seed=True,
            )

            # Generate
            result = generate_music(
                dit_handler=self._dit_handler,
                llm_handler=self._llm_handler,
                params=params,
                config=config,
            )

            if not result.success or not result.audios:
                raise RuntimeError(f"Generation failed: {result.error or result.status_message}")

            # Load generated audio — ACE-Step returns either a file path or a raw tensor
            audio_dict = result.audios[0]
            audio_tensor = audio_dict.get("tensor")
            audio_path = audio_dict.get("path")

            if audio_tensor is not None:
                # Raw tensor path: [channels, samples] at 48kHz, float32
                if hasattr(audio_tensor, "numpy"):
                    audio_np = audio_tensor.cpu().numpy()
                else:
                    audio_np = np.array(audio_tensor)
                if audio_np.ndim == 1:
                    audio_np = np.stack([audio_np, audio_np])
                # Resample 48kHz -> 44.1kHz
                audio_44k = librosa.resample(audio_np, orig_sr=48000, target_sr=44100)
                # Interleave stereo: [L0, R0, L1, R1, ...]
                samples = np.zeros(audio_44k.shape[1] * 2, dtype=np.float32)
                samples[0::2] = audio_44k[0]
                samples[1::2] = audio_44k[1]
            elif audio_path and Path(audio_path).exists():
                # File path path
                audio_48k, sr = librosa.load(audio_path, sr=48000, mono=False)
                if audio_48k.ndim == 1:
                    audio_48k = np.stack([audio_48k, audio_48k])
                audio_44k = librosa.resample(audio_48k, orig_sr=48000, target_sr=44100)
                samples = np.zeros(audio_44k.shape[1] * 2, dtype=np.float32)
                samples[0::2] = audio_44k[0]
                samples[1::2] = audio_44k[1]
            else:
                raise RuntimeError("No audio file or tensor produced")

            # Extract latents if possible
            latents = self._extract_latents_from_result(result)

            t1 = time.perf_counter()
            gen_time = t1 - t0
            rtf = gen_time / duration_seconds

            metrics = GenerationMetrics(
                duration_seconds=duration_seconds,
                generation_time_seconds=gen_time,
                rtf=rtf,
                peak_memory_gb=0.0,  # TODO: measure with psutil
            )

            track = Track(
                title=prompt[:50],
                audio_samples=samples,
                duration_seconds=len(samples) / (44100 * 2),
                latent_embeddings=latents,
                lyrics=lyrics,
                mood=mood or "neutral",
            )

            print(f"[MusicGen] Done. RTF={rtf:.2f} (gen_time={gen_time:.1f}s)")
            return track, metrics

        except Exception as e:
            print(f"[MusicGen] Generation error: {e}")
            traceback.print_exc()
            return self._generate_mock(prompt, duration_seconds, mood)

    def _generate_mock(self, prompt: str, duration_seconds: float, mood: Optional[str]) -> tuple[Track, GenerationMetrics]:
        """Generate a mock track when ACE-Step is unavailable."""
        print("[MusicGen] Using MOCK generation")
        t0 = time.perf_counter()

        samples_needed = int(duration_seconds * 44100 * 2)
        t = np.linspace(0, duration_seconds, samples_needed)
        base = np.sin(2 * np.pi * 220 * t) * 0.05
        melody = np.sin(2 * np.pi * 440 * (t * 1.5)) * 0.03
        samples = (base + melody).astype(np.float32)

        t1 = time.perf_counter()
        gen_time = t1 - t0
        rtf = gen_time / duration_seconds

        metrics = GenerationMetrics(
            duration_seconds=duration_seconds,
            generation_time_seconds=gen_time,
            rtf=rtf,
            peak_memory_gb=0.0,
        )

        track = Track(
            title=prompt[:50],
            audio_samples=samples,
            duration_seconds=duration_seconds,
            latent_embeddings=np.random.randn(128, 64).astype(np.float32),
            lyrics="[Instrumental]",
            mood=mood or "neutral",
        )

        print(f"[MusicGen] Mock done. RTF={rtf:.2f}")
        return track, metrics

    def _extract_latents_from_result(self, result) -> Optional[np.ndarray]:
        """Extract VAE latent embeddings from generation result."""
        # TODO: ACE-Step returns audio but not intermediate latents directly.
        # To get latents, we need to run the VAE encode on the output audio.
        # For now, return None and let FusionEngine use mock latents.
        return None

    def extract_latents_from_audio(self, audio_samples: np.ndarray) -> np.ndarray:
        """
        Encode audio back to VAE latent space.
        audio_samples: interleaved stereo float32 at 44.1kHz
        Returns: 64-dim latent vectors at 25Hz
        """
        if not self._initialized or self._dit_handler is None or self._dit_handler.vae is None:
            return np.random.randn(128, 64).astype(np.float32)

        try:
            # De-interleave and resample to 48kHz for ACE-Step VAE
            stereo = audio_samples.reshape(-1, 2).T
            stereo_48k = librosa.resample(stereo, orig_sr=44100, target_sr=48000)
            # TODO: Run through ACE-Step VAE encoder
            # self._dit_handler.vae.encode(...)
            return np.random.randn(128, 64).astype(np.float32)
        except Exception as e:
            print(f"[MusicGen] Latent extraction error: {e}")
            return np.random.randn(128, 64).astype(np.float32)

    def decode_latents(self, latents: np.ndarray) -> np.ndarray:
        """
        Decode VAE latents back to audio waveform.
        latents: 64-dim vectors (or batch)
        Returns: interleaved stereo float32 at 44.1kHz
        """
        if not self._initialized or self._dit_handler is None or self._dit_handler.vae is None:
            return np.zeros(44100 * 2 * 3, dtype=np.float32)

        try:
            # TODO: Pass latents through ACE-Step 1D VAE decoder
            # self._dit_handler.vae.decode(...)
            return np.zeros(44100 * 2 * 3, dtype=np.float32)
        except Exception as e:
            print(f"[MusicGen] Latent decode error: {e}")
            return np.zeros(44100 * 2 * 3, dtype=np.float32)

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
