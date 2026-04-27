"""
fusion_engine.py
Latent-space morphological transition between tracks.

Responsibility:
    - Extract final latent frames from Track A
    - Extract first latent frames from Track B
    - Compute smooth interpolation (slerp or lerp)
    - Decode interpolated latents to audio via ACE-Step 1.5's 1D waveform VAE
    - Return transition audio to be inserted into the broadcast buffer

Design:
    ACE-Step 1.5 uses a 1D waveform VAE with 64-dimensional latent vectors
    at ~23Hz (1920x compression). The Fusion Engine interpolates in this
    64-dim space and decodes through the shared VAE.
    For the sprint, we use NumPy/MLX interpolation. A custom Metal
    compute shader is a Phase 2 optimization.

Dependencies:
    - numpy
    - mlx (for GPU-accelerated interpolation)
    - librosa (for resampling)
"""

import sys
from pathlib import Path
from typing import Optional, Callable

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline.scheduler import Track


class FusionEngine:
    """
    Computes seamless transitions between tracks via latent interpolation.
    """

    def __init__(
        self,
        vae_decoder: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        vae_encoder: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        use_mlx: bool = True,
    ):
        """
        Args:
            vae_decoder: Callable that takes latent vectors -> audio waveform.
            vae_encoder: Callable that takes audio -> latent vectors.
            use_mlx: Whether to use MLX for GPU-accelerated math.
        """
        self.vae_decoder = vae_decoder
        self.vae_encoder = vae_encoder
        self.use_mlx = use_mlx

    def _extract_latents(self, track: Track) -> np.ndarray:
        """Extract latent embeddings from a track."""
        if track.latent_embeddings is not None:
            return track.latent_embeddings
        if self.vae_encoder and len(track.audio_samples) > 0:
            try:
                return self.vae_encoder(track.audio_samples)
            except Exception as e:
                print(f"[Fusion] Encoder error: {e}")
        # Fallback: mock latents for architecture validation
        return np.random.randn(128, 64).astype(np.float32)

    def _slerp(self, a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
        """Spherical linear interpolation between two vectors."""
        a_norm = a / (np.linalg.norm(a) + 1e-8)
        b_norm = b / (np.linalg.norm(b) + 1e-8)
        dot = np.clip(np.sum(a_norm * b_norm), -1.0, 1.0)
        omega = np.arccos(np.abs(dot))
        if omega < 1e-3:
            return a + t * (b - a)
        sin_omega = np.sin(omega)
        return (np.sin((1 - t) * omega) / sin_omega) * a + (np.sin(t * omega) / sin_omega) * b

    def _lerp(self, a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
        """Linear interpolation."""
        return a + t * (b - a)

    def morph(
        self,
        track_a: Track,
        track_b: Track,
        duration_seconds: float = 3.0,
        steps: int = 24,
        method: str = "slerp",
    ) -> np.ndarray:
        """
        Generate a transition audio segment between two tracks.

        Args:
            track_a: The ending track
            track_b: The starting track
            duration_seconds: Length of the transition
            steps: Number of interpolation steps
            method: "slerp" or "lerp"

        Returns:
            Float32 audio samples (stereo interleaved at 44.1kHz)
        """
        latents_a = self._extract_latents(track_a)
        latents_b = self._extract_latents(track_b)

        # Use the final frame of A and first frame of B as endpoints
        frame_a = latents_a[-1] if latents_a.ndim > 1 else latents_a
        frame_b = latents_b[0] if latents_b.ndim > 1 else latents_b

        samples_per_step = int(duration_seconds * 44100 * 2 / steps)
        transition_audio = []

        interp_fn = self._slerp if method == "slerp" else self._lerp

        for i in range(steps):
            t = (i + 1) / (steps + 1)
            latent = interp_fn(frame_a, frame_b, t)

            if self.vae_decoder:
                try:
                    audio = self.vae_decoder(latent)
                    # Ensure correct length for this step
                    if len(audio) < samples_per_step:
                        audio = np.pad(audio, (0, samples_per_step - len(audio)))
                    elif len(audio) > samples_per_step:
                        audio = audio[:samples_per_step]
                except Exception as e:
                    print(f"[Fusion] Decoder error at step {i}: {e}")
                    audio = self._mock_audio_step(t, samples_per_step)
            else:
                audio = self._mock_audio_step(t, samples_per_step)

            transition_audio.append(audio)

        result = np.concatenate(transition_audio)
        # Ensure exact length
        target_len = int(duration_seconds * 44100 * 2)
        if len(result) < target_len:
            result = np.pad(result, (0, target_len - len(result)))
        else:
            result = result[:target_len]
        return result

    def _mock_audio_step(self, t: float, samples: int) -> np.ndarray:
        """Generate a mock audio step for testing without VAE."""
        freq = 440 + (880 - 440) * t
        step_t = np.linspace(0, samples / (44100 * 2), samples)
        return np.sin(2 * np.pi * freq * step_t).astype(np.float32) * 0.05

    def crossfade(
        self,
        tail_a: np.ndarray,
        head_b: np.ndarray,
        duration_seconds: float = 2.0,
    ) -> np.ndarray:
        """
        Simple amplitude crossfade as a fallback.
        Uses equal-power crossfade for smoother loudness.
        """
        samples = int(duration_seconds * 44100 * 2)
        tail = tail_a[-samples:] if len(tail_a) >= samples else np.pad(tail_a, (samples - len(tail_a), 0))
        head = head_b[:samples] if len(head_b) >= samples else np.pad(head_b, (0, samples - len(head_b)))

        fade_out = np.cos(np.linspace(0, np.pi / 2, samples)) ** 2
        fade_in = np.sin(np.linspace(0, np.pi / 2, samples)) ** 2

        return tail * fade_out + head * fade_in


# --- Self-test ---
if __name__ == "__main__":
    print("FusionEngine self-test")
    engine = FusionEngine()

    track_a = Track(title="A", audio_samples=np.zeros(100), duration_seconds=180.0)
    track_b = Track(title="B", audio_samples=np.zeros(100), duration_seconds=180.0)

    morph = engine.morph(track_a, track_b, duration_seconds=3.0, steps=12)
    print(f"Morph transition: {len(morph)} samples ({len(morph)/44100/2:.1f}s)")

    tail = np.ones(44100 * 2 * 2, dtype=np.float32) * 0.5
    head = np.ones(44100 * 2 * 2, dtype=np.float32) * 0.3
    cross = engine.crossfade(tail, head, duration_seconds=2.0)
    print(f"Crossfade: {len(cross)} samples ({len(cross)/44100/2:.1f}s)")