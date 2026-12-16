"""
dj_interstitial.py
DJ voiceover generation: script writing + TTS synthesis.

Responsibility:
    - Generate short scripts (1-3 sentences) via templates (~0ms) or Qwen3-4B (mlx-lm)
    - Synthesize voice via Kokoro (mlx-audio)
    - Resample 24kHz -> native 48kHz stereo via soxr (or scipy fallback)
    - Support two-stage async pre-generation (prepare_script + synthesize_script)

Dependencies:
    - mlx-lm (for MLX LLM path)
    - mlx-audio (for Kokoro TTS path)
    - soxr / scipy (for 24kHz -> 48kHz resampling)
"""

import gc
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline.broadcast import CHANNELS, DTYPE, SAMPLE_RATE
from pipeline.scheduler import DJScript, Track


@dataclass
class DJEmotion:
    """Emotional parameters for the DJ delivery."""
    valence: float        # -1.0 to 1.0
    arousal: float        # 0.0 to 1.0
    energy: str           # "calm", "neutral", "energetic"


class DJInterstitial:
    """
    Generates DJ voiceovers for track transitions.

    Supports two backends:
        "mlx":      Primary path using mlx-lm + mlx-audio
        "metalrt":  Future path using MetalRT bindings (stubbed)

    Supports two script modes:
        "llm":      Use Qwen3-4B for dynamic scripts
        "template": Use pre-written templates with slot-filling (~0ms latency, never loads LLM)
    """

    _TEMPLATES = [
        "That was {current_title}. Next up: {next_title} -- {next_mood} vibes for you.",
        "Smooth transition from {current_mood} to {next_mood}. Here's {next_title}.",
        "You just heard {current_title}. Stay tuned for {next_title}.",
        "From {current_mood} soundscapes to {next_mood} energy. This is {next_title}.",
        "That was {current_title}. Coming up next, {next_title} on Infinite Echo.",
        "Hope you enjoyed {current_title}. Next: {next_title}, keeping the {next_mood} mood alive.",
        "Transitioning now. {current_title} fades into {next_title}.",
        "Infinite Echo here. {current_title} is done. Time for {next_title}.",
        "The {current_mood} tones of {current_title} give way to {next_title}.",
        "What a track. {current_title} was beautiful. Next: {next_title}.",
    ]

    def __init__(
        self,
        model_path: str = "mlx-community/Qwen3-4B-4bit",
        backend: str = "mlx",
        tts_backend: str = "mlx",
        mode: str = "resident",
        script_mode: str = "template",  # "llm" or "template"
    ):
        self.model_path = model_path
        self.backend = backend
        self.tts_backend = tts_backend
        self.mode = mode
        self.script_mode = script_mode
        self._llm_model = None
        self._tokenizer = None
        self._tts_model = None
        self._tts_sample_rate = 24000  # Kokoro default
        self._template_idx = 0

        if mode == "resident" and script_mode == "llm":
            self._load_llm()
        self._load_tts()

    def _load_llm(self):
        """Load the DJ reasoning model into memory."""
        print(f"[DJ] Loading LLM ({self.mode} mode): {self.model_path}")
        if self.backend == "metalrt":
            try:
                from infra.metalrt_bindings import MetalRTManager
                self._metalrt_mgr = MetalRTManager()
                self._metalrt_mgr.load_model("dj_llm", self.model_path, "llm")
                print("[DJ] LLM loaded via MetalRT")
            except ImportError:
                print("[DJ] MetalRT not available, falling back to MLX")
                self.backend = "mlx"
                self._load_llm_mlx()
        elif self.backend == "mlx":
            self._load_llm_mlx()
        else:
            raise ValueError(f"Unknown backend: {self.backend}")

    def _load_llm_mlx(self):
        """Load LLM via mlx-lm."""
        try:
            from mlx_lm import load
            self._llm_model, self._tokenizer = load(self.model_path)
            print("[DJ] LLM loaded via mlx-lm")
        except Exception as e:
            print(f"[DJ] Failed to load LLM: {e}")
            self._llm_model = None
            self._tokenizer = None

    def _load_tts(self):
        """Load TTS model."""
        if self.tts_backend == "mock":
            self._tts_model = None
            return
        if self.tts_backend == "metalrt":
            try:
                from infra.metalrt_bindings import MetalRTManager
                _ = MetalRTManager
                print("[DJ] TTS loaded via MetalRT (stub)")
            except ImportError:
                print("[DJ] MetalRT TTS not available, falling back to mlx-audio")
                self.tts_backend = "mlx"
                self._load_tts_mlx()
        elif self.tts_backend == "mlx":
            self._load_tts_mlx()

    def _load_tts_mlx(self):
        """Load Kokoro via mlx-audio."""
        try:
            from mlx_audio.tts.utils import load_model
            self._tts_model = load_model("prince-canuma/Kokoro-82M")
            self._tts_sample_rate = getattr(self._tts_model.config, "sample_rate", 24000)
            print(f"[DJ] TTS loaded via mlx-audio (sr={self._tts_sample_rate})")
        except Exception as e:
            print(f"[DJ] Failed to load TTS: {e}")
            self._tts_model = None

    def _unload_llm(self):
        """Unload the DJ reasoning model to free memory."""
        print("[DJ] Unloading LLM...")
        self._llm_model = None
        self._tokenizer = None
        gc.collect()
        print("[DJ] LLM unloaded")

    def prepare_script(
        self,
        current_track: Optional[Track],
        next_track: Optional[Track],
        listener_context: Optional[str] = None,
        director_context: Optional[dict[str, Any]] = None,
    ) -> tuple[str, DJEmotion]:
        """Pure script generation stage (no TTS synthesis)."""
        loaded_here = False
        if self.script_mode == "llm" and self._llm_model is None:
            self._load_llm()
            loaded_here = True
        try:
            return self._generate_script(
                current_track,
                next_track,
                listener_context=listener_context,
                director_context=director_context,
            )
        finally:
            if loaded_here and self.mode == "swappable":
                self._unload_llm()

    def synthesize_script(self, text: str, emotion: DJEmotion) -> DJScript:
        """Pure TTS synthesis stage returning a 48kHz stereo DJScript."""
        samples = self._synthesize(text, emotion)
        duration = len(samples) / (SAMPLE_RATE * CHANNELS)
        return DJScript(text=text, audio_samples=samples, duration_seconds=duration)

    def _generate_script(
        self,
        current_track: Optional[Track],
        next_track: Optional[Track],
        listener_context: Optional[str] = None,
        director_context: Optional[dict[str, Any]] = None,
    ) -> tuple[str, DJEmotion]:
        """
        Generate a DJ script referencing the tracks.
        Returns (script_text, emotion_params).
        """
        if self.script_mode == "template":
            return self._generate_script_template(
                current_track,
                next_track,
                listener_context=listener_context,
                director_context=director_context,
            )
        return self._generate_script_llm(
            current_track,
            next_track,
            listener_context=listener_context,
            director_context=director_context,
        )

    def _generate_script_template(
        self,
        current_track: Optional[Track],
        next_track: Optional[Track],
        listener_context: Optional[str] = None,
        director_context: Optional[dict[str, Any]] = None,
    ) -> tuple[str, DJEmotion]:
        """Fast template-based DJ script (~0ms)."""
        ctx = director_context or {}
        current_title = current_track.title if current_track else "that track"
        next_title = (
            next_track.title
            if next_track
            else ctx.get("upcoming_title") or "something special"
        )
        current_mood = (current_track.mood if current_track and current_track.mood else "smooth")
        next_mood = (
            (next_track.mood if next_track and next_track.mood else None)
            or ctx.get("upcoming_mood")
            or "fresh"
        )

        # Truncate titles cleanly for natural speech
        current_title = current_title[:40] if len(current_title) > 40 else current_title
        next_title = next_title[:40] if len(next_title) > 40 else next_title

        template = self._TEMPLATES[self._template_idx % len(self._TEMPLATES)]
        self._template_idx += 1

        script = template.format(
            current_title=current_title,
            next_title=next_title,
            current_mood=current_mood,
            next_mood=next_mood,
        )

        effective_listener = (listener_context or ctx.get("listener_context") or "").strip()
        if effective_listener:
            script = f"Shout out to our listener requesting {effective_listener}! {script}"

        emotion = self._mood_to_emotion(next_mood)
        return script, emotion

    def _generate_script_llm(
        self,
        current_track: Optional[Track],
        next_track: Optional[Track],
        listener_context: Optional[str] = None,
        director_context: Optional[dict[str, Any]] = None,
    ) -> tuple[str, DJEmotion]:
        """LLM-based DJ script."""
        ctx = director_context or {}
        current_info = (
            f'"{current_track.title}" ({current_track.mood})' if current_track else "the last track"
        )
        next_title = next_track.title if next_track else ctx.get("upcoming_title")
        next_mood = (next_track.mood if next_track else None) or ctx.get("upcoming_mood") or "neutral"
        next_info = f'"{next_title}" ({next_mood})' if next_title else "something special"

        context_lines = []
        if ctx.get("time_of_day"):
            context_lines.append(f"Time of day: {ctx['time_of_day']}")
        if ctx.get("arc_phase"):
            context_lines.append(f"Show arc: {ctx['arc_phase']}")
        if ctx.get("vibe_shift"):
            context_lines.append(f"Vibe shift: {ctx['vibe_shift']}")
        if ctx.get("upcoming_bpm") or ctx.get("upcoming_key"):
            context_lines.append(
                f"Upcoming musical details: {ctx.get('upcoming_bpm', '')} BPM {ctx.get('upcoming_key', '')}".strip()
            )
        effective_listener = (listener_context or ctx.get("listener_context") or "").strip()
        if effective_listener:
            context_lines.append(f"Listener request / shout-out: {effective_listener}")

        extra_context = "\n".join(context_lines)
        system_prompt = (
            "You are Infinite Echo, a warm AI radio DJ. Keep responses to 1-2 sentences. "
            "Be conversational, reference the track titles and music mood, and include any "
            "listener shout-out naturally."
        )
        user_prompt = (
            f"Just played: {current_info}\n"
            f"Coming up: {next_info}\n"
            f"{extra_context}\n\nDJ:"
        )

        if self.backend == "mlx" and self._llm_model is not None:
            try:
                from mlx_lm import generate
                from mlx_lm.sample_utils import make_sampler

                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ]
                prompt = self._tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                sampler = make_sampler(temp=0.8)
                raw = generate(
                    self._llm_model,
                    self._tokenizer,
                    prompt=prompt,
                    max_tokens=64,
                    verbose=False,
                    sampler=sampler,
                )
            except Exception as e:
                print(f"[DJ] Generation error: {e}")
                raw = self._generate_script_template(
                    current_track, next_track, listener_context=listener_context, director_context=director_context
                )[0]
        else:
            raw = self._generate_script_template(
                current_track, next_track, listener_context=listener_context, director_context=director_context
            )[0]

        raw = raw.split("</think>")[-1]
        raw = raw.split("<|im_end|>")[0].split("<|im_start|>")[0].strip()
        raw = raw.replace("<think>", "").replace("</think>", "").strip()
        if not raw:
            raw = self._generate_script_template(
                current_track, next_track, listener_context=listener_context, director_context=director_context
            )[0]

        emotion = self._mood_to_emotion(next_mood)
        return raw, emotion

    def _mood_to_emotion(self, mood: str) -> DJEmotion:
        """Map track mood to DJ delivery emotion."""
        mood_map = {
            "ambient": DJEmotion(valence=0.3, arousal=0.2, energy="calm"),
            "lo-fi": DJEmotion(valence=0.4, arousal=0.2, energy="calm"),
            "upbeat": DJEmotion(valence=0.8, arousal=0.8, energy="energetic"),
            "energetic": DJEmotion(valence=0.7, arousal=0.9, energy="energetic"),
            "melancholy": DJEmotion(valence=-0.3, arousal=0.3, energy="calm"),
            "calm": DJEmotion(valence=0.2, arousal=0.2, energy="calm"),
            "neutral": DJEmotion(valence=0.0, arousal=0.5, energy="neutral"),
        }
        return mood_map.get(mood.lower() if mood else "neutral", DJEmotion(valence=0.0, arousal=0.5, energy="neutral"))

    def _synthesize(self, text: str, emotion: DJEmotion) -> np.ndarray:
        """
        Synthesize speech from text + emotion.
        Returns float32 audio samples (stereo interleaved at 48kHz).
        """
        if self.tts_backend == "mlx" and self._tts_model is not None:
            return self._synthesize_kokoro_mlx(text, emotion)
        return self._synthesize_mock(text)

    @staticmethod
    def _resample_to_broadcast(audio_mono: np.ndarray, orig_sr: int, target_sr: int = SAMPLE_RATE) -> np.ndarray:
        """Resample mono audio to 48kHz using soxr with scipy.signal.resample_poly fallback."""
        if orig_sr == target_sr:
            return np.asarray(audio_mono, dtype=DTYPE)
        try:
            import soxr
            return np.asarray(soxr.resample(audio_mono, orig_sr, target_sr), dtype=DTYPE)
        except Exception:
            from scipy import signal
            g = math.gcd(int(orig_sr), int(target_sr))
            up = int(target_sr) // g
            down = int(orig_sr) // g
            return np.asarray(signal.resample_poly(audio_mono, up, down), dtype=DTYPE)

    def _synthesize_kokoro_mlx(self, text: str, emotion: DJEmotion) -> np.ndarray:
        """Synthesize via mlx-audio Kokoro and resample to 48kHz stereo."""
        if self._tts_model is None:
            return self._synthesize_mock(text)

        try:
            speed = 0.9 if emotion.energy == "calm" else 1.1 if emotion.energy == "energetic" else 1.0
            voice = "af_bella"

            results = list(self._tts_model.generate(
                text=text,
                voice=voice,
                speed=speed,
                lang_code="a",
            ))

            if not results:
                return self._synthesize_mock(text)

            all_audio = [np.asarray(r.audio, dtype=DTYPE) for r in results]
            audio_mono = np.concatenate(all_audio).astype(DTYPE)

            audio_48k = self._resample_to_broadcast(audio_mono, int(self._tts_sample_rate), SAMPLE_RATE)
            return np.repeat(audio_48k[:, None], CHANNELS, axis=1).ravel().astype(DTYPE)

        except Exception as e:
            print(f"[DJ] TTS synthesis error: {e}")
            return self._synthesize_mock(text)

    def _synthesize_mock(self, text: str) -> np.ndarray:
        """Fallback: generate silence proportional to text length at 48kHz stereo."""
        seconds = max(2.0, len(text.split()) * 0.3)
        return np.zeros(int(round(seconds * SAMPLE_RATE)) * CHANNELS, dtype=DTYPE)

    def generate(
        self,
        current_track: Optional[Track],
        next_track: Optional[Track],
        listener_context: Optional[str] = None,
        precomputed_script: Optional[tuple[str, DJEmotion]] = None,
        director_context: Optional[dict[str, Any]] = None,
    ) -> DJScript:
        """
        Generate a complete DJ interstitial at 48kHz stereo.
        Never allocates a fresh MLX GPU stream per call and never loads the LLM
        when script_mode == "template".
        """
        t0 = time.perf_counter()

        if self.mode == "swappable":
            if self._tts_model is None:
                self._load_tts()

        try:
            if precomputed_script is not None:
                script, emotion = precomputed_script
            else:
                script, emotion = self.prepare_script(
                    current_track,
                    next_track,
                    listener_context=listener_context,
                    director_context=director_context,
                )
            t1 = time.perf_counter()

            dj_script = self.synthesize_script(script, emotion)
            t2 = time.perf_counter()
            print(
                f"[DJ] Interstitial: script={t1-t0:.1f}s, tts={t2-t1:.1f}s, "
                f"total={t2-t0:.1f}s, dur={dj_script.duration_seconds:.1f}s"
            )
            return dj_script
        finally:
            if self.mode == "swappable":
                self._tts_model = None
                gc.collect()


# --- Self-test ---
if __name__ == "__main__":
    print("DJInterstitial self-test")
    dj = DJInterstitial(
        model_path="mlx-community/Qwen3-4B-4bit",
        backend="mlx",
        mode="resident",
    )

    current = Track(title="Midnight Rain", audio_samples=np.zeros(100, dtype=DTYPE), duration_seconds=180.0, mood="ambient")
    next_track = Track(title="Solar Flare", audio_samples=np.zeros(100, dtype=DTYPE), duration_seconds=180.0, mood="energetic")

    script = dj.generate(current, next_track)
    print(f"DJ said: '{script.text}'")
    print(f"Audio: {script.duration_seconds:.1f}s, samples={len(script.audio_samples)}")
