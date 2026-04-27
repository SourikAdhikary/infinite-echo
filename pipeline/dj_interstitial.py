"""
dj_interstitial.py
DJ voiceover generation: script writing + TTS synthesis.

Responsibility:
    - Load a DJ reasoning model (Qwen3-4B via mlx-lm)
    - Generate short scripts (2-4 sentences) referencing current/next track
    - Synthesize voice via Kokoro (mlx-audio)
    - Return audio samples ready for the broadcast buffer (44.1kHz stereo)

Key constraint:
    The DJ model stays RESIDENT alongside ACE-Step 1.5 because the 2B
    variant leaves ~6.7GB of headroom. No swapping needed.

Dependencies:
    - mlx-lm (for MLX LLM path)
    - mlx-audio (for Kokoro TTS path)
    - librosa (for resampling 24kHz -> 44.1kHz)
"""

import gc
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline.scheduler import Track, DJScript


@dataclass
class DJEmotion:
    """Emotional parameters for the DJ delivery."""
    valence: float        # -1.0 to 1.0
    arousal: float        # 0.0 to 1.0
    energy: str           # "calm", "neutral", "energetic"


class DJInterstitial:
    """
    Generates DJ voiceovers for track transitions.

    MEMORY CONSTRAINT: Under the 16GB budget, we use Qwen3-4B (~2.5GB)
    instead of Gemma 4 (~15GB) because Gemma 4 cannot coexist with ACE-Step.
    Kokoro TTS (~0.3GB) is used instead of CosyVoice2 (~3-4GB).

    Supports two backends:
        "mlx":      Primary path using mlx-lm + mlx-audio (guaranteed to work)
        "metalrt":  Future path using MetalRT bindings (stubbed)

    Supports two script modes:
        "llm":      Use Qwen3-4B for dynamic scripts (~9s latency)
        "template": Use pre-written templates with slot-filling (~0ms latency)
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
        else:
            # Template mode: still need TTS, but skip LLM load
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
        if self.tts_backend == "metalrt":
            try:
                from infra.metalrt_bindings import MetalRTManager
                # stub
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

    def _generate_script(
        self,
        current_track: Optional[Track],
        next_track: Optional[Track],
        listener_context: Optional[str] = None,
    ) -> tuple[str, DJEmotion]:
        """
        Generate a DJ script referencing the tracks.
        Returns (script_text, emotion_params).
        """
        if self.script_mode == "template":
            return self._generate_script_template(current_track, next_track)
        return self._generate_script_llm(current_track, next_track, listener_context)

    def _generate_script_template(
        self,
        current_track: Optional[Track],
        next_track: Optional[Track],
    ) -> tuple[str, DJEmotion]:
        """Fast template-based DJ script (~0ms)."""
        current_title = current_track.title if current_track else "that track"
        next_title = next_track.title if next_track else "something special"
        current_mood = current_track.mood if current_track else "smooth"
        next_mood = next_track.mood if next_track else "fresh"

        # Truncate titles for natural speech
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
        emotion = self._mood_to_emotion(next_mood)
        return script, emotion

    def _generate_script_llm(
        self,
        current_track: Optional[Track],
        next_track: Optional[Track],
        listener_context: Optional[str] = None,
    ) -> tuple[str, DJEmotion]:
        """LLM-based DJ script (~9s)."""
        current_info = f'"{current_track.title}" ({current_track.mood})' if current_track else "the last track"
        next_info = f'"{next_track.title}" ({next_track.mood})' if next_track else "something special"

        system_prompt = "You are Infinite Echo, a warm AI radio DJ. Keep responses to 1-2 sentences. Be conversational and reference the music mood when relevant."
        user_prompt = f"Just played: {current_info}\nComing up: {next_info}\n{listener_context or ''}\n\nDJ:"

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
                    max_tokens=48,
                    verbose=False,
                    sampler=sampler,
                )
            except Exception as e:
                print(f"[DJ] Generation error: {e}")
                raw = "That was beautiful. Next up, something just as incredible."
        else:
            raw = "That was beautiful. Next up, something just as incredible."

        raw = raw.split("</think>")[-1]
        raw = raw.split("<|im_end|>")[0].split("<|im_start|>")[0].strip()
        raw = raw.replace("<think>", "").replace("</think>", "").strip()
        if not raw:
            raw = "That was beautiful. Next up, something just as incredible."

        emotion = self._mood_to_emotion(next_track.mood if next_track else "neutral")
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
        Returns float32 audio samples (stereo interleaved at 44.1kHz).
        """
        if self.tts_backend == "mlx" and self._tts_model is not None:
            return self._synthesize_kokoro_mlx(text, emotion)
        return self._synthesize_mock(text)

    def _synthesize_kokoro_mlx(self, text: str, emotion: DJEmotion) -> np.ndarray:
        """Synthesize via mlx-audio Kokoro."""
        import librosa

        if self._tts_model is None:
            return self._synthesize_mock(text)

        try:
            # Adjust speed based on emotion
            speed = 0.9 if emotion.energy == "calm" else 1.1 if emotion.energy == "energetic" else 1.0
            voice = "af_bella"  # Default female voice

            results = list(self._tts_model.generate(
                text=text,
                voice=voice,
                speed=speed,
                lang_code="a",
            ))

            if not results:
                return self._synthesize_mock(text)

            # Concatenate all segments
            import numpy as np
            all_audio = [np.array(r.audio) for r in results]
            audio_mono = np.concatenate(all_audio).astype(np.float32)

            # Resample from 24kHz to 44.1kHz
            audio_mono_44k = librosa.resample(
                audio_mono,
                orig_sr=self._tts_sample_rate,
                target_sr=44100,
            )

            # Convert mono to stereo interleaved
            stereo = np.zeros(len(audio_mono_44k) * 2, dtype=np.float32)
            stereo[0::2] = audio_mono_44k
            stereo[1::2] = audio_mono_44k

            return stereo

        except Exception as e:
            print(f"[DJ] TTS synthesis error: {e}")
            return self._synthesize_mock(text)

    def _synthesize_mock(self, text: str) -> np.ndarray:
        """Fallback: generate silence proportional to text length."""
        seconds = max(2.0, len(text.split()) * 0.3)
        return np.zeros(int(seconds * 44100 * 2), dtype=np.float32)

    def generate(
        self,
        current_track: Optional[Track],
        next_track: Optional[Track],
        listener_context: Optional[str] = None,
    ) -> DJScript:
        """
        Generate a complete DJ interstitial.
        """
        # Ensure MLX stream is set for this thread
        try:
            import mlx.core as mx
            mx.set_default_stream(mx.new_stream(mx.gpu))
        except Exception:
            pass

        t0 = time.perf_counter()

        if self.mode == "swappable":
            self._load_llm()
            self._load_tts()

        script, emotion = self._generate_script(current_track, next_track, listener_context)
        t1 = time.perf_counter()

        samples = self._synthesize(script, emotion)
        duration = len(samples) / (44100 * 2)

        if self.mode == "swappable":
            self._unload_llm()
            self._tts_model = None
            gc.collect()

        t2 = time.perf_counter()
        print(f"[DJ] Interstitial: script={t1-t0:.1f}s, tts={t2-t1:.1f}s, total={t2-t0:.1f}s, dur={duration:.1f}s")

        return DJScript(text=script, audio_samples=samples, duration_seconds=duration)


# --- Self-test ---
if __name__ == "__main__":
    print("DJInterstitial self-test")
    dj = DJInterstitial(
        model_path="mlx-community/Qwen3-4B-4bit",
        backend="mlx",
        mode="resident",
    )

    current = Track(title="Midnight Rain", audio_samples=np.zeros(100), duration_seconds=180.0, mood="ambient")
    next_track = Track(title="Solar Flare", audio_samples=np.zeros(100), duration_seconds=180.0, mood="energetic")

    script = dj.generate(current, next_track)
    print(f"DJ said: '{script.text}'")
    print(f"Audio: {script.duration_seconds:.1f}s, samples={len(script.audio_samples)}")