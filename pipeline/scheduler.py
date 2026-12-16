"""
scheduler.py
Radio station state machine and track scheduler with look-ahead generation.

Manages the lifecycle of the broadcast:
    STATE_GENERATING   -> Generate or dequeue next track (held in memory until mixed)
    STATE_PLAYING      -> Track is playing from buffer
    STATE_INTERSTITIAL -> DJ voiceover generation
    STATE_FUSION       -> Crossfade / DJ bed-duck / latent morph mix into AudioBuffer
    STATE_EMERGENCY    -> Buffer critically low, inject short fallback silence

Audio enters AudioBuffer in exact broadcast order:
    [Track A body] -> [Crossfade / DJ over bed] -> [Track B body]
"""

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from dataclasses import dataclass, field
import enum
import inspect
from pathlib import Path
import queue
import sys
import threading
import time
from typing import Any, Callable, Optional
import uuid

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline.broadcast import AudioBuffer, BufferHealth, CHANNELS, DTYPE, SAMPLE_RATE


class RadioState(enum.Enum):
    GENERATING = "generating"
    PLAYING = "playing"
    INTERSTITIAL = "interstitial"
    FUSION = "fusion"
    EMERGENCY = "emergency"
    IDLE = "idle"


@dataclass
class GenerationMetrics:
    """Performance and memory metrics for a generation job."""
    duration_seconds: float
    generation_time_seconds: float
    rtf: float  # real-time factor (gen_time / duration)
    peak_memory_gb: float
    mlx_peak_memory_gb: float = 0.0
    process_rss_gb: float = 0.0
    active_backend: str = "unknown"   # "mlx" | "pytorch_mps" | "pytorch_cpu" | "mock"
    vae_backend: str = "unknown"      # "mlx" | "pytorch" | "mock"
    mlx_cliff_detected: bool = False


@dataclass
class Track:
    """A generated track with metadata."""
    title: str
    audio_samples: np.ndarray
    duration_seconds: float
    latent_embeddings: Optional[np.ndarray] = None  # shape (T, 64) @ 25Hz float32
    lyrics: Optional[str] = None
    mood: Optional[str] = None
    genre: Optional[str] = None
    bpm: Optional[int] = None
    keyscale: Optional[str] = None
    prompt: Optional[str] = None
    vocal_language: str = "unknown"
    instrumental: bool = True
    arc_phase: Optional[str] = None
    metrics: Optional[GenerationMetrics] = None
    track_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    created_at: float = field(default_factory=time.time)
    liked: bool = False


@dataclass
class DJScript:
    """A synthesized DJ voiceover."""
    text: str
    audio_samples: np.ndarray
    duration_seconds: float


class RadioScheduler:
    """
    Central scheduler for Infinite Echo.

    Writes audio to AudioBuffer in exact broadcast order:
        [Track A body] -> [Crossfade / DJ over bed] -> [Track B body]
    and updates last_track / current_track unconditionally on every track.
    """

    def __init__(
        self,
        buffer: AudioBuffer,
        music_generator: Callable[..., Track],
        dj_generator: Callable[..., DJScript],
        fusion_engine: Optional[Callable[[Track, Track], np.ndarray]] = None,
        interstitial_interval_tracks: int = 1,
        min_buffer_seconds: float = 60.0,
        fusion_obj: Optional[Any] = None,
        transition_mode: str = "crossfade",
        fusion_duration: float = 3.0,
        dj_script_preparer: Optional[Callable[..., Any]] = None,
        dj_obj: Optional[Any] = None,
        director: Optional[Any] = None,
        mlx_lock: Optional[Any] = None,
        dj_pregen_timeout: float = 5.0,
        async_dj_pregen: bool = True,
    ):
        self.buffer = buffer
        self.music_generator = music_generator
        self.dj_generator = dj_generator
        self.dj_obj = dj_obj
        if dj_script_preparer is not None:
            self.dj_script_preparer = dj_script_preparer
        elif dj_obj is not None and callable(getattr(dj_obj, "prepare_script", None)):
            self.dj_script_preparer = dj_obj.prepare_script
        else:
            self.dj_script_preparer = None
        if not async_dj_pregen:
            self.dj_script_preparer = None
        self.director = director
        self._mlx_lock = mlx_lock
        self._dj_pregen_timeout = float(dj_pregen_timeout)
        self.fusion_engine = fusion_engine
        self.fusion_obj = fusion_obj
        self.transition_mode = transition_mode if transition_mode in {"crossfade", "morph"} else "crossfade"
        self.fusion_duration = float(fusion_duration)
        self.interstitial_interval = interstitial_interval_tracks

        max_buf_seconds = float(self.buffer.capacity / (self.buffer.sample_rate * self.buffer.channels))
        self.min_buffer_seconds = min(float(min_buffer_seconds), max_buf_seconds)
        self.buffer.min_buffer_seconds = self.min_buffer_seconds

        self.state = RadioState.IDLE
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._loop_wake = threading.Event()

        # Look-ahead generation pipeline
        self._gen_queue: queue.Queue[Track] = queue.Queue(maxsize=2)
        self._gen_thread: Optional[threading.Thread] = None
        self._gen_running = False
        self._look_ahead_enabled = False
        self._gen_inflight = False
        self._gen_failures = 0
        self._last_wait_log = 0.0

        # Async DJ script pre-generation (single-worker executor)
        self._dj_executor: Optional[ThreadPoolExecutor] = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="ie-dj-pregen",
        )
        self._dj_pregen_lock = threading.Lock()
        self._dj_pregen_entry: Optional[tuple[Optional[str], Optional[str], Future]] = None

        # Transition & skip state
        self._pending_tail: np.ndarray = np.zeros(0, dtype=DTYPE)
        self._pending_dj: Optional[DJScript] = None
        self._pending_shoutout: Optional[str] = None
        self._skip_requested = threading.Event()
        self._expected_track_duration: float = 0.0
        self._steer_lock = threading.Lock()
        self._steer_epoch: int = 0

        # Track history
        self.track_count = 0
        self.current_track: Optional[Track] = None
        self.next_track: Optional[Track] = None
        self.last_track: Optional[Track] = None
        self.last_dj_script: Optional[DJScript] = None
        self.recent_tracks: deque[Track] = deque(maxlen=5)
        self._metrics_history: deque[GenerationMetrics] = deque(maxlen=50)
        self._last_metrics: Optional[GenerationMetrics] = None

        # Status listeners (for WebSocket immediate push)
        self._status_listeners: list[Callable[[], None]] = []
        self._status_listeners_lock = threading.Lock()

        # Metrics
        self.state_changes: list[tuple[float, RadioState]] = []

    def _align_samples(self, samples: Optional[np.ndarray]) -> np.ndarray:
        if samples is None:
            return np.zeros(0, dtype=DTYPE)
        arr = np.asarray(samples, dtype=DTYPE).ravel()
        rem = len(arr) % self.buffer.channels
        if rem != 0:
            arr = arr[: len(arr) - rem]
        return arr

    def _transition_samples(self) -> int:
        frames = max(0, int(round(self.fusion_duration * self.buffer.sample_rate)))
        return frames * self.buffer.channels

    def _record_recent_track(self, track: Optional[Track]) -> None:
        if track is None:
            return
        if track.metrics is not None:
            self._last_metrics = track.metrics
            if not self._metrics_history or self._metrics_history[-1] is not track.metrics:
                self._metrics_history.append(track.metrics)
        for existing in self.recent_tracks:
            if existing.track_id == track.track_id:
                return
        self.recent_tracks.append(track)

    def add_status_listener(self, callback: Callable[[], None]) -> None:
        with self._status_listeners_lock:
            if callback not in self._status_listeners:
                self._status_listeners.append(callback)

    def remove_status_listener(self, callback: Callable[[], None]) -> None:
        with self._status_listeners_lock:
            if callback in self._status_listeners:
                self._status_listeners.remove(callback)

    def notify_status_change(self) -> None:
        with self._status_listeners_lock:
            listeners = list(self._status_listeners)
        for cb in listeners:
            try:
                cb()
            except Exception:
                pass

    def _write_with_segment(
        self,
        samples: np.ndarray,
        track: Optional[Track],
        write_epoch: int,
    ) -> bool:
        """Write samples to buffer with epoch safety and atomic playhead segment tracking."""
        if len(samples) == 0:
            return True
        written = self.buffer.write(
            samples,
            block=True,
            write_epoch=write_epoch,
            track=track,
        )
        return written == len(samples)

    def _equal_power_crossfade(
        self,
        tail_a: np.ndarray,
        head_b: np.ndarray,
        duration_seconds: float,
    ) -> np.ndarray:
        if self.fusion_obj is not None and hasattr(self.fusion_obj, "crossfade"):
            return self.fusion_obj.crossfade(
                tail_a,
                head_b,
                duration_seconds=duration_seconds,
                sample_rate=self.buffer.sample_rate,
                channels=self.buffer.channels,
            )
        channels = self.buffer.channels
        n_frames = max(0, int(round(duration_seconds * self.buffer.sample_rate)))
        if n_frames == 0:
            return np.zeros(0, dtype=DTYPE)
        samples = n_frames * channels
        tail = tail_a[-samples:] if len(tail_a) >= samples else np.pad(tail_a, (samples - len(tail_a), 0))
        head = head_b[:samples] if len(head_b) >= samples else np.pad(head_b, (0, samples - len(head_b)))
        angles = np.linspace(0.0, np.pi / 2.0, n_frames, dtype=DTYPE)
        fade_out = np.repeat(np.cos(angles), channels)
        fade_in = np.repeat(np.sin(angles), channels)
        return np.clip(tail * fade_out + head * fade_in, -1.0, 1.0).astype(DTYPE)

    def _mix_dj_over_bed(self, bed_audio: np.ndarray, dj_audio: np.ndarray) -> np.ndarray:
        if self.fusion_obj is not None and hasattr(self.fusion_obj, "mix_dj_over_bed"):
            return self.fusion_obj.mix_dj_over_bed(
                bed_audio,
                dj_audio,
                duck_gain=0.25,
                ramp_seconds=0.1,
                sample_rate=self.buffer.sample_rate,
                channels=self.buffer.channels,
            )
        channels = self.buffer.channels
        sr = self.buffer.sample_rate
        n_out = max(len(bed_audio), len(dj_audio))
        bed = np.pad(bed_audio, (0, n_out - len(bed_audio))) if len(bed_audio) < n_out else bed_audio
        dj = np.pad(dj_audio, (0, n_out - len(dj_audio))) if len(dj_audio) < n_out else dj_audio
        total_frames = n_out // channels
        dj_frames = len(dj_audio) // channels
        env = np.ones(total_frames, dtype=DTYPE)
        ramp = min(max(1, int(round(0.1 * sr))), max(1, dj_frames // 2))
        if dj_frames >= 2:
            env[:ramp] = np.linspace(1.0, 0.25, ramp, dtype=DTYPE)
            if total_frames > dj_frames:
                env[ramp:dj_frames] = 0.25
                up = min(ramp, total_frames - dj_frames)
                env[dj_frames : dj_frames + up] = np.linspace(0.25, 1.0, up, dtype=DTYPE)
            else:
                hold_end = max(ramp, dj_frames - ramp)
                env[ramp:hold_end] = 0.25
                if dj_frames - hold_end > 0:
                    env[hold_end:dj_frames] = np.linspace(0.25, 1.0, dj_frames - hold_end, dtype=DTYPE)
        else:
            env[:dj_frames] = 0.25
        return np.clip(bed * np.repeat(env, channels) + dj, -1.0, 1.0).astype(DTYPE)

    def _invoke_dj_preparer(
        self,
        current_track: Optional[Track],
        next_track: Optional[Track],
        listener_context: Optional[str] = None,
        director_context: Optional[dict[str, Any]] = None,
    ) -> Any:
        """Invoke dj_script_preparer with signature-safe forwarding and optional MLX lock."""
        if self.dj_script_preparer is None:
            return None
        kwargs: dict[str, Any] = {}
        try:
            sig = inspect.signature(self.dj_script_preparer)
            accepts_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            if accepts_var_kw or "listener_context" in sig.parameters:
                if listener_context is not None:
                    kwargs["listener_context"] = listener_context
            if accepts_var_kw or "director_context" in sig.parameters:
                if director_context is not None:
                    kwargs["director_context"] = director_context
        except (TypeError, ValueError):
            pass

        if self._mlx_lock is not None:
            with self._mlx_lock:
                return self.dj_script_preparer(current_track, next_track, **kwargs)
        return self.dj_script_preparer(current_track, next_track, **kwargs)

    def _build_director_context(
        self,
        current_track: Optional[Track],
        next_track: Optional[Track],
        listener_context: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        if self.director is None:
            return None
        try:
            return self.director.build_dj_context(
                current_track,
                next_track,
                listener_context=listener_context,
            )
        except Exception:
            return None

    def pregenerate_dj_script(
        self,
        current_track: Optional[Track],
        next_track: Optional[Track],
        listener_context: Optional[str] = None,
        director_context: Optional[dict[str, Any]] = None,
    ) -> Optional[Future]:
        """Submit async DJ script pre-generation to single-worker executor."""
        if self.dj_script_preparer is None:
            return None
        next_id = getattr(next_track, "track_id", None)
        with self._dj_pregen_lock:
            if self._dj_executor is None:
                self._dj_executor = ThreadPoolExecutor(
                    max_workers=1,
                    thread_name_prefix="ie-dj-pregen",
                )
            if self._dj_pregen_entry is not None:
                prev_id, prev_ctx, prev_fut = self._dj_pregen_entry
                if prev_id == next_id and prev_ctx == listener_context and not prev_fut.cancelled():
                    return prev_fut
                prev_fut.cancel()
            ctx = director_context
            if ctx is None:
                ctx = self._build_director_context(
                    current_track,
                    next_track,
                    listener_context=listener_context,
                )
            fut = self._dj_executor.submit(
                self._invoke_dj_preparer,
                current_track,
                next_track,
                listener_context,
                ctx,
            )
            self._dj_pregen_entry = (next_id, listener_context, fut)
            return fut

    def _cancel_dj_pregen(self) -> None:
        with self._dj_pregen_lock:
            if self._dj_pregen_entry is not None:
                _, _, fut = self._dj_pregen_entry
                fut.cancel()
                self._dj_pregen_entry = None

    def _consume_pregenerated_script(
        self,
        next_track: Optional[Track],
        listener_context: Optional[str],
    ) -> Optional[Any]:
        with self._dj_pregen_lock:
            entry = self._dj_pregen_entry
            self._dj_pregen_entry = None
        if entry is None:
            return None
        entry_id, entry_ctx, fut = entry
        next_id = getattr(next_track, "track_id", None)
        if entry_id != next_id or entry_ctx != listener_context:
            fut.cancel()
            return None
        try:
            return fut.result(timeout=self._dj_pregen_timeout)
        except (FuturesTimeoutError, Exception) as exc:
            fut.cancel()
            print(f"[Scheduler] Async DJ script pre-gen fallback ({exc})")
            return None

    def _invoke_dj_generator(
        self,
        current_track: Optional[Track],
        next_track: Optional[Track],
        listener_context: Optional[str] = None,
        director_context: Optional[dict[str, Any]] = None,
        precomputed_script: Optional[Any] = None,
    ) -> DJScript:
        """Signature-safe wrapper supporting 2-arg mocks and rich-context DJ generators."""
        kwargs: dict[str, Any] = {}
        try:
            sig = inspect.signature(self.dj_generator)
            accepts_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            if accepts_var_kw or "listener_context" in sig.parameters:
                if listener_context is not None:
                    kwargs["listener_context"] = listener_context
            if accepts_var_kw or "director_context" in sig.parameters:
                if director_context is not None:
                    kwargs["director_context"] = director_context
            if accepts_var_kw or "precomputed_script" in sig.parameters:
                if precomputed_script is not None:
                    kwargs["precomputed_script"] = precomputed_script
        except (TypeError, ValueError):
            pass
        if self._mlx_lock is not None:
            with self._mlx_lock:
                return self.dj_generator(current_track, next_track, **kwargs)
        return self.dj_generator(current_track, next_track, **kwargs)

    def commit_initial_track(self, track: Track) -> None:
        """
        Write Track 1's body to AudioBuffer while holding back its overlap tail
        in _pending_tail for the upcoming Track 1 -> Track 2 transition.
        """
        audio = self._align_samples(track.audio_samples)
        trans_samples = self._transition_samples()
        overlap = min(trans_samples, len(audio) // 2)
        overlap -= overlap % self.buffer.channels

        body = audio[: len(audio) - overlap]
        self._pending_tail = audio[len(audio) - overlap :]

        epoch = self.buffer.write_epoch
        self._write_with_segment(body, track, epoch)

        self.current_track = track
        self.track_count = max(self.track_count, 1)
        self._expected_track_duration = max(
            self._expected_track_duration, float(track.duration_seconds or 0.0)
        )
        self._record_recent_track(track)
        if self.director is not None:
            self.director.record_played(track)
        self.notify_status_change()

    def mix_and_commit_next_track(
        self,
        track_b: Track,
        dj_script: Optional[DJScript] = None,
    ) -> bool:
        """
        Mix current_track tail + optional DJ voiceover + track_b intro, write
        [Crossfade / DJ over bed] -> [Track B body] to AudioBuffer, hold back
        Track B's tail in _pending_tail, and update last_track/current_track.
        Returns True if commit completed without abort.
        """
        if self._skip_requested.is_set():
            self.buffer.truncate_unread_with_fade(0.05)
            self._skip_requested.clear()
            self._pending_tail = np.zeros(0, dtype=DTYPE)

        write_epoch = self.buffer.write_epoch
        channels = self.buffer.channels
        sr = self.buffer.sample_rate
        audio_b = self._align_samples(track_b.audio_samples)
        trans_samples = self._transition_samples()

        # Resolve Track A tail (with fallback slice for external pre-fills)
        if len(self._pending_tail) > 0:
            tail_a = self._pending_tail
        elif self.current_track is not None and len(self.current_track.audio_samples) > 0:
            raw_a = self._align_samples(self.current_track.audio_samples)
            fb_overlap = min(trans_samples, len(raw_a))
            fb_overlap -= fb_overlap % channels
            tail_a = raw_a[-fb_overlap:] if fb_overlap > 0 else np.zeros(0, dtype=DTYPE)
        else:
            tail_a = np.zeros(0, dtype=DTYPE)

        dj_audio = (
            self._align_samples(dj_script.audio_samples)
            if (dj_script is not None and len(dj_script.audio_samples) > 0)
            else np.zeros(0, dtype=DTYPE)
        )

        prefix_a = np.zeros(0, dtype=DTYPE)
        use_morph = (
            self.transition_mode == "morph"
            and self.fusion_engine is not None
            and self.current_track is not None
        )

        if use_morph:
            if len(tail_a) > 0:
                n_frames = len(tail_a) // channels
                fade = np.repeat(np.linspace(1.0, 0.0, n_frames, dtype=DTYPE), channels)
                prefix_a = (tail_a * fade).astype(DTYPE)

            morph_audio = self._align_samples(self.fusion_engine(self.current_track, track_b))
            if len(dj_audio) > 0:
                extra_needed = max(0, len(dj_audio) - len(morph_audio))
                extra_from_b = min(extra_needed, len(audio_b))
                extra_from_b -= extra_from_b % channels
                bed_parts = [morph_audio]
                if extra_from_b > 0:
                    bed_parts.append(audio_b[:extra_from_b])
                bed = np.concatenate(bed_parts) if bed_parts else np.zeros(0, dtype=DTYPE)
                if len(bed) < len(dj_audio):
                    bed = np.pad(bed, (0, len(dj_audio) - len(bed)))
                mixed_transition = self._mix_dj_over_bed(bed, dj_audio)
                body_offset = extra_from_b
            else:
                mixed_transition = morph_audio
                body_offset = 0
        else:
            overlap = min(trans_samples, len(tail_a), len(audio_b) // 2)
            overlap -= overlap % channels

            if overlap > 0:
                if len(tail_a) > overlap:
                    prefix_a = tail_a[: len(tail_a) - overlap]
                head_b = audio_b[:overlap]
                overlap_dur = overlap / (sr * channels)
                mixed_transition = self._equal_power_crossfade(tail_a[-overlap:], head_b, overlap_dur)
            else:
                prefix_a = tail_a
                mixed_transition = np.zeros(0, dtype=DTYPE)

            if len(dj_audio) > 0:
                extra_needed = max(0, len(dj_audio) - len(mixed_transition))
                avail_after = max(0, len(audio_b) - overlap)
                extra_from_b = min(extra_needed, avail_after)
                extra_from_b -= extra_from_b % channels
                bed_parts = [mixed_transition] if len(mixed_transition) > 0 else []
                if extra_from_b > 0:
                    bed_parts.append(audio_b[overlap : overlap + extra_from_b])
                bed = np.concatenate(bed_parts) if bed_parts else np.zeros(0, dtype=DTYPE)
                if len(bed) < len(dj_audio):
                    bed = np.pad(bed, (0, len(dj_audio) - len(bed)))
                mixed_transition = self._mix_dj_over_bed(bed, dj_audio)
                body_offset = overlap + extra_from_b
            else:
                body_offset = overlap

        rem_b = max(0, len(audio_b) - body_offset)
        next_tail_len = min(trans_samples, rem_b // 2)
        next_tail_len -= next_tail_len % channels
        body_b = audio_b[body_offset : len(audio_b) - next_tail_len]
        next_pending_tail = audio_b[len(audio_b) - next_tail_len :]

        # Write in exact broadcast order: [Track A tail] -> [Crossfade/Morph/DJ] -> [Track B body]
        if len(prefix_a) > 0:
            if not self._write_with_segment(prefix_a, self.current_track, write_epoch):
                self._handle_write_abort()
                return False

        if len(mixed_transition) > 0:
            if not self._write_with_segment(mixed_transition, track_b, write_epoch):
                self._handle_write_abort()
                return False

        if len(body_b) > 0:
            if not self._write_with_segment(body_b, track_b, write_epoch):
                self._handle_write_abort()
                return False

        self._pending_tail = next_pending_tail
        self._record_recent_track(self.current_track)
        self.last_track = self.current_track
        self.current_track = track_b
        self.next_track = None
        self._pending_dj = None
        if track_b.duration_seconds:
            self._expected_track_duration = float(track_b.duration_seconds)
        self._record_recent_track(track_b)
        if self.director is not None:
            self.director.record_played(track_b)
        self.notify_status_change()
        return True

    def _handle_write_abort(self) -> None:
        """Clean up transient transition state after a skip/stop aborts a blocked write."""
        self._pending_tail = np.zeros(0, dtype=DTYPE)
        self.next_track = None
        self._pending_dj = None

    def _peek_lookahead_track(self) -> Optional[Track]:
        """Non-destructively peek the first queued look-ahead track if any."""
        with self._gen_queue.mutex:
            if self._gen_queue.queue:
                return self._gen_queue.queue[0]
        return None

    def get_now_playing_and_up_next(self) -> tuple[Optional[Track], Optional[Track]]:
        """
        Return (now_playing, up_next) aligned to the AudioBuffer read playhead,
        falling back cleanly to scheduler.current_track / next_track / look-ahead queue.
        """
        playhead_now, playhead_next = self.buffer.get_playhead_state()
        now_playing = playhead_now if playhead_now is not None else self.current_track

        up_next: Optional[Track] = None
        candidates = (
            playhead_next,
            self.next_track,
            self.current_track if playhead_now is not None else None,
            self._peek_lookahead_track(),
        )
        for cand in candidates:
            if cand is None:
                continue
            if now_playing is not None and self.buffer._same_track(cand, now_playing):
                continue
            up_next = cand
            break
        return now_playing, up_next

    def get_now_playing(self) -> Optional[Track]:
        """Return the track currently at the AudioBuffer read playhead (with fallback)."""
        now_playing, _ = self.get_now_playing_and_up_next()
        return now_playing

    def get_up_next(self) -> Optional[Track]:
        """Return the next queued/buffered track."""
        _, up_next = self.get_now_playing_and_up_next()
        return up_next

    def find_track(self, track_id: Optional[str] = None) -> Optional[Track]:
        """Resolve playhead now_playing (when track_id is None) or matching recent track."""
        now_playing, up_next = self.get_now_playing_and_up_next()
        if track_id is None:
            return now_playing

        candidates: list[Optional[Track]] = [
            now_playing,
            up_next,
            self.current_track,
            self.next_track,
            self.last_track,
        ]
        candidates.extend(reversed(self.recent_tracks))
        for cand in candidates:
            if cand is not None and getattr(cand, "track_id", None) == track_id:
                return cand
        return None

    def get_steering_queue(self) -> list[str]:
        """Return pending listener steering requests from director and scheduler."""
        items: list[str] = []
        if self.director is not None:
            lock = getattr(self.director, "_lock", None)
            sq = getattr(self.director, "steering_queue", None)
            if sq is not None:
                if lock is not None:
                    with lock:
                        items.extend(str(x) for x in sq)
                else:
                    items.extend(str(x) for x in sq)
        if self._pending_shoutout and self._pending_shoutout not in items:
            items.insert(0, self._pending_shoutout)
        return items

    def get_metrics_summary(self) -> dict[str, Any]:
        """Summarize generation RTF, memory, and MLX backend telemetry."""
        now_playing = self.get_now_playing()
        latest = (
            now_playing.metrics
            if now_playing is not None and now_playing.metrics is not None
            else self._last_metrics
        )
        if latest is None:
            for tr in reversed(self.recent_tracks):
                if tr.metrics is not None:
                    latest = tr.metrics
                    break

        history = list(self._metrics_history)
        if latest is not None and latest not in history:
            history.append(latest)

        avg_rtf = (
            sum(float(m.rtf) for m in history) / len(history)
            if history
            else 0.0
        )
        peak_mem = max((float(m.peak_memory_gb) for m in history), default=0.0)
        mlx_peak = max((float(m.mlx_peak_memory_gb) for m in history), default=0.0)
        rss_gb = float(latest.process_rss_gb) if latest is not None else 0.0
        if rss_gb <= 0.0:
            try:
                import psutil
                rss_gb = float(psutil.Process().memory_info().rss) / (1024 ** 3)
            except Exception:
                rss_gb = 0.0

        return {
            "live_rtf": round(float(latest.rtf), 4) if latest is not None else 0.0,
            "avg_rtf": round(float(avg_rtf), 4),
            "peak_memory_gb": round(max(peak_mem, rss_gb), 3),
            "mlx_peak_memory_gb": round(mlx_peak, 3),
            "process_rss_gb": round(rss_gb, 3),
            "active_backend": latest.active_backend if latest is not None else "unknown",
            "vae_backend": latest.vae_backend if latest is not None else "unknown",
            "mlx_cliff_detected": any(bool(m.mlx_cliff_detected) for m in history),
            "track_count": int(self.track_count),
        }

    def request_skip(self) -> None:
        """Skip the currently playing/queued audio with a click-free 50ms fade."""
        self._skip_requested.set()
        self._cancel_dj_pregen()
        self.buffer.truncate_unread_with_fade(0.05)
        self._pending_tail = np.zeros(0, dtype=DTYPE)
        self._loop_wake.set()
        self.notify_status_change()

    def invalidate_look_ahead_queue(self) -> int:
        """Flush unmixed tracks in the look-ahead queue (e.g. on live steering)."""
        with self._steer_lock:
            self._steer_epoch += 1
        discarded = 0
        while True:
            try:
                self._gen_queue.get_nowait()
                discarded += 1
            except queue.Empty:
                break
        inv_fn = getattr(self.music_generator, "invalidate_queue", None)
        if callable(inv_fn):
            try:
                discarded += int(inv_fn() or 0)
            except Exception:
                pass
        self._cancel_dj_pregen()
        return discarded

    def request_shoutout(self, listener_context: str) -> None:
        """Schedule a DJ shout-out on the next transition and flush unmixed look-ahead tracks."""
        with self._steer_lock:
            self._pending_shoutout = listener_context
        self.invalidate_look_ahead_queue()
        self._loop_wake.set()
        self.notify_status_change()

    def start(self, threaded: bool = False, look_ahead: bool = False):
        """Begin the scheduler loop."""
        self._running = True
        self._loop_wake.clear()
        self._look_ahead_enabled = look_ahead
        if look_ahead:
            self._start_generation_worker()
        if self.current_track is not None and self.buffer.health().fill_seconds > 0:
            self.state = RadioState.PLAYING
            self._record_recent_track(self.current_track)
            if not self._expected_track_duration and self.current_track.duration_seconds:
                self._expected_track_duration = float(self.current_track.duration_seconds)
        if threaded:
            self._thread = threading.Thread(target=self._run_loop, daemon=True)
            self._thread.start()
            print("[Scheduler] Started (threaded)")
        else:
            self._thread = None
            print("[Scheduler] Started (synchronous)")

    def _start_generation_worker(self):
        """Launch background thread that pre-generates tracks."""
        if self._gen_thread and self._gen_thread.is_alive():
            return
        self._gen_running = True
        self._gen_thread = threading.Thread(
            target=self._generation_worker,
            name="radio-generation-worker",
            daemon=True,
        )
        self._gen_thread.start()
        print("[Scheduler] Look-ahead generation worker started")

    def _generation_worker(self):
        """Continuously generate tracks and put them in the queue."""
        is_mp = bool(getattr(self.music_generator, "is_mp_worker", False))
        if not is_mp:
            try:
                import mlx.core as mx
                mx.set_default_stream(mx.new_stream(mx.gpu))
                print("[Scheduler] Generation worker MLX stream initialized")
            except Exception as e:
                print(f"[Scheduler] Generation worker MLX init note: {e}")

        while self._gen_running:
            if self._gen_queue.full():
                time.sleep(0.25)
                continue

            with self._steer_lock:
                steer_epoch = self._steer_epoch

            try:
                self._gen_inflight = True
                if self._mlx_lock is not None:
                    with self._mlx_lock:
                        track = self.music_generator()
                else:
                    track = self.music_generator()
                self._gen_inflight = False
                self._gen_failures = 0

                discarded_stale = False
                while self._gen_running:
                    with self._steer_lock:
                        if self._steer_epoch != steer_epoch:
                            discarded_stale = True
                            break
                    try:
                        self._gen_queue.put(track, timeout=0.5)
                        self.notify_status_change()
                        print(
                            "[Scheduler] Look-ahead queued "
                            f"'{track.title}' ({self._gen_queue.qsize()}/{self._gen_queue.maxsize})"
                        )
                        next_idx = self.track_count + 1
                        dj_due_next = (
                            self.current_track is not None
                            and (
                                (self.interstitial_interval > 0 and next_idx % self.interstitial_interval == 0)
                                or self._pending_shoutout is not None
                            )
                        )
                        if dj_due_next and self.dj_script_preparer is not None and self._gen_queue.qsize() == 1:
                            self.pregenerate_dj_script(
                                self.current_track,
                                track,
                                listener_context=self._pending_shoutout,
                            )
                        break
                    except queue.Full:
                        continue
                if discarded_stale:
                    print(f"[Scheduler] Discarded stale pre-steer look-ahead track '{track.title}'")
                    continue
            except Exception as e:
                self._gen_inflight = False
                if getattr(e, "is_invalidation", False) or "Request invalidated" in str(e):
                    print("[Scheduler] Look-ahead generation invalidated by steering; retrying")
                    continue
                self._gen_failures += 1
                print(f"[Scheduler] Generation worker error: {e}")
                time.sleep(0.5)

    def run(self):
        """Run the scheduler loop synchronously in the current thread."""
        self._run_loop()

    def _run_loop(self):
        """Main scheduler loop."""
        emergency_threshold = min(4.0, self.min_buffer_seconds * 0.4)

        while self._running:
            health = self.buffer.health()

            # Emergency: buffer critically low (only preempt PLAYING when a track has started;
            # never preempt IDLE, GENERATING, INTERSTITIAL, or FUSION so in-flight tracks/DJ breaks are preserved)
            if (
                self.state == RadioState.PLAYING
                and self.current_track is not None
                and not self._skip_requested.is_set()
                and health.fill_seconds < emergency_threshold
            ):
                self._transition(RadioState.EMERGENCY)
                self._handle_emergency()
                self._loop_wake.wait(timeout=0.1)
                self._loop_wake.clear()
                continue

            if self.state == RadioState.IDLE:
                self._transition(RadioState.GENERATING)

            elif self.state == RadioState.GENERATING:
                self._handle_generating()

            elif self.state == RadioState.PLAYING:
                self._handle_playing(health)

            elif self.state == RadioState.INTERSTITIAL:
                self._handle_interstitial()

            elif self.state == RadioState.FUSION:
                self._handle_fusion()

            elif self.state == RadioState.EMERGENCY:
                self._handle_emergency()

            if not self._running:
                break
            if self._skip_requested.is_set():
                continue
            self._loop_wake.wait(timeout=0.25)
            self._loop_wake.clear()

    def stop(self):
        """Stop the scheduler, abort any blocked buffer writes, and join worker threads."""
        self._running = False
        self._gen_running = False
        self._loop_wake.set()
        self._cancel_dj_pregen()
        with self._dj_pregen_lock:
            if self._dj_executor is not None:
                self._dj_executor.shutdown(wait=False, cancel_futures=True)
                self._dj_executor = None
        self.buffer.abort_writes()
        self.buffer.close()
        if self._thread and self._thread is not threading.current_thread():
            self._thread.join(timeout=5.0)
        if self._gen_thread and self._gen_thread is not threading.current_thread():
            if self._gen_inflight:
                print("[Scheduler] Waiting for generation worker to finish current track...")
                self._gen_thread.join(timeout=10.0)
            else:
                self._gen_thread.join(timeout=5.0)
            if self._gen_thread.is_alive():
                print("[Scheduler] Generation worker still finishing current track")
        print("[Scheduler] Stopped")

    def _transition(self, new_state: RadioState):
        old = self.state
        self.state = new_state
        self.state_changes.append((time.time(), new_state))
        print(f"[Scheduler] {old.value} -> {new_state.value}")
        self.notify_status_change()

    def _acquire_next_track(self) -> Optional[tuple[Track, str]]:
        try:
            track = self._gen_queue.get_nowait()
            return track, "queue"
        except queue.Empty:
            worker_alive = self._gen_thread is not None and self._gen_thread.is_alive()
            worker_viable = worker_alive and self._gen_failures < 3
            if self._look_ahead_enabled and (self._gen_inflight or worker_viable):
                now = time.time()
                if now - self._last_wait_log > 5.0:
                    health = self.buffer.health()
                    print(
                        "[Scheduler] Waiting for look-ahead track "
                        f"(inflight={self._gen_inflight}, queue={self._gen_queue.qsize()}, "
                        f"failures={self._gen_failures}, buffer={health.fill_seconds:.1f}s)"
                    )
                    self._last_wait_log = now
                return None

            if self._look_ahead_enabled and self._gen_failures >= 3:
                self._gen_running = False
                self._look_ahead_enabled = False
                print("[Scheduler] Look-ahead disabled after repeated generation worker failures")

            reason = "worker unavailable" if self._look_ahead_enabled else "look-ahead disabled"
            print(f"[Scheduler] Queue empty, generating synchronously ({reason})...")
            if self._mlx_lock is not None:
                with self._mlx_lock:
                    track = self.music_generator()
            else:
                track = self.music_generator()
            return track, "sync"

    def _handle_generating(self):
        """Acquire next track without writing Track B before transition mixing."""
        print("[Scheduler] Getting next track...")
        acquired = self._acquire_next_track()
        if acquired is None:
            return
        track, source = acquired
        print(f"[Scheduler] Got '{track.title}' ({track.duration_seconds:.1f}s) from {source}")

        if self.current_track is None:
            self.commit_initial_track(track)
            self._transition(RadioState.PLAYING)
            return

        # Hold Track B in memory until interstitial + fusion mixing complete
        self.next_track = track
        self.track_count += 1
        if track.metrics is not None:
            self._last_metrics = track.metrics
            self._metrics_history.append(track.metrics)
        if track.duration_seconds:
            self._expected_track_duration = float(track.duration_seconds)
        self.notify_status_change()

        dj_due = (
            (self.interstitial_interval > 0 and self.track_count % self.interstitial_interval == 0)
            or self._pending_shoutout is not None
        )
        if dj_due:
            if self.dj_script_preparer is not None:
                self.pregenerate_dj_script(
                    self.current_track,
                    track,
                    listener_context=self._pending_shoutout,
                )
            self._transition(RadioState.INTERSTITIAL)
        else:
            self._pending_dj = None
            self._transition(RadioState.FUSION)

    def _handle_playing(self, health: BufferHealth):
        """While track plays, decide when to begin generating/mixing the next track."""
        if self._skip_requested.is_set():
            self._transition(RadioState.GENERATING)
            return

        sr_ch = self.buffer.sample_rate * self.buffer.channels
        dur = self._expected_track_duration or (
            self.current_track.duration_seconds if self.current_track else 10.0
        )
        expected_track_samples = max(self.buffer.channels, int(round(dur * sr_ch)))
        cap_half = max(self.buffer.channels, self.buffer.capacity // 2)
        trigger_samples = min(expected_track_samples, cap_half)
        trigger_samples -= trigger_samples % self.buffer.channels
        trigger_samples = max(self.buffer.channels, trigger_samples)

        if self.buffer.available_write() >= trigger_samples:
            self._transition(RadioState.GENERATING)

    def _handle_interstitial(self):
        """Generate DJ voiceover in memory (mixed over bed during FUSION)."""
        print("[Scheduler] Generating DJ interstitial...")
        listener_ctx = self._pending_shoutout
        self._pending_shoutout = None
        precomputed_script = self._consume_pregenerated_script(
            self.next_track,
            listener_ctx,
        )
        director_ctx = self._build_director_context(
            self.current_track,
            self.next_track,
            listener_context=listener_ctx,
        )
        dj = self._invoke_dj_generator(
            self.current_track,
            self.next_track,
            listener_context=listener_ctx,
            director_context=director_ctx,
            precomputed_script=precomputed_script,
        )
        self._pending_dj = dj
        self.last_dj_script = dj
        print(f"[Scheduler] DJ spoke: '{dj.text[:60]}...'")
        self._transition(RadioState.FUSION)

    def _handle_fusion(self):
        """Mix Track A tail + optional DJ + Track B intro, write Track B body, update state."""
        if self.next_track is None:
            self._transition(RadioState.PLAYING)
            return

        print(f"[Scheduler] Mixing transition ({self.transition_mode}) for '{self.next_track.title}'...")
        self.mix_and_commit_next_track(self.next_track, dj_script=self._pending_dj)
        self._transition(RadioState.PLAYING)

    def _handle_emergency(self):
        """Buffer critically low. Inject short fallback silence and recover."""
        print("[Scheduler] EMERGENCY: Buffer critically low!")
        fallback = np.zeros(
            min(self.buffer.capacity // 4, 2 * self.buffer.sample_rate * self.buffer.channels),
            dtype=DTYPE,
        )
        rem = len(fallback) % self.buffer.channels
        if rem != 0:
            fallback = fallback[: len(fallback) - rem]
        if len(fallback) > 0:
            self.buffer.write(fallback, block=False)
        self._transition(RadioState.GENERATING)

    @property
    def is_healthy(self) -> bool:
        health = self.buffer.health()
        if self.state == RadioState.GENERATING:
            return health.fill_seconds > min(5.0, self.min_buffer_seconds * 0.5)
        return health.is_healthy and self.state != RadioState.EMERGENCY


# --- Self-test / mock ---
if __name__ == "__main__":
    print("Scheduler self-test with mock generators")

    from pipeline.broadcast import BroadcastStream

    buf = AudioBuffer(seconds=30, min_buffer_seconds=10.0)
    stream = BroadcastStream(buf)

    def mock_music_gen() -> Track:
        n_frames = 3 * SAMPLE_RATE
        t = np.linspace(0, 3, n_frames, endpoint=False, dtype=DTYPE)
        mono = np.sin(2 * np.pi * 440 * t).astype(DTYPE) * 0.1
        samples = np.repeat(mono[:, None], CHANNELS, axis=1).ravel()
        return Track(title="Mock Song", audio_samples=samples, duration_seconds=3.0)

    def mock_dj_gen(current, next_track) -> DJScript:
        n_frames = 1 * SAMPLE_RATE
        t = np.linspace(0, 1, n_frames, endpoint=False, dtype=DTYPE)
        mono = np.sin(2 * np.pi * 880 * t).astype(DTYPE) * 0.05
        samples = np.repeat(mono[:, None], CHANNELS, axis=1).ravel()
        return DJScript(text="That was amazing, here's the next one.", audio_samples=samples, duration_seconds=1.0)

    scheduler = RadioScheduler(
        buffer=buf,
        music_generator=mock_music_gen,
        dj_generator=mock_dj_gen,
        interstitial_interval_tracks=2,
        min_buffer_seconds=10.0,
    )

    stream.start()
    scheduler.start(threaded=True)
    time.sleep(10)
    scheduler.stop()
    stream.stop()
    print(f"State history: {[s.value for _, s in scheduler.state_changes]}")
