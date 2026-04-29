"""
scheduler.py
Radio station state machine and track scheduler with look-ahead generation.

Manages the lifecycle of the broadcast:
    STATE_GENERATING   -> Pull pre-generated track from queue (was ~22s, now ~0s)
    STATE_PLAYING      -> Track is playing from buffer
    STATE_INTERSTITIAL -> DJ voiceover / ad / station ID
    STATE_FUSION       -> Latent morph transition between tracks
    STATE_EMERGENCY    -> Buffer critically low, play fallback tone

The scheduler runs in its own thread and coordinates:
    - MusicGenerator (ACE-Step 1.5 pipeline)
    - DJInterstitial (Qwen3-4B + Kokoro TTS)
    - FusionEngine (latent morph via ACE-Step VAE)
    - AudioBuffer (broadcast output)

Look-ahead architecture:
    A background generation worker continuously fills a queue with pre-generated
    tracks. The main scheduler loop dequeues them instantly instead of blocking
    on generation. This hides the ~22s generation latency inside playback time.
"""

import enum
import queue
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline.broadcast import AudioBuffer, BufferHealth


class RadioState(enum.Enum):
    GENERATING = "generating"
    PLAYING = "playing"
    INTERSTITIAL = "interstitial"
    FUSION = "fusion"
    EMERGENCY = "emergency"
    IDLE = "idle"


@dataclass
class Track:
    """A generated track with metadata."""
    title: str
    audio_samples: np.ndarray
    duration_seconds: float
    latent_embeddings: Optional[np.ndarray] = None  # for fusion
    lyrics: Optional[str] = None
    mood: Optional[str] = None


@dataclass
class DJScript:
    """A synthesized DJ voiceover."""
    text: str
    audio_samples: np.ndarray
    duration_seconds: float


class RadioScheduler:
    """
    Central scheduler for Infinite Echo with look-ahead generation.

    A background worker thread continuously generates tracks and places them
    in a bounded queue (maxsize=2). The main state machine loop dequeues
    tracks instantly, eliminating generation latency from the broadcast path.
    """

    def __init__(
        self,
        buffer: AudioBuffer,
        music_generator: Callable[..., Track],
        dj_generator: Callable[[Track, Optional[Track]], DJScript],
        fusion_engine: Optional[Callable[[Track, Track], np.ndarray]] = None,
        interstitial_interval_tracks: int = 1,  # DJ break every N tracks
        min_buffer_seconds: float = 60.0,
    ):
        self.buffer = buffer
        self.music_generator = music_generator
        self.dj_generator = dj_generator
        self.fusion_engine = fusion_engine
        self.interstitial_interval = interstitial_interval_tracks
        self.min_buffer_seconds = min_buffer_seconds

        self.state = RadioState.IDLE
        self._running = False
        self._thread: Optional[threading.Thread] = None

        # Look-ahead generation pipeline
        self._gen_queue: queue.Queue[Track] = queue.Queue(maxsize=2)
        self._gen_thread: Optional[threading.Thread] = None
        self._gen_running = False
        self._look_ahead_enabled = False
        self._gen_inflight = False
        self._gen_failures = 0
        self._last_wait_log = 0.0

        # Track history
        self.track_count = 0
        self.current_track: Optional[Track] = None
        self.next_track: Optional[Track] = None
        self.last_track: Optional[Track] = None

        # Metrics
        self.state_changes: list[tuple[float, RadioState]] = []

    def start(self, threaded: bool = False, look_ahead: bool = False):
        """Begin the scheduler loop.

        Args:
            threaded: Run scheduler in a background thread.
            look_ahead: Start a background generation worker (NOT RECOMMENDED:
                        MLX streams are thread-local and PyTorch fallback
                        on worker threads is 12x slower than MLX main-thread).
        """
        self._running = True
        self._look_ahead_enabled = look_ahead
        if look_ahead:
            print("[Scheduler] WARNING: look_ahead=True is fragile on MLX (see log for details).")
            self._start_generation_worker()
        # If we already have a current track, skip idle and go straight to playing
        if self.current_track is not None and self.buffer.health().fill_seconds > 0:
            self.state = RadioState.PLAYING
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
        # MLX streams are thread-local; each thread needs its own GPU stream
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

            try:
                self._gen_inflight = True
                track = self.music_generator()
                self._gen_inflight = False

                while self._gen_running:
                    try:
                        self._gen_queue.put(track, timeout=0.5)
                        print(
                            "[Scheduler] Look-ahead queued "
                            f"'{track.title}' ({self._gen_queue.qsize()}/{self._gen_queue.maxsize})"
                        )
                        break
                    except queue.Full:
                        continue
            except Exception as e:
                self._gen_inflight = False
                self._gen_failures += 1
                print(f"[Scheduler] Generation worker error: {e}")
                time.sleep(0.5)

    def run(self):
        """Run the scheduler loop synchronously in the current thread."""
        self._run_loop()

    def _run_loop(self):
        """Main scheduler loop -- can run in main thread or worker thread."""
        # Initialize MLX GPU stream for this thread if needed
        try:
            import mlx.core as mx
            mx.set_default_stream(mx.new_stream(mx.gpu))
            print("[Scheduler] MLX GPU stream initialized for scheduler thread")
        except Exception:
            pass

        while self._running:
            health = self.buffer.health()

            # Emergency: buffer critically low
            if health.fill_seconds < 10:
                self._transition(RadioState.EMERGENCY)
                self._handle_emergency()
                time.sleep(0.5)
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

            time.sleep(0.5)

    def stop(self):
        """Stop the scheduler and generation worker."""
        self._running = False
        self._gen_running = False
        if self._thread:
            self._thread.join(timeout=5.0)
        if self._gen_thread:
            if self._gen_inflight:
                print("[Scheduler] Waiting for generation worker to finish current track...")
                self._gen_thread.join()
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

    def _handle_generating(self):
        """Pull a pre-generated track from the queue (or fall back to sync)."""
        print("[Scheduler] Getting next track...")
        try:
            # Fast path: dequeue pre-generated track (~0s)
            track = self._gen_queue.get_nowait()
            source = "queue"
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
                return

            if self._look_ahead_enabled and self._gen_failures >= 3:
                self._gen_running = False
                self._look_ahead_enabled = False
                print("[Scheduler] Look-ahead disabled after repeated generation worker failures")

            # Fallback: generate synchronously if worker fell behind (~22s)
            reason = "worker unavailable" if self._look_ahead_enabled else "look-ahead disabled"
            print(f"[Scheduler] Queue empty, generating synchronously ({reason})...")
            track = self.music_generator()
            source = "sync"
        self.next_track = track
        self.buffer.write(track.audio_samples)
        self.track_count += 1
        print(f"[Scheduler] Got '{track.title}' ({track.duration_seconds:.1f}s) from {source}")
        self._transition(RadioState.PLAYING)

    def _handle_playing(self, health: BufferHealth):
        """While track plays, decide if we need DJ break or next track."""
        # Simple heuristic: if buffer has room for another track, continue cycle
        if self.next_track and self.buffer.available_write() > self.next_track.duration_seconds * 44100 * 2:
            # Check if DJ interstitial is due
            if self.track_count % self.interstitial_interval == 0:
                self._transition(RadioState.INTERSTITIAL)
            else:
                self._transition(RadioState.GENERATING)
        # Otherwise just keep playing, the callback drains the buffer

    def _handle_interstitial(self):
        """Generate DJ voiceover and push to buffer."""
        print("[Scheduler] Generating DJ interstitial...")
        dj = self.dj_generator(self.current_track, self.next_track)
        self.buffer.write(dj.audio_samples)
        print(f"[Scheduler] DJ spoke: '{dj.text[:60]}...'")
        self._transition(RadioState.FUSION)

    def _handle_fusion(self):
        """Compute latent morph and push transition audio."""
        if self.fusion_engine and self.last_track and self.next_track:
            print("[Scheduler] Computing fusion transition...")
            transition = self.fusion_engine(self.last_track, self.next_track)
            self.buffer.write(transition)
            print(f"[Scheduler] Fusion transition: {len(transition)/44100/2:.1f}s")
        self.last_track = self.current_track
        self.current_track = self.next_track
        self._transition(RadioState.GENERATING)

    def _handle_emergency(self):
        """Buffer critically low. Play fallback tone or silence."""
        print("[Scheduler] EMERGENCY: Buffer critically low!")
        fallback = np.zeros(44100 * 5 * 2, dtype=np.float32)  # 5s silence
        self.buffer.write(fallback)
        # Force generation
        self._transition(RadioState.GENERATING)

    @property
    def is_healthy(self) -> bool:
        health = self.buffer.health()
        # During GENERATING, buffer < min is expected; only flag if critically low
        if self.state == RadioState.GENERATING:
            return health.fill_seconds > 5.0
        return health.is_healthy and self.state != RadioState.EMERGENCY


# --- Self-test / mock ---
if __name__ == "__main__":
    print("Scheduler self-test with mock generators")

    from pipeline.broadcast import AudioBuffer, BroadcastStream

    buf = AudioBuffer(seconds=30)
    stream = BroadcastStream(buf)

    def mock_music_gen() -> Track:
        t = np.linspace(0, 3, 3 * 44100 * 2)
        samples = np.sin(2 * np.pi * 440 * t).astype(np.float32) * 0.1
        return Track(title="Mock Song", audio_samples=samples, duration_seconds=3.0)

    def mock_dj_gen(current, next_track) -> DJScript:
        t = np.linspace(0, 1, 1 * 44100 * 2)
        samples = np.sin(2 * np.pi * 880 * t).astype(np.float32) * 0.05
        return DJScript(text="That was amazing, here's the next one.", audio_samples=samples, duration_seconds=1.0)

    scheduler = RadioScheduler(
        buffer=buf,
        music_generator=mock_music_gen,
        dj_generator=mock_dj_gen,
        interstitial_interval_tracks=2,
    )

    stream.start()
    scheduler.start(threaded=True)
    time.sleep(10)
    scheduler.stop()
    stream.stop()
    print(f"State history: {[s.value for _, s in scheduler.state_changes]}")
