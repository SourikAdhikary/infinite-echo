"""
broadcast.py
Continuous audio broadcast output with ring buffer management.

This is the HEART of Infinite Echo. It must never drop audio.

Design:
    - Thread-safe ring buffer at native 48kHz stereo float32
    - Blocking backpressure via threading.Condition with epoch-based abort on skip/stop
    - sounddevice OutputStream with small callback (256 frames)
    - Monotonic deadline pacing in SimulatedBroadcastStream
    - Buffer health monitoring (fill level, underrun count, min_buffer_seconds)
    - Playhead segment tracking & non-blocking read taps

Dependencies:
    - sounddevice
    - numpy
"""

from collections import deque
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

import numpy as np

# Audio constants (canonical across the entire Infinite Echo pipeline)
SAMPLE_RATE: int = 48000
BLOCK_SIZE: int = 256
CHANNELS: int = 2
DTYPE = np.float32
BYTES_PER_SAMPLE: int = 4

# Buffer sizing: 120 seconds of stereo float32 (~46MB at 48kHz)
DEFAULT_BUFFER_SECONDS: int = 120


@dataclass
class BufferHealth:
    """Snapshot of ring buffer health."""
    fill_seconds: float
    fill_percent: float
    total_underruns: int
    is_healthy: bool


class AudioBuffer:
    """
    Thread-safe circular buffer for stereo-aligned audio samples.

    Supports:
        - Producer: scheduler thread writes tracks/segments with blocking backpressure
        - Consumer: sounddevice/simulated callback reads in small stereo-aligned blocks
        - Playhead segment tracking: tracks which Track is at the read pointer
        - Read taps: optional non-blocking callbacks invoked outside the buffer lock
    """

    def __init__(
        self,
        seconds: int = DEFAULT_BUFFER_SECONDS,
        sample_rate: int = SAMPLE_RATE,
        channels: int = CHANNELS,
        min_buffer_seconds: float = 30.0,
    ):
        self.sample_rate = int(sample_rate)
        self.channels = int(channels)
        self.min_buffer_seconds = float(min_buffer_seconds)
        self.capacity = int(round(seconds * self.sample_rate)) * self.channels
        self._buf = np.zeros(self.capacity, dtype=DTYPE)
        self._write_idx = 0
        self._read_idx = 0
        self._size = 0
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._closed = False
        self._write_epoch = 0
        self.underruns = 0
        self._taps: list[Callable[[np.ndarray], None]] = []
        self._segments: deque[list[Any]] = deque()

    @property
    def write_epoch(self) -> int:
        with self._lock:
            return self._write_epoch

    def add_tap(self, callback: Callable[[np.ndarray], None]) -> None:
        """Register a read tap listener called with a copy of each read slice."""
        with self._lock:
            if callback not in self._taps:
                self._taps.append(callback)

    def remove_tap(self, callback: Callable[[np.ndarray], None]) -> None:
        """Unregister a read tap listener."""
        with self._lock:
            if callback in self._taps:
                self._taps.remove(callback)

    def _append_segment_locked(self, track: Any, sample_count: int) -> None:
        """Append or coalesce a playhead segment (self._lock must be held)."""
        if track is None or sample_count <= 0:
            return
        if self._segments and self._same_track(self._segments[-1][0], track):
            self._segments[-1][1] += int(sample_count)
        else:
            self._segments.append([track, int(sample_count)])

    def record_segment(
        self,
        track: Any,
        sample_count: int,
        expected_epoch: Optional[int] = None,
    ) -> bool:
        """Associate a written span of samples with a Track for playhead tracking."""
        if track is None or sample_count <= 0:
            return False
        with self._lock:
            if expected_epoch is not None and expected_epoch != self._write_epoch:
                return False
            self._append_segment_locked(track, int(sample_count))
            return True

    @staticmethod
    def _same_track(a: Any, b: Any) -> bool:
        if a is b:
            return True
        id_a = getattr(a, "track_id", None)
        id_b = getattr(b, "track_id", None)
        return id_a is not None and id_b is not None and id_a == id_b

    def _advance_playhead(self, consumed: int) -> None:
        """Decrement buffered segment counters as samples are read (lock held)."""
        while consumed > 0 and self._segments:
            seg = self._segments[0]
            if seg[1] <= consumed:
                consumed -= seg[1]
                self._segments.popleft()
            else:
                seg[1] -= consumed
                consumed = 0

    def _trim_segments_to(self, keep_samples: int) -> None:
        """Trim playhead segments to at most keep_samples remaining (lock held)."""
        rem = max(0, int(keep_samples))
        trimmed: deque[list[Any]] = deque()
        for track, count in self._segments:
            if rem <= 0:
                break
            take = min(count, rem)
            if take > 0:
                trimmed.append([track, take])
                rem -= take
        self._segments = trimmed

    def get_playhead_state(self) -> tuple[Optional[Any], Optional[Any]]:
        """Return (now_playing, up_next) aligned to the current read pointer."""
        with self._lock:
            if not self._segments:
                return None, None
            now_playing = self._segments[0][0]
            up_next = None
            for seg_track, _ in self._segments:
                if not self._same_track(seg_track, now_playing):
                    up_next = seg_track
                    break
            return now_playing, up_next

    def write(
        self,
        samples: np.ndarray,
        block: bool = True,
        timeout: Optional[float] = None,
        write_epoch: Optional[int] = None,
        track: Optional[Any] = None,
    ) -> int:
        """
        Write stereo-aligned audio samples to the buffer.

        Blocks with backpressure when the buffer is full unless block=False,
        timeout expires, close() is called, or write_epoch is invalidated.
        When track is provided, updates playhead segments atomically under the
        same lock as each chunk is written.
        Returns number of samples actually written.
        """
        arr = np.asarray(samples, dtype=DTYPE)
        if arr.ndim != 1:
            raise ValueError(f"AudioBuffer.write expects 1D interleaved array, got ndim={arr.ndim}")
        if len(arr) % self.channels != 0:
            raise ValueError(
                f"AudioBuffer.write expects sample count divisible by {self.channels}, got {len(arr)}"
            )

        total = len(arr)
        if total == 0:
            return 0

        deadline = None if timeout is None else time.perf_counter() + timeout
        written = 0

        with self._cond:
            while written < total:
                if (write_epoch is not None and write_epoch != self._write_epoch) or self._closed:
                    break

                space = self.capacity - self._size
                if space == 0:
                    if not block:
                        break
                    rem_wait = None if deadline is None else max(0.0, deadline - time.perf_counter())
                    if rem_wait is not None and rem_wait <= 0.0:
                        break
                    self._cond.wait(timeout=rem_wait)
                    continue

                chunk = min(total - written, space)
                end = self._write_idx + chunk
                if end <= self.capacity:
                    self._buf[self._write_idx:end] = arr[written:written + chunk]
                else:
                    first = self.capacity - self._write_idx
                    self._buf[self._write_idx:] = arr[written:written + first]
                    self._buf[:end - self.capacity] = arr[written + first:written + chunk]

                self._write_idx = (self._write_idx + chunk) % self.capacity
                self._size += chunk
                if track is not None:
                    self._append_segment_locked(track, chunk)
                written += chunk
                self._cond.notify_all()

        return written

    def read(self, n: int) -> np.ndarray:
        """
        Read n stereo-aligned samples from the buffer.
        If insufficient data, returns what is available + zeros for rest.
        """
        if n < 0 or n % self.channels != 0:
            raise ValueError(
                f"AudioBuffer.read expects non-negative sample count divisible by {self.channels}, got {n}"
            )
        if n == 0:
            return np.zeros(0, dtype=DTYPE)

        taps: Optional[list[Callable[[np.ndarray], None]]] = None
        with self._cond:
            avail = self._size
            if avail < n:
                self.underruns += 1

            to_read = min(n, avail)
            result = np.zeros(n, dtype=DTYPE)
            if to_read > 0:
                end = self._read_idx + to_read
                if end <= self.capacity:
                    result[:to_read] = self._buf[self._read_idx:end]
                else:
                    first = self.capacity - self._read_idx
                    result[:first] = self._buf[self._read_idx:]
                    result[first:to_read] = self._buf[:end - self.capacity]

                self._read_idx = (self._read_idx + to_read) % self.capacity
                self._size -= to_read
                self._advance_playhead(to_read)
                self._cond.notify_all()

            if self._taps:
                taps = list(self._taps)

        if taps:
            tap_slice = result.copy()
            for tap in taps:
                try:
                    tap(tap_slice)
                except Exception:
                    pass

        return result

    def available_read(self) -> int:
        """Samples available to read."""
        with self._lock:
            return self._size

    def available_write(self) -> int:
        """Space available to write."""
        with self._lock:
            return self.capacity - self._size

    def peek_waveform_samples(self, num_samples: int = 4096) -> np.ndarray:
        """Read-only peek of up to num_samples from the current read pointer."""
        n = max(0, int(num_samples))
        n -= n % self.channels
        if n == 0:
            return np.zeros(0, dtype=DTYPE)
        with self._lock:
            to_peek = min(n, self._size)
            to_peek -= to_peek % self.channels
            if to_peek <= 0:
                return np.zeros(0, dtype=DTYPE)
            end = self._read_idx + to_peek
            if end <= self.capacity:
                return self._buf[self._read_idx:end].copy()
            first = self.capacity - self._read_idx
            out = np.empty(to_peek, dtype=DTYPE)
            out[:first] = self._buf[self._read_idx:]
            out[first:] = self._buf[:end - self.capacity]
            return out

    def health(self) -> BufferHealth:
        """Current buffer health snapshot."""
        with self._lock:
            avail = self._size
            fill_seconds = avail / (self.sample_rate * self.channels)
            fill_percent = (avail / self.capacity) * 100.0 if self.capacity > 0 else 0.0
            return BufferHealth(
                fill_seconds=fill_seconds,
                fill_percent=fill_percent,
                total_underruns=self.underruns,
                is_healthy=fill_seconds >= self.min_buffer_seconds,
            )

    def abort_writes(self) -> int:
        """Invalidate current write epoch and wake any blocked writers."""
        with self._cond:
            self._write_epoch += 1
            self._cond.notify_all()
            return self._write_epoch

    def truncate_unread_with_fade(self, fade_seconds: float = 0.05) -> int:
        """
        Keep a short fade-out tail from unread audio, discard the rest,
        trim pending playhead segments, and abort blocked writes.
        Returns number of discarded samples.
        """
        with self._cond:
            self._write_epoch += 1
            fade_frames = max(0, int(round(fade_seconds * self.sample_rate)))
            keep = min(self._size, fade_frames * self.channels)
            discarded = self._size - keep

            if keep > 0:
                n_frames = keep // self.channels
                fade = np.linspace(1.0, 0.0, n_frames, dtype=DTYPE)
                fade_interleaved = np.repeat(fade, self.channels)
                end = self._read_idx + keep
                if end <= self.capacity:
                    self._buf[self._read_idx:end] *= fade_interleaved
                else:
                    first = self.capacity - self._read_idx
                    self._buf[self._read_idx:] *= fade_interleaved[:first]
                    self._buf[:end - self.capacity] *= fade_interleaved[first:]

            self._write_idx = (self._read_idx + keep) % self.capacity
            self._size = keep
            self._trim_segments_to(keep)
            self._cond.notify_all()
            return discarded

    def close(self) -> None:
        """Mark buffer closed and wake all blocked writers."""
        with self._cond:
            self._closed = True
            self._write_epoch += 1
            self._cond.notify_all()

    def clear(self) -> None:
        """Reset buffer (use with caution -- causes gap)."""
        with self._cond:
            self._write_idx = 0
            self._read_idx = 0
            self._size = 0
            self.underruns = 0
            self._segments.clear()
            self._write_epoch += 1
            self._cond.notify_all()


class BroadcastStream:
    """
    sounddevice OutputStream wrapper that feeds from an AudioBuffer.
    """

    def __init__(self, buffer: AudioBuffer):
        self.buffer = buffer
        self._stream = None

    def start(self):
        import sounddevice as sd

        def callback(outdata, frames, time_info, status):
            if status:
                print(f"[Broadcast] Audio status: {status}")
            n = frames * self.buffer.channels
            samples = self.buffer.read(n)
            outdata[:, 0] = samples[0::2]  # left
            outdata[:, 1] = samples[1::2]  # right

        self._stream = sd.OutputStream(
            samplerate=self.buffer.sample_rate,
            blocksize=BLOCK_SIZE,
            channels=self.buffer.channels,
            dtype=DTYPE,
            callback=callback,
        )
        self._stream.start()
        print(
            f"[Broadcast] Stream started: {self.buffer.sample_rate}Hz, "
            f"{BLOCK_SIZE} frames, {self.buffer.channels}ch"
        )

    def stop(self):
        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None
            print("[Broadcast] Stream stopped")


class SimulatedBroadcastStream:
    """
    Headless output stream that drains AudioBuffer at real-time speed.

    Useful for CI, logging runs, and environments without a PortAudio output
    device. It exercises scheduler/buffer behavior without playing sound.
    """

    def __init__(self, buffer: AudioBuffer):
        self.buffer = buffer
        self._running = False
        self._thread: Optional[threading.Thread] = None

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._drain_loop, daemon=True)
        self._thread.start()
        print(
            f"[Broadcast] Simulated stream started: {self.buffer.sample_rate}Hz, "
            f"{BLOCK_SIZE} frames, {self.buffer.channels}ch"
        )

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)
        print("[Broadcast] Simulated stream stopped")

    def _drain_loop(self):
        samples_per_block = BLOCK_SIZE * self.buffer.channels
        block_seconds = BLOCK_SIZE / self.buffer.sample_rate
        next_tick = time.perf_counter()
        while self._running:
            self.buffer.read(samples_per_block)
            next_tick += block_seconds
            now = time.perf_counter()
            if now - next_tick > 1.0:
                next_tick = now  # clamp after pause/debugger stall
            sleep_s = next_tick - now
            if sleep_s > 0:
                time.sleep(sleep_s)


# --- Self-test ---
if __name__ == "__main__":
    print("Broadcast module self-test")
    buf = AudioBuffer(seconds=10)
    stream = BroadcastStream(buf)

    # Pre-fill with 5 seconds of stereo sine wave
    n_frames = 5 * SAMPLE_RATE
    t = np.linspace(0, 5, n_frames, endpoint=False, dtype=DTYPE)
    mono = np.sin(2 * np.pi * 440 * t).astype(DTYPE) * 0.1
    sine = np.repeat(mono[:, None], CHANNELS, axis=1).ravel()
    buf.write(sine)
    print(f"Pre-filled: {buf.health().fill_seconds:.1f}s")

    stream.start()
    time.sleep(3)
    stream.stop()
    print(f"Final health: {buf.health()}")
