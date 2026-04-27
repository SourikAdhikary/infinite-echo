"""
broadcast.py
Continuous audio broadcast output with ring buffer management.

This is the HEART of Infinite Echo. It must never drop audio.

Design:
    - Large thread-safe ring buffer (5-10 minutes of audio)
    - sounddevice OutputStream with small callback (256 frames)
    - Buffer health monitoring (fill level, underrun count)
    - Separate scheduler thread decides what audio goes into the buffer

Dependencies:
    - sounddevice
    - numpy
"""

import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np

# Audio constants
SAMPLE_RATE = 44100
BLOCK_SIZE = 256
CHANNELS = 2
DTYPE = np.float32
BYTES_PER_SAMPLE = 4

# Buffer sizing: 120 seconds of stereo float32
# This is deliberately small (~42MB) because LeVo base-new consumes ~10GB.
# We minimize buffer size to preserve the 16GB total budget.
DEFAULT_BUFFER_SECONDS = 120


@dataclass
class BufferHealth:
    """Snapshot of ring buffer health."""
    fill_seconds: float
    fill_percent: float
    total_underruns: int
    is_healthy: bool


class AudioBuffer:
    """
    Thread-safe circular buffer for audio samples.

    Supports:
        - Producer: scheduler thread writes tracks/segments
        - Consumer: sounddevice callback reads in small blocks
        - Peeking: other threads can check fill level without locking
    """

    def __init__(self, seconds: int = DEFAULT_BUFFER_SECONDS):
        self.sample_rate = SAMPLE_RATE
        self.channels = CHANNELS
        self.capacity = seconds * SAMPLE_RATE * CHANNELS
        self._buf = np.zeros(self.capacity, dtype=DTYPE)
        self._write_idx = 0
        self._read_idx = 0
        self._lock = threading.Lock()
        self.underruns = 0

    def write(self, samples: np.ndarray) -> int:
        """
        Write audio samples to the buffer.
        Returns number of samples actually written.
        """
        with self._lock:
            n = len(samples)
            if n > self.available_write():
                n = self.available_write()

            end = self._write_idx + n
            if end <= self.capacity:
                self._buf[self._write_idx:end] = samples[:n]
            else:
                first = self.capacity - self._write_idx
                self._buf[self._write_idx:] = samples[:first]
                self._buf[:end - self.capacity] = samples[first:n]
            self._write_idx = (self._write_idx + n) % self.capacity
            return n

    def read(self, n: int) -> np.ndarray:
        """
        Read n samples from the buffer.
        If insufficient data, returns what is available + zeros for rest.
        """
        with self._lock:
            avail = self.available_read()
            if avail < n:
                self.underruns += 1

            to_read = min(n, avail)
            result = np.zeros(n, dtype=DTYPE)
            if to_read == 0:
                return result

            end = self._read_idx + to_read
            if end <= self.capacity:
                result[:to_read] = self._buf[self._read_idx:end]
            else:
                first = self.capacity - self._read_idx
                result[:first] = self._buf[self._read_idx:]
                result[first:to_read] = self._buf[:end - self.capacity]
            self._read_idx = (self._read_idx + to_read) % self.capacity
            return result

    def available_read(self) -> int:
        """Samples available to read."""
        if self._write_idx >= self._read_idx:
            return self._write_idx - self._read_idx
        return self.capacity - self._read_idx + self._write_idx

    def available_write(self) -> int:
        """Space available to write."""
        return self.capacity - self.available_read() - 1

    def health(self) -> BufferHealth:
        """Current buffer health snapshot."""
        avail = self.available_read()
        fill_seconds = avail / (self.sample_rate * self.channels)
        fill_percent = (avail / self.capacity) * 100
        return BufferHealth(
            fill_seconds=fill_seconds,
            fill_percent=fill_percent,
            total_underruns=self.underruns,
            is_healthy=fill_seconds > 30,  # minimum 30s buffer
        )

    def clear(self):
        """Reset buffer (use with caution -- causes gap)."""
        with self._lock:
            self._write_idx = 0
            self._read_idx = 0
            self.underruns = 0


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
            n = frames * CHANNELS
            samples = self.buffer.read(n)
            outdata[:, 0] = samples[0::2]  # left
            outdata[:, 1] = samples[1::2]  # right

        self._stream = sd.OutputStream(
            samplerate=SAMPLE_RATE,
            blocksize=BLOCK_SIZE,
            channels=CHANNELS,
            dtype=DTYPE,
            callback=callback,
        )
        self._stream.start()
        print(f"[Broadcast] Stream started: {SAMPLE_RATE}Hz, {BLOCK_SIZE} frames, {CHANNELS}ch")

    def stop(self):
        if self._stream:
            self._stream.stop()
            self._stream.close()
            print("[Broadcast] Stream stopped")


# --- Self-test ---
if __name__ == "__main__":
    print("Broadcast module self-test")
    buf = AudioBuffer(seconds=10)
    stream = BroadcastStream(buf)

    # Pre-fill with 5 seconds of sine wave
    t = np.linspace(0, 5, 5 * SAMPLE_RATE * CHANNELS)
    sine = np.sin(2 * np.pi * 440 * t).astype(DTYPE) * 0.1
    buf.write(sine)
    print(f"Pre-filled: {buf.health().fill_seconds:.1f}s")

    stream.start()
    time.sleep(3)
    stream.stop()
    print(f"Final health: {buf.health()}")
