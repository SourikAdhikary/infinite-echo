"""Regression tests for R1-R4 concurrency, state machine, SHM, and streaming edge cases."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import threading
import time

import numpy as np
import psutil
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipeline.broadcast import AudioBuffer, BLOCK_SIZE, CHANNELS, DTYPE, SAMPLE_RATE, SimulatedBroadcastStream
from pipeline.fusion_engine import FusionEngine
from pipeline.scheduler import DJScript, RadioScheduler, Track
from pipeline.stream_sink import StreamBroadcastHub, StreamServerRunner


def test_audiobuffer_wraparound_truncate_concurrent_no_lr_swap():
    """Concurrent wrap-around writes + reads + truncate_unread_with_fade preserve L/R and epoch safety."""
    buf = AudioBuffer(seconds=1, sample_rate=SAMPLE_RATE, channels=CHANNELS, min_buffer_seconds=0.3)
    errors: list[str] = []
    stop = threading.Event()
    aborted_writes = 0

    def producer():
        nonlocal aborted_writes
        idx = 1
        while not stop.is_set():
            n_frames = int(1.6 * SAMPLE_RATE)
            val = float((idx % 40) + 1) / 80.0
            arr = np.empty(n_frames * CHANNELS, dtype=DTYPE)
            arr[0::2] = val
            arr[1::2] = -val
            epoch = buf.write_epoch
            written = buf.write(arr, block=True, write_epoch=epoch)
            if written % CHANNELS != 0:
                errors.append(f"Odd write count: {written}")
            if written < len(arr):
                aborted_writes += 1
            idx += 1

    def consumer():
        while not stop.is_set():
            for n in (512, 1026, 2048):
                out = buf.read(n)
                if len(out) % CHANNELS != 0:
                    errors.append(f"Odd read len: {len(out)}")
                left = out[0::2]
                right = out[1::2]
                if np.any(left < -1e-6) or np.any(right > 1e-6):
                    errors.append(f"L/R swap detected: minL={left.min()}, maxR={right.max()}")
                nz = (np.abs(left) > 1e-5) | (np.abs(right) > 1e-5)
                if np.any(nz) and np.max(np.abs(left[nz] + right[nz])) > 1e-5:
                    errors.append("L != -R mismatch")
            time.sleep(0.001)

    def truncator():
        while not stop.is_set():
            time.sleep(0.025)
            discarded = buf.truncate_unread_with_fade(0.02)
            if discarded % CHANNELS != 0:
                errors.append(f"Odd discarded count: {discarded}")
            ar = buf.available_read()
            aw = buf.available_write()
            h = buf.health()
            if ar % CHANNELS != 0 or aw % CHANNELS != 0 or not (0.0 <= h.fill_percent <= 100.0):
                errors.append(
                    f"Alignment/health invariant violated: ar={ar}, aw={aw}, fill={h.fill_percent}"
                )
            with buf._lock:
                if buf._size % CHANNELS != 0 or buf._size + (buf.capacity - buf._size) != buf.capacity:
                    errors.append(f"Atomic capacity invariant violated: size={buf._size}, cap={buf.capacity}")

    tp = threading.Thread(target=producer, daemon=True)
    tc = threading.Thread(target=consumer, daemon=True)
    tt = threading.Thread(target=truncator, daemon=True)
    tp.start()
    tc.start()
    tt.start()
    time.sleep(1.0)
    stop.set()
    buf.close()
    tp.join(timeout=2.0)
    tc.join(timeout=2.0)
    tt.join(timeout=2.0)

    assert not tp.is_alive()
    assert not errors, f"Concurrency errors: {errors}"
    assert aborted_writes > 0


def test_skip_during_blocked_write_does_not_corrupt_buffer_segments():
    """
    Regression test for R1 phantom playhead segment corruption:
    If request_skip() truncates the buffer while mix_and_commit_next_track() is blocked
    inside buffer.write(), the partially written (now discarded) samples of the skipped
    track must NOT be recorded in AudioBuffer._segments.
    """
    buf = AudioBuffer(seconds=3, sample_rate=SAMPLE_RATE, channels=CHANNELS, min_buffer_seconds=1.0)
    t1 = Track(title="Track A", audio_samples=np.full(int(2.5 * SAMPLE_RATE) * CHANNELS, 0.2, dtype=DTYPE), duration_seconds=2.5)
    t2 = Track(title="Track B (Skipped)", audio_samples=np.full(int(6.0 * SAMPLE_RATE) * CHANNELS, 0.3, dtype=DTYPE), duration_seconds=6.0)
    t3 = Track(title="Track C", audio_samples=np.full(int(2.0 * SAMPLE_RATE) * CHANNELS, 0.4, dtype=DTYPE), duration_seconds=2.0)

    scheduler = RadioScheduler(
        buffer=buf,
        music_generator=lambda: t3,
        dj_generator=lambda c, n: DJScript("hi", np.zeros(0, dtype=DTYPE), 0.0),
        fusion_obj=FusionEngine(),
        fusion_duration=0.5,
        min_buffer_seconds=1.0,
    )
    scheduler.commit_initial_track(t1)

    th = threading.Thread(target=lambda: scheduler.mix_and_commit_next_track(t2), daemon=True)
    th.start()

    deadline = time.perf_counter() + 2.0
    while buf.available_write() > 0 and time.perf_counter() < deadline:
        time.sleep(0.005)
    assert buf.available_write() == 0

    scheduler.request_skip()
    th.join(timeout=2.0)
    assert not th.is_alive()

    buf_size = buf.available_read()
    with buf._lock:
        segs = [(getattr(tr, "title", None), cnt) for tr, cnt in buf._segments]
    seg_total = sum(cnt for _, cnt in segs)

    assert seg_total == buf_size, (
        f"AudioBuffer._segments ({seg_total}, {segs}) desynchronized from buffer size ({buf_size}) after skip"
    )
    assert all(title != "Track B (Skipped)" for title, _ in segs)


def test_scheduler_emergency_does_not_drop_interstitial_track_or_skip_dj():
    """
    Regression test for R1 state machine bug:
    When buffer_seconds <= track_duration and generation latency causes fill_seconds
    to dip below emergency_threshold while entering INTERSTITIAL, _run_loop() must NOT
    preempt INTERSTITIAL -> EMERGENCY -> GENERATING and drop next_track / skip the DJ break.
    """
    buf = AudioBuffer(seconds=3, sample_rate=SAMPLE_RATE, channels=CHANNELS, min_buffer_seconds=1.0)
    stream = SimulatedBroadcastStream(buf)
    counter = {"i": 0}
    dj_calls: list[tuple[str | None, str | None]] = []

    def gen_track():
        counter["i"] += 1
        idx = counter["i"]
        if idx > 1:
            time.sleep(0.6)
        dur = 4.0
        samples = np.full(int(dur * SAMPLE_RATE) * CHANNELS, 0.1 * idx, dtype=DTYPE)
        latents = np.full((int(dur * 25), 64), float(idx), dtype=np.float32)
        return Track(title=f"RT-{idx}", audio_samples=samples, duration_seconds=dur, latent_embeddings=latents, mood="calm")

    def mock_vae_decode(latent_seq):
        return np.full(int(1.0 * SAMPLE_RATE) * CHANNELS, 0.05, dtype=DTYPE)

    fusion = FusionEngine(vae_decoder=mock_vae_decode)

    def dj_gen(c, n):
        dj_calls.append((c.title if c else None, n.title if n else None))
        return DJScript(
            text=f"Intro {n.title}",
            audio_samples=np.full(int(0.5 * SAMPLE_RATE) * CHANNELS, 0.02, dtype=DTYPE),
            duration_seconds=0.5,
        )

    scheduler = RadioScheduler(
        buffer=buf,
        music_generator=gen_track,
        dj_generator=dj_gen,
        fusion_engine=lambda a, b: fusion.morph(a, b, duration_seconds=1.0),
        fusion_obj=fusion,
        transition_mode="morph",
        fusion_duration=1.0,
        interstitial_interval_tracks=2,
        min_buffer_seconds=1.0,
    )

    t1 = gen_track()
    scheduler.commit_initial_track(t1)
    stream.start()
    scheduler.start(threaded=True, look_ahead=False)

    try:
        deadline = time.perf_counter() + 6.0
        while len(dj_calls) == 0 and time.perf_counter() < deadline:
            time.sleep(0.05)
        assert len(dj_calls) >= 1, (
            f"DJ break for track 2 was skipped/dropped due to EMERGENCY preemption "
            f"(track_count={scheduler.track_count}, states={[s.value for _, s in scheduler.state_changes]})"
        )
        assert dj_calls[0][1] == "RT-2", f"Expected RT-2 to receive DJ break, got {dj_calls}"
    finally:
        scheduler.stop()
        stream.stop()


def test_mp_worker_rapid_shm_no_resource_tracker_warnings():
    """ProcessLookAheadClient(use_mock=True) rapid generate/prefetch/invalidate/error/unload leaks zero SHM or warnings."""
    code = r"""
import sys, time
from multiprocessing import shared_memory
import numpy as np
sys.path.insert(0, "/Users/sourik/Projects/infinite-echo")
from pipeline.mp_music_worker import ProcessLookAheadClient

opened = []
orig_shm = shared_memory.SharedMemory
def track_shm(*a, **kw):
    s = orig_shm(*a, **kw)
    if not kw.get("create", False):
        opened.append(s.name)
    return s
shared_memory.SharedMemory = track_shm

client = ProcessLookAheadClient(use_mock=True, startup_timeout=20.0, request_timeout=20.0)
try:
    for i in range(3):
        tr, _ = client.generate(f"Test {i}", duration_seconds=0.5)
        assert len(tr.audio_samples) > 0
    for i in range(3):
        client.prefetch(prompt=f"Prefetch {i}", duration_seconds=0.5)
        time.sleep(0.02)
        client.invalidate_queue()
    wav = client.decode_latents(np.zeros((10, 64), dtype=np.float32))
    assert len(wav) > 0
finally:
    client.unload()

for name in set(opened):
    try:
        s = orig_shm(name=name, create=False)
        s.close()
        s.unlink()
        sys.exit(2)
    except FileNotFoundError:
        pass
"""
    proc = subprocess.run(
        [sys.executable, "-W", "always", "-c", code],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"MP subprocess failed: {proc.stderr}"
    assert "resource_tracker" not in proc.stderr, f"resource_tracker warning: {proc.stderr}"


def test_stream_mp3_abrupt_http_disconnect_reaps_ffmpeg():
    """
    Regression test for R4 streaming disconnect leak:
    When an HTTP client disconnects abruptly from GET /stream.mp3, the spawned ffmpeg
    child process must terminate cleanly without waiting for server shutdown.
    """
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")

    buf = AudioBuffer(seconds=4, sample_rate=SAMPLE_RATE, channels=CHANNELS, min_buffer_seconds=0.5)
    hub = StreamBroadcastHub()
    hub.attach_to_buffer(buf)

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    runner = StreamServerRunner(hub, host="127.0.0.1", port=port)
    runner.start()

    stop_feed = threading.Event()

    def feeder():
        chunk = np.full(BLOCK_SIZE * CHANNELS, 0.2, dtype=DTYPE)
        while not stop_feed.is_set():
            buf.write(chunk, block=False)
            buf.read(BLOCK_SIZE * CHANNELS)
            time.sleep(0.004)

    tf = threading.Thread(target=feeder, daemon=True)
    tf.start()

    try:
        sock = socket.create_connection(("127.0.0.1", port), timeout=5.0)
        sock.sendall(f"GET /stream.mp3 HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n".encode())
        received = bytearray()
        deadline = time.perf_counter() + 5.0
        while time.perf_counter() < deadline:
            data = sock.recv(4096)
            if not data:
                break
            received.extend(data)
            if len(received) > 1024 and b"\r\n\r\n" in received:
                break
        assert len(received) > 200
        sock.close()

        proc = psutil.Process(os.getpid())
        reaped = False
        wait_deadline = time.perf_counter() + 3.0
        while time.perf_counter() < wait_deadline:
            live_ffmpeg = [
                c for c in proc.children(recursive=True)
                if "ffmpeg" in (c.name() or "").lower()
            ]
            if not live_ffmpeg:
                reaped = True
                break
            time.sleep(0.1)

        assert reaped, (
            f"ffmpeg child process leaked after abrupt /stream.mp3 HTTP disconnect: "
            f"{[(c.pid, c.status()) for c in proc.children(recursive=True) if 'ffmpeg' in (c.name() or '').lower()]}"
        )
    finally:
        stop_feed.set()
        runner.stop()
        tf.join(timeout=2.0)
