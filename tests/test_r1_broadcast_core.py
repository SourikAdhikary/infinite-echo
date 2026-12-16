"""Black-box acceptance & regression tests for Milestone 1 (R1: Broadcast Core).

Covers SPEC.md §8.1 without network calls or loading multi-GB model weights:
1. RadioScheduler broadcast write order, deferred next_track, unconditional
   last_track/current_track updates (interval 1 and >1), and buffer <= track_duration.
2. FusionEngine equal-power crossfade, DJ bed ducking & recovery, and single-call
   contiguous (N, 64) VAE latent morphing.
3. Hardened AudioBuffer (thread safety, zero L/R swap across wrap/ceiling, blocking
   backpressure, odd-length ValueError, min_buffer_seconds health), real-time
   SimulatedBroadcastStream pacing, and native 48kHz without librosa.resample.
4. Track title hygiene (never prompt[:50]), DJInterstitial template-mode LLM/stream
   leak prevention, GenerationMetrics memory & MLX Cliff telemetry, and warmup
   track duration alignment in radio_station.
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pipeline.broadcast as broadcast_mod
import pipeline.dj_interstitial as dj_mod
import pipeline.fusion_engine as fusion_mod
import pipeline.music_gen as music_gen_mod
import pipeline.radio_station as radio_station_mod
import pipeline.scheduler as scheduler_mod
from pipeline.broadcast import AudioBuffer, CHANNELS, SAMPLE_RATE, SimulatedBroadcastStream
from pipeline.dj_interstitial import DJInterstitial
from pipeline.fusion_engine import FusionEngine
from pipeline.music_gen import GenerationMetrics, MusicGenerator
from pipeline.scheduler import DJScript, RadioScheduler, RadioState, Track


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class SpyAudioBuffer(AudioBuffer):
    """AudioBuffer subclass recording every write chunk in exact arrival order."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.write_log: list[np.ndarray] = []
        self._spy_lock = threading.Lock()

    def write(self, samples: np.ndarray, *args, **kwargs) -> int:
        arr = np.asarray(samples, dtype=np.float32)
        with self._spy_lock:
            self.write_log.append(arr.copy())
        return super().write(samples, *args, **kwargs)

    def snapshot_writes(self) -> list[np.ndarray]:
        with self._spy_lock:
            return [chunk.copy() for chunk in self.write_log]


def _make_marker_track(title: str, marker: float, duration_seconds: float, mood: str = "calm") -> Track:
    n_samples = int(round(duration_seconds * SAMPLE_RATE)) * CHANNELS
    samples = np.full(n_samples, marker, dtype=np.float32)
    return Track(
        title=title,
        audio_samples=samples,
        duration_seconds=duration_seconds,
        mood=mood,
    )


def _make_marker_dj(marker: float, duration_seconds: float, text: str = "Next up!") -> DJScript:
    n_samples = int(round(duration_seconds * SAMPLE_RATE)) * CHANNELS
    samples = np.full(n_samples, marker, dtype=np.float32)
    return DJScript(
        text=text,
        audio_samples=samples,
        duration_seconds=duration_seconds,
    )


def _wait_until(predicate, timeout: float = 12.0, poll: float = 0.02) -> bool:
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        if predicate():
            return True
        time.sleep(poll)
    return bool(predicate())


# ---------------------------------------------------------------------------
# 1. Scheduler order & state transitions
# ---------------------------------------------------------------------------


def test_scheduler_broadcast_write_order_and_deferred_next_track():
    """Verify [Track A body] -> [Crossfade / DJ over bed] -> [Track B body] order."""
    buf = SpyAudioBuffer(seconds=40, min_buffer_seconds=1.0)
    fusion = FusionEngine()

    tracks = [
        _make_marker_track("Track A", 0.10, duration_seconds=4.0),
        _make_marker_track("Track B", 0.50, duration_seconds=4.0),
        _make_marker_track("Track C", 0.80, duration_seconds=4.0),
    ]
    gen_idx = 0
    dj_saw_track_b_in_buffer = False

    def music_gen() -> Track:
        nonlocal gen_idx
        t = tracks[min(gen_idx, len(tracks) - 1)]
        gen_idx += 1
        return t

    def dj_gen(current: Track, nxt: Track) -> DJScript:
        nonlocal dj_saw_track_b_in_buffer
        # next_track (Track B / Track C) must NOT be written before transition mixing.
        for chunk in buf.snapshot_writes():
            if len(chunk) > 0 and np.allclose(chunk, nxt.audio_samples[0], atol=1e-4):
                dj_saw_track_b_in_buffer = True
        return _make_marker_dj(-0.60, duration_seconds=0.5, text=f"Up next {nxt.title}")

    scheduler = RadioScheduler(
        buffer=buf,
        music_generator=music_gen,
        dj_generator=dj_gen,
        fusion_obj=fusion,
        transition_mode="crossfade",
        fusion_duration=1.0,
        interstitial_interval_tracks=1,
        min_buffer_seconds=1.0,
    )

    scheduler.start(threaded=True, look_ahead=False)
    try:
        reached = _wait_until(
            lambda: scheduler.current_track is not None
            and scheduler.current_track.title == "Track B"
            and scheduler.last_track is not None
            and scheduler.last_track.title == "Track A",
            timeout=12.0,
        )
        assert reached, f"Scheduler did not advance to Track B in time; state={scheduler.state}"
    finally:
        scheduler.stop()

    assert not dj_saw_track_b_in_buffer, "next_track was written to AudioBuffer before mixing"

    writes = buf.snapshot_writes()
    assert len(writes) >= 3, f"Expected at least 3 buffer writes, got {len(writes)}"

    # Identify indices of Track A body (+0.10), mixed DJ/crossfade bridge, and Track B body (+0.50).
    idx_a = next(i for i, w in enumerate(writes) if len(w) > 0 and np.allclose(w, 0.10, atol=1e-4))
    idx_b = next(i for i, w in enumerate(writes) if len(w) > 0 and np.allclose(w, 0.50, atol=1e-4))
    assert idx_a < idx_b, "Track A body must enter buffer before Track B body"

    bridge_writes = writes[idx_a + 1 : idx_b]
    assert len(bridge_writes) >= 1, "Expected [Crossfade / DJ over bed] write between Track A and Track B"
    bridge = np.concatenate(bridge_writes)
    assert np.any(bridge < -0.1), "DJ voiceover marker (-0.60) missing from transition mix"
    assert not np.allclose(bridge, 0.0), "Transition must not be silence"


@pytest.mark.parametrize("interval", [1, 3])
def test_scheduler_updates_last_and_current_track_unconditionally(interval: int):
    """last_track and current_track update on every track for interval=1 and interval>1."""
    buf = SpyAudioBuffer(seconds=60, min_buffer_seconds=1.0)
    fusion = FusionEngine()

    tracks = [
        _make_marker_track(f"Track {i}", 0.1 * i, duration_seconds=3.0)
        for i in range(1, 7)
    ]
    gen_idx = 0
    dj_calls: list[tuple[str, str]] = []
    observed_transitions: list[tuple[str, str]] = []

    def music_gen() -> Track:
        nonlocal gen_idx
        t = tracks[min(gen_idx, len(tracks) - 1)]
        gen_idx += 1
        return t

    def dj_gen(current: Track, nxt: Track) -> DJScript:
        dj_calls.append((current.title, nxt.title))
        return _make_marker_dj(-0.40, duration_seconds=0.4)

    scheduler = RadioScheduler(
        buffer=buf,
        music_generator=music_gen,
        dj_generator=dj_gen,
        fusion_obj=fusion,
        transition_mode="crossfade",
        fusion_duration=0.5,
        interstitial_interval_tracks=interval,
        min_buffer_seconds=1.0,
    )

    orig_handle_fusion = scheduler._handle_fusion

    def spy_handle_fusion():
        orig_handle_fusion()
        if scheduler.last_track and scheduler.current_track:
            pair = (scheduler.last_track.title, scheduler.current_track.title)
            if not observed_transitions or observed_transitions[-1] != pair:
                observed_transitions.append(pair)

    scheduler._handle_fusion = spy_handle_fusion

    scheduler.start(threaded=True, look_ahead=False)
    try:
        reached = _wait_until(
            lambda: len(observed_transitions) >= 3,
            timeout=15.0,
        )
        assert reached, (
            f"Timed out waiting for 3 track transitions (interval={interval}); "
            f"observed={observed_transitions}, state={scheduler.state}"
        )
    finally:
        scheduler.stop()

    assert observed_transitions[:3] == [
        ("Track 1", "Track 2"),
        ("Track 2", "Track 3"),
        ("Track 3", "Track 4"),
    ]
    if interval == 1:
        assert len(dj_calls) >= 3
    else:
        # With interval=3, Track 2 skips DJ break (2 % 3 != 0) while Track 3 triggers DJ (3 % 3 == 0).
        assert ("Track 1", "Track 2") not in dj_calls
        assert ("Track 2", "Track 3") in dj_calls


def test_scheduler_does_not_stall_when_buffer_seconds_le_track_duration():
    """--buffer-seconds <= --track-duration must transition out of PLAYING without stalling."""
    buf = SpyAudioBuffer(seconds=12, min_buffer_seconds=2.0)
    fusion = FusionEngine()

    tracks = [
        _make_marker_track(f"Long Track {i}", 0.15 * i, duration_seconds=15.0)
        for i in range(1, 5)
    ]
    gen_idx = 0

    def music_gen() -> Track:
        nonlocal gen_idx
        t = tracks[min(gen_idx, len(tracks) - 1)]
        gen_idx += 1
        return t

    def dj_gen(current: Track, nxt: Track) -> DJScript:
        return _make_marker_dj(-0.30, duration_seconds=0.5)

    # Fast synthetic drain consumer so 15s tracks drain in <0.5s while exercising backpressure.
    drain_stop = threading.Event()

    def fast_drain():
        chunk = 1024 * CHANNELS
        while not drain_stop.is_set():
            if buf.available_read() >= chunk:
                buf.read(chunk)
            time.sleep(0.002)

    drainer = threading.Thread(target=fast_drain, daemon=True)
    drainer.start()

    scheduler = RadioScheduler(
        buffer=buf,
        music_generator=music_gen,
        dj_generator=dj_gen,
        fusion_obj=fusion,
        transition_mode="crossfade",
        fusion_duration=1.0,
        interstitial_interval_tracks=1,
        min_buffer_seconds=2.0,
    )

    scheduler.start(threaded=True, look_ahead=False)
    try:
        reached = _wait_until(
            lambda: scheduler.current_track is not None
            and scheduler.current_track.title == "Long Track 2",
            timeout=10.0,
        )
        assert reached, (
            f"Scheduler stalled when buffer_seconds <= track_duration; "
            f"state={scheduler.state}, track_count={scheduler.track_count}"
        )
    finally:
        drain_stop.set()
        scheduler.stop()
        drainer.join(timeout=2.0)


# ---------------------------------------------------------------------------
# 2. FusionEngine equal-power crossfade, DJ ducking & opt-in contiguous morph
# ---------------------------------------------------------------------------


def test_fusion_crossfade_is_equal_power_and_nonzero():
    """Verify cos^2 + sin^2 == 1 energy envelope and non-zero equal-power blend."""
    engine = FusionEngine(use_mlx=False)
    duration = 1.0
    n_samples = int(round(duration * SAMPLE_RATE)) * CHANNELS

    ones = np.ones(n_samples, dtype=np.float32)
    zeros = np.zeros(n_samples, dtype=np.float32)

    out_a = engine.crossfade(ones, zeros, duration_seconds=duration)
    out_b = engine.crossfade(zeros, ones, duration_seconds=duration)

    assert out_a.dtype == np.float32
    assert len(out_a) == n_samples
    assert len(out_a) % CHANNELS == 0

    # Equal-power property: cos^2(theta) + sin^2(theta) == 1.0 across every sample.
    energy = out_a ** 2 + out_b ** 2
    assert np.allclose(energy, 1.0, atol=1e-4)

    # Constant equal inputs must peak around sqrt(2) * 0.5 at midpoint (not flat 0.5).
    const_half = ones * 0.5
    mixed = engine.crossfade(const_half, const_half, duration_seconds=duration)
    mid_val = float(mixed[len(mixed) // 2])
    assert mid_val == pytest.approx(0.5 * np.sqrt(2.0), abs=1e-2)
    assert float(np.sqrt(np.mean(mixed ** 2))) > 0.5


def test_fusion_mix_dj_over_bed_ducks_and_recovers():
    """mix_dj_over_bed() must duck bed to ~duck_gain around DJ speech and recover cleanly."""
    engine = FusionEngine(use_mlx=False)

    bed_len = int(4.0 * SAMPLE_RATE) * CHANNELS
    dj_len = int(1.5 * SAMPLE_RATE) * CHANNELS

    # Constant +0.8 bed + zero-mean 1kHz DJ tone so local mean measures pure bed gain.
    bed = np.full(bed_len, 0.8, dtype=np.float32)
    t = np.arange(dj_len // CHANNELS, dtype=np.float32) / SAMPLE_RATE
    dj_mono = (0.15 * np.sin(2 * np.pi * 1000.0 * t)).astype(np.float32)
    dj = np.repeat(dj_mono[:, None], CHANNELS, axis=1).ravel()

    mixed = engine.mix_dj_over_bed(bed, dj, duck_gain=0.25, ramp_seconds=0.1)

    assert mixed.dtype == np.float32
    assert len(mixed) == bed_len
    assert len(mixed) % CHANNELS == 0

    # Interior of DJ span [0.3s, 1.2s]: bed should be ducked to 0.8 * 0.25 = 0.20.
    duck_slice = mixed[int(0.3 * SAMPLE_RATE) * CHANNELS : int(1.2 * SAMPLE_RATE) * CHANNELS]
    assert float(np.mean(duck_slice)) == pytest.approx(0.8 * 0.25, abs=0.04)

    # Recovery tail [2.5s, 3.8s]: bed should recover cleanly to 0.8.
    tail_slice = mixed[int(2.5 * SAMPLE_RATE) * CHANNELS : int(3.8 * SAMPLE_RATE) * CHANNELS]
    assert float(np.mean(tail_slice)) == pytest.approx(0.8, abs=0.03)


def test_fusion_morph_calls_vae_decoder_once_with_contiguous_sequence():
    """FusionEngine.morph() must invoke vae_decoder exactly once with (N, 64) array."""
    decoder_calls: list[np.ndarray] = []
    duration = 2.0
    expected_len = int(round(duration * SAMPLE_RATE)) * CHANNELS

    def spy_decoder(latents: np.ndarray) -> np.ndarray:
        decoder_calls.append(latents.copy())
        return np.full(expected_len, 0.2, dtype=np.float32)

    engine = FusionEngine(vae_decoder=spy_decoder, use_mlx=False)

    lat_a = np.linspace(0.0, 1.0, 20 * 64, dtype=np.float32).reshape(20, 64)
    lat_b = np.linspace(1.0, 2.0, 20 * 64, dtype=np.float32).reshape(20, 64)
    track_a = Track(title="A", audio_samples=np.zeros(1000, dtype=np.float32), duration_seconds=2.0, latent_embeddings=lat_a)
    track_b = Track(title="B", audio_samples=np.zeros(1000, dtype=np.float32), duration_seconds=2.0, latent_embeddings=lat_b)

    out = engine.morph(track_a, track_b, duration_seconds=duration, method="slerp")

    assert len(decoder_calls) == 1, f"Expected single contiguous decode call, got {len(decoder_calls)}"
    arg = decoder_calls[0]
    assert arg.ndim == 2 and arg.shape[1] == 64
    assert arg.shape[0] >= 4
    assert arg.flags["C_CONTIGUOUS"]
    assert len(out) == expected_len
    assert len(out) % CHANNELS == 0
    assert out.dtype == np.float32


# ---------------------------------------------------------------------------
# 3. Hardened AudioBuffer & native 48kHz
# ---------------------------------------------------------------------------


def test_audio_buffer_concurrent_stress_frame_alignment_and_backpressure():
    """Stress AudioBuffer across wrap/ceiling with concurrent producer, consumer, and stats readers."""
    buf = AudioBuffer(seconds=0.25, sample_rate=SAMPLE_RATE, channels=CHANNELS, min_buffer_seconds=0.1)
    assert buf.capacity % CHANNELS == 0

    # Odd-length read/write must raise ValueError.
    with pytest.raises(ValueError):
        buf.write(np.zeros(3, dtype=np.float32))
    with pytest.raises(ValueError):
        buf.read(3)

    # Distinct L and R signatures per frame to catch any L/R channel swap or sample loss.
    total_frames = 60_000  # 2.5x buffer capacity to force repeated wraps & ceiling hits
    frame_idx = np.arange(total_frames, dtype=np.float32)
    l_vals = (frame_idx % 10_000) + 0.25
    r_vals = -((frame_idx % 10_000) + 0.75)
    source = np.empty(total_frames * CHANNELS, dtype=np.float32)
    source[0::2] = l_vals
    source[1::2] = r_vals

    chunk_frames = [700, 1500, 15_000, 313, 997, 8192]
    received_chunks: list[np.ndarray] = []
    errors: list[BaseException] = []
    done_producing = threading.Event()
    stop_readers = threading.Event()

    def producer():
        try:
            pos = 0
            ci = 0
            while pos < len(source):
                step = chunk_frames[ci % len(chunk_frames)] * CHANNELS
                ci += 1
                piece = source[pos : pos + step]
                written = buf.write(piece, block=True, timeout=5.0)
                assert written == len(piece), f"Short write under block=True: {written} != {len(piece)}"
                pos += written
        except BaseException as exc:
            errors.append(exc)
        finally:
            done_producing.set()

    def consumer():
        try:
            read_sizes = [128, 509, 256, 1024]
            ri = 0
            total_received = 0
            while total_received < len(source):
                if buf.available_read() == 0:
                    if done_producing.is_set() and buf.available_read() == 0:
                        break
                    time.sleep(0.001)
                    continue
                n = min(read_sizes[ri % len(read_sizes)] * CHANNELS, buf.available_read())
                ri += 1
                if n == 0:
                    continue
                data = buf.read(n)
                assert len(data) == n
                received_chunks.append(data)
                total_received += n
        except BaseException as exc:
            errors.append(exc)

    def stats_reader():
        try:
            while not stop_readers.is_set():
                ar = buf.available_read()
                aw = buf.available_write()
                h = buf.health()
                assert 0 <= ar <= buf.capacity and ar % CHANNELS == 0
                assert 0 <= aw <= buf.capacity and aw % CHANNELS == 0
                assert 0.0 <= h.fill_percent <= 100.0
                time.sleep(0.0005)
        except BaseException as exc:
            errors.append(exc)

    t_prod = threading.Thread(target=producer)
    t_cons = threading.Thread(target=consumer)
    t_stat1 = threading.Thread(target=stats_reader)
    t_stat2 = threading.Thread(target=stats_reader)

    t_stat1.start()
    t_stat2.start()
    t_cons.start()
    t_prod.start()

    t_prod.join(timeout=10.0)
    t_cons.join(timeout=10.0)
    stop_readers.set()
    t_stat1.join(timeout=2.0)
    t_stat2.join(timeout=2.0)

    assert not errors, f"Concurrent AudioBuffer errors: {errors}"
    assert buf.available_read() == 0
    assert buf.available_read() + buf.available_write() == buf.capacity

    out = np.concatenate(received_chunks)
    assert len(out) == len(source)
    assert np.array_equal(out[0::2], l_vals), "Left channel corrupted or swapped"
    assert np.array_equal(out[1::2], r_vals), "Right channel corrupted or swapped"


def test_audio_buffer_blocking_backpressure_and_min_buffer_health():
    """Verify block=True waits instead of truncating, and min_buffer_seconds drives health()."""
    buf = AudioBuffer(seconds=1, sample_rate=SAMPLE_RATE, channels=CHANNELS, min_buffer_seconds=0.5)
    assert buf.health().is_healthy is False

    # Fill to exactly half (0.5s == min_buffer_seconds -> healthy)
    half = np.ones(buf.capacity // 2, dtype=np.float32)
    assert buf.write(half, block=False) == len(half)
    assert buf.health().is_healthy is True

    # Fill remaining capacity completely
    assert buf.write(half, block=False) == len(half)
    assert buf.available_write() == 0

    extra = np.full(1000 * CHANNELS, 0.42, dtype=np.float32)
    result_holder: dict[str, int] = {}

    def blocked_writer():
        result_holder["written"] = buf.write(extra, block=True, timeout=3.0)

    t = threading.Thread(target=blocked_writer)
    t.start()
    time.sleep(0.05)
    assert t.is_alive(), "write(block=True) must block when buffer is full"

    buf.read(len(extra))
    t.join(timeout=2.0)
    assert not t.is_alive()
    assert result_holder.get("written") == len(extra)


def test_simulated_broadcast_stream_realtime_pacing():
    """SimulatedBroadcastStream drains AudioBuffer within +-15% of 1x real-time."""
    buf = AudioBuffer(seconds=5, sample_rate=SAMPLE_RATE, channels=CHANNELS, min_buffer_seconds=0.5)
    prefill_samples = 2 * SAMPLE_RATE * CHANNELS
    buf.write(np.ones(prefill_samples, dtype=np.float32) * 0.1)

    stream = SimulatedBroadcastStream(buf)
    t0 = time.perf_counter()
    stream.start()
    time.sleep(0.6)
    stream.stop()
    elapsed = time.perf_counter() - t0

    remaining = buf.available_read()
    drained_seconds = (prefill_samples - remaining) / (SAMPLE_RATE * CHANNELS)
    assert buf.health().total_underruns == 0
    assert 0.85 * elapsed <= drained_seconds <= 1.15 * elapsed, (
        f"Drained {drained_seconds:.3f}s in {elapsed:.3f}s (outside +-15%)"
    )


def test_native_48khz_across_modules_and_no_librosa_resample(monkeypatch):
    """SAMPLE_RATE == 48000 across all pipeline modules and MusicGenerator avoids librosa.resample."""
    for mod in (broadcast_mod, scheduler_mod, music_gen_mod, dj_mod, fusion_mod):
        assert mod.SAMPLE_RATE == 48000, f"{mod.__name__}.SAMPLE_RATE != 48000"

    import librosa

    def forbid_resample(*args, **kwargs):
        raise AssertionError("librosa.resample must not be called on native 48kHz path")

    monkeypatch.setattr(librosa, "resample", forbid_resample)
    monkeypatch.setattr(MusicGenerator, "_load_model", lambda self: setattr(self, "_initialized", False))

    gen = MusicGenerator()
    track, metrics = gen.generate(prompt="Lush synth pads", duration_seconds=1.5)

    expected_len = int(round(1.5 * 48000)) * 2
    assert len(track.audio_samples) == expected_len
    assert track.audio_samples.dtype == np.float32
    assert track.duration_seconds == pytest.approx(1.5, abs=0.01)


# ---------------------------------------------------------------------------
# 4. DJ metadata, MLX stream/LLM leaks, warmup & telemetry
# ---------------------------------------------------------------------------


def test_music_generator_never_uses_prompt_prefix_as_title(monkeypatch):
    """Track.title must never equal prompt[:50]."""
    monkeypatch.setattr(MusicGenerator, "_load_model", lambda self: setattr(self, "_initialized", False))
    gen = MusicGenerator()

    long_prompt = "Atmospheric ambient synthwave with lush shimmering pads and warm analog basslines"
    track, _ = gen.generate(prompt=long_prompt, duration_seconds=1.0, genre="synthwave", mood="dreamy")

    assert track.title
    assert track.title != long_prompt[:50]


@pytest.mark.parametrize("mode", ["resident", "swappable"])
def test_dj_interstitial_template_mode_no_llm_load_and_no_per_call_new_stream(monkeypatch, mode: str):
    """In template mode (even swappable), DJInterstitial never loads LLM or creates mx.new_stream."""
    llm_load_calls = 0

    def spy_load_llm(self):
        nonlocal llm_load_calls
        llm_load_calls += 1

    monkeypatch.setattr(DJInterstitial, "_load_llm", spy_load_llm)

    def fake_load_tts(self):
        # Provide a lightweight stub producing 24kHz mono audio to exercise 48kHz stereo path.
        class StubTTS:
            config = SimpleNamespace(sample_rate=24000)

            def generate(self, **kwargs):
                yield SimpleNamespace(audio=np.ones(2400, dtype=np.float32) * 0.2)

        self._tts_model = StubTTS()
        self._tts_sample_rate = 24000

    monkeypatch.setattr(DJInterstitial, "_load_tts", fake_load_tts)

    stream_calls = 0
    try:
        import mlx.core as mx

        def spy_new_stream(*args, **kwargs):
            nonlocal stream_calls
            stream_calls += 1
            return mx.default_stream(mx.gpu)

        monkeypatch.setattr(mx, "new_stream", spy_new_stream)
    except Exception:
        pass

    dj = DJInterstitial(mode=mode, script_mode="template")
    t1 = _make_marker_track("Midnight Horizon", 0.1, 2.0, mood="ambient")
    t2 = _make_marker_track("Solar Drift", 0.2, 2.0, mood="energetic")

    s1 = dj.generate(t1, t2)
    s2 = dj.generate(t2, t1)

    assert llm_load_calls == 0, f"_load_llm() was called in template mode (mode={mode})"
    assert stream_calls == 0, "mx.new_stream() must not be called per DJInterstitial.generate()"
    assert s1.audio_samples.dtype == np.float32
    assert len(s1.audio_samples) % CHANNELS == 0
    assert len(s1.audio_samples) > 0
    assert s2.duration_seconds == pytest.approx(len(s2.audio_samples) / (48000 * 2), abs=1e-4)


def test_generation_metrics_real_memory_and_mlx_cliff_detection(monkeypatch):
    """GenerationMetrics reports real RSS/peak memory, active_backend, and detects MLX Cliff."""
    # Part A: mock path reports non-zero real process RSS & peak memory.
    with monkeypatch.context() as mp:
        mp.setattr(MusicGenerator, "_load_model", lambda self: setattr(self, "_initialized", False))
        mock_gen = MusicGenerator()
        _, mock_metrics = mock_gen.generate("Warm lo-fi beats", duration_seconds=1.0)
        assert isinstance(mock_metrics, GenerationMetrics)
        assert mock_metrics.process_rss_gb > 0.0
        assert mock_metrics.peak_memory_gb > 0.0
        assert mock_metrics.active_backend == "mock"
        assert mock_metrics.mlx_cliff_detected is False

    # Part B: stubbed ACE-Step path exercising MLX Cliff fallback detection.
    import torch

    fallback_state = {"use_mlx": True}

    class FakeModel:
        def generate_audio(self, *args, **kwargs):
            return {"target": "pytorch"}

    class FakeHandler:
        def __init__(self):
            self.device = "mps"
            self.use_mlx_dit = True
            self.use_mlx_vae = True
            self.mlx_decoder = object()
            self.mlx_vae = object()
            self.model = FakeModel()
            self.vae = SimpleNamespace()

        def initialize_service(self, **kwargs):
            return "ok", True

        def _mlx_run_diffusion(self, *args, **kwargs):
            return {"target": "mlx"}

        def _mlx_vae_decode(self, *args, **kwargs):
            return np.zeros((2, 48000), dtype=np.float32)

    fake_acestep = ModuleType("acestep")
    fake_handler_mod = ModuleType("acestep.handler")
    fake_handler_mod.AceStepHandler = FakeHandler
    fake_llm_mod = ModuleType("acestep.llm_inference")
    fake_llm_mod.LLMHandler = object
    fake_dl_mod = ModuleType("acestep.model_downloader")
    fake_dl_mod.ensure_lm_model = lambda **kwargs: None
    fake_gpu_mod = ModuleType("acestep.gpu_config")
    fake_gpu_mod.get_gpu_config = lambda: SimpleNamespace()
    fake_gpu_mod.set_global_gpu_config = lambda cfg: None

    class FakeGenParams:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    class FakeGenConfig:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    def fake_generate_music(dit_handler, llm_handler, params, config):
        if fallback_state["use_mlx"]:
            dit_handler._mlx_run_diffusion()
            dit_handler._mlx_vae_decode()
        else:
            # Simulate MLX falling back to PyTorch DiT path.
            dit_handler.model.generate_audio()
        return SimpleNamespace(
            success=True,
            error=None,
            status_message="ok",
            audios=[{"tensor": torch.zeros((2, 48000), dtype=torch.float32)}],
            extra_outputs={},
        )

    fake_inf_mod = ModuleType("acestep.inference")
    fake_inf_mod.GenerationParams = FakeGenParams
    fake_inf_mod.GenerationConfig = FakeGenConfig
    fake_inf_mod.generate_music = fake_generate_music

    for name, mod in [
        ("acestep", fake_acestep),
        ("acestep.handler", fake_handler_mod),
        ("acestep.llm_inference", fake_llm_mod),
        ("acestep.model_downloader", fake_dl_mod),
        ("acestep.gpu_config", fake_gpu_mod),
        ("acestep.inference", fake_inf_mod),
    ]:
        monkeypatch.setitem(sys.modules, name, mod)

    gen = MusicGenerator(init_llm=False)
    assert gen._initialized is True

    _, mlx_metrics = gen.generate("Neon pulse", duration_seconds=1.0)
    assert mlx_metrics.active_backend == "mlx"
    assert mlx_metrics.mlx_cliff_detected is False
    assert mlx_metrics.process_rss_gb > 0.0

    fallback_state["use_mlx"] = False
    _, cliff_metrics = gen.generate("Neon pulse fallback", duration_seconds=1.0)
    assert cliff_metrics.mlx_cliff_detected is True
    assert cliff_metrics.active_backend.startswith("pytorch")


def test_radio_station_warmup_matches_args_track_duration(monkeypatch):
    """radio_station pre-fill/warmup must use full args.track_duration (never clamped to 30s)."""
    recorded_durations: list[float] = []
    orig_build_station = radio_station_mod.build_station

    def wrapped_build_station(args):
        scheduler, stream, music, dj = orig_build_station(args)

        def fast_music_gen(duration_seconds=None):
            dur = float(duration_seconds if duration_seconds is not None else args.track_duration)
            recorded_durations.append(dur)
            # Return lightweight 2s audio so pre-fill runs quickly without allocating huge arrays.
            return _make_marker_track(f"Warmup Track {len(recorded_durations)}", 0.25, duration_seconds=2.0)

        scheduler.music_generator = fast_music_gen
        scheduler.run = lambda: None
        stream.start = lambda: None
        stream.stop = lambda: None
        return scheduler, stream, music, dj

    monkeypatch.setattr(DJInterstitial, "_load_tts", lambda self: setattr(self, "_tts_model", None))
    monkeypatch.setattr(radio_station_mod, "build_station", wrapped_build_station)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "radio_station.py",
            "--mock-music",
            "--audio-backend",
            "simulated",
            "--track-duration",
            "45.0",
            "--buffer-seconds",
            "120",
            "--min-buffer-seconds",
            "1.0",
            "--dj-every-n-tracks",
            "1",
        ],
    )

    radio_station_mod.main()

    assert len(recorded_durations) >= 2, f"Expected 2-track warmup pre-fill, got {recorded_durations}"
    assert all(d == pytest.approx(45.0) for d in recorded_durations[:2]), (
        f"Warmup durations {recorded_durations} did not match --track-duration=45.0"
    )
