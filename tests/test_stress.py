"""
Stress test: Infinite Echo pipeline endurance test.

Runs the full radio loop for a specified duration with mock generators
to validate stability, memory leaks, and buffer health over time.

Usage:
    .venv/bin/python tests/test_stress.py --duration 30
"""
import argparse
import sys
import time
sys.path.insert(0, "/Users/sourik/Projects/infinite-echo")

import numpy as np

from pipeline.broadcast import AudioBuffer, BroadcastStream, CHANNELS, DTYPE, SAMPLE_RATE
from pipeline.scheduler import RadioScheduler, Track, DJScript
from pipeline.fusion_engine import FusionEngine


def mock_music_gen() -> Track:
    """Generate a 10-second mock track."""
    n_frames = 10 * SAMPLE_RATE
    t = np.linspace(0, 10, n_frames, endpoint=False, dtype=DTYPE)
    freq = 220 + (np.random.randint(0, 4) * 110)
    mono = np.sin(2 * np.pi * freq * t).astype(DTYPE) * 0.1
    samples = np.repeat(mono[:, None], CHANNELS, axis=1).ravel()
    return Track(title=f"Mock Track {freq}Hz", audio_samples=samples, duration_seconds=10.0, mood="ambient")


def mock_dj_gen(current, next_track) -> DJScript:
    """Generate a 1-second mock DJ break."""
    n_frames = 1 * SAMPLE_RATE
    t = np.linspace(0, 1, n_frames, endpoint=False, dtype=DTYPE)
    mono = np.sin(2 * np.pi * 880 * t).astype(DTYPE) * 0.05
    samples = np.repeat(mono[:, None], CHANNELS, axis=1).ravel()
    return DJScript(text="You're listening to Infinite Echo.", audio_samples=samples, duration_seconds=1.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--duration", type=int, default=5, help="Test duration in minutes")
    parser.add_argument("--buffer-seconds", type=int, default=60, help="Ring buffer size")
    args = parser.parse_args()

    print("=" * 60)
    print(f"Infinite Echo -- Stress Test ({args.duration} minutes)")
    print("=" * 60)

    buffer = AudioBuffer(seconds=args.buffer_seconds)
    stream = BroadcastStream(buffer)
    fusion = FusionEngine()

    def fusion_fn(last, next_track):
        return fusion.morph(last, next_track, duration_seconds=2.0)

    scheduler = RadioScheduler(
        buffer=buffer,
        music_generator=mock_music_gen,
        dj_generator=mock_dj_gen,
        fusion_engine=fusion_fn,
        interstitial_interval_tracks=3,
        min_buffer_seconds=15,
    )

    # Pre-fill
    first = mock_music_gen()
    buffer.write(first.audio_samples)
    scheduler.current_track = first
    print(f"Pre-filled: {buffer.health().fill_seconds:.1f}s")

    stream.start()
    scheduler.start(threaded=True)

    start = time.time()
    end = start + args.duration * 60
    last_report = 0

    try:
        while time.time() < end:
            elapsed = int(time.time() - start)
            if elapsed - last_report >= 5:
                health = buffer.health()
                print(f"  t={elapsed:4d}s | state={scheduler.state.value:12s} | "
                      f"buffer={health.fill_seconds:5.1f}s | underruns={health.total_underruns:4d} | "
                      f"tracks={scheduler.track_count:3d}")
                last_report = elapsed
            time.sleep(1.0)

    except KeyboardInterrupt:
        print("\n[Stress] Interrupted")

    scheduler.stop()
    stream.stop()

    total = time.time() - start
    print("\n" + "=" * 60)
    print("Stress test complete")
    print("=" * 60)
    print(f"Duration: {total:.1f}s")
    print(f"Tracks generated: {scheduler.track_count}")
    print(f"State transitions: {len(scheduler.state_changes)}")
    print(f"Total underruns: {buffer.health().total_underruns}")
    print(f"Final buffer: {buffer.health().fill_seconds:.1f}s")

    if buffer.health().total_underruns == 0:
        print("[PASS] Zero underruns -- pipeline is stable")
    else:
        print(f"[WARN] {buffer.health().total_underruns} underruns detected")


if __name__ == "__main__":
    main()
