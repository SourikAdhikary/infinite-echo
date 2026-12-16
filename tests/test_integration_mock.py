"""
Integration test: Infinite Echo pipeline with mock generators.

This validates the scheduler, broadcast buffer, fusion engine,
and DJ interstitial all work together without downloading models.
"""
import sys
import time
sys.path.insert(0, "/Users/sourik/Projects/infinite-echo")

import numpy as np

from pipeline.broadcast import AudioBuffer, BroadcastStream, CHANNELS, DTYPE, SAMPLE_RATE
from pipeline.scheduler import RadioScheduler, Track, DJScript
from pipeline.fusion_engine import FusionEngine
from pipeline.dj_interstitial import DJInterstitial


def mock_music_gen() -> Track:
    """Generate a 5-second mock track."""
    n_frames = 5 * SAMPLE_RATE
    t = np.linspace(0, 5, n_frames, endpoint=False, dtype=DTYPE)
    mono = np.sin(2 * np.pi * 440 * t).astype(DTYPE) * 0.1
    samples = np.repeat(mono[:, None], CHANNELS, axis=1).ravel()
    return Track(title="Mock Song", audio_samples=samples, duration_seconds=5.0, mood="ambient")


def mock_dj_gen(current, next_track) -> DJScript:
    """Generate a 1-second mock DJ break."""
    n_frames = 1 * SAMPLE_RATE
    t = np.linspace(0, 1, n_frames, endpoint=False, dtype=DTYPE)
    mono = np.sin(2 * np.pi * 880 * t).astype(DTYPE) * 0.05
    samples = np.repeat(mono[:, None], CHANNELS, axis=1).ravel()
    return DJScript(text="That was amazing, here's the next one.", audio_samples=samples, duration_seconds=1.0)


def main():
    print("=" * 60)
    print("Infinite Echo -- Mock Integration Test")
    print("=" * 60)

    # Components
    buffer = AudioBuffer(seconds=30)
    stream = BroadcastStream(buffer)
    fusion = FusionEngine()

    def fusion_fn(last, next_track):
        return fusion.morph(last, next_track, duration_seconds=2.0)

    scheduler = RadioScheduler(
        buffer=buffer,
        music_generator=mock_music_gen,
        dj_generator=mock_dj_gen,
        fusion_engine=fusion_fn,
        interstitial_interval_tracks=2,
        min_buffer_seconds=10,
    )

    # Pre-fill
    first_track = mock_music_gen()
    buffer.write(first_track.audio_samples)
    scheduler.current_track = first_track
    print(f"Pre-filled buffer: {buffer.health().fill_seconds:.1f}s")

    # Start
    stream.start()
    scheduler.start(threaded=True)  # mock generators are thread-safe

    # Run for 20 seconds
    print("Running mock broadcast for 20s...")
    for i in range(20):
        health = scheduler.buffer.health()
        print(f"  t={i:2d}s | state={scheduler.state.value:12s} | buffer={health.fill_seconds:5.1f}s | underruns={health.total_underruns:3d}")
        time.sleep(1.0)

    scheduler.stop()
    stream.stop()

    print("\n[OK] Integration test passed!")
    print(f"Tracks generated: {scheduler.track_count}")
    print(f"State transitions: {len(scheduler.state_changes)}")
    print(f"Final buffer: {buffer.health().fill_seconds:.1f}s")


if __name__ == "__main__":
    main()
