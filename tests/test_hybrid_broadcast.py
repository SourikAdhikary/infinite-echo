"""
Hybrid broadcast test: Real DJ (Qwen3-4B + Kokoro) + Mock music.

Runs scheduler SYNCHRONOUSLY in main thread to avoid MLX thread issues.
Duration: 2 minutes
"""
import sys
import threading
sys.path.insert(0, "/Users/sourik/Projects/infinite-echo")

import numpy as np
import time

from pipeline.broadcast import AudioBuffer, BroadcastStream, CHANNELS, DTYPE, SAMPLE_RATE
from pipeline.scheduler import RadioScheduler, Track, DJScript
from pipeline.dj_interstitial import DJInterstitial
from pipeline.fusion_engine import FusionEngine


def mock_music_gen() -> Track:
    """10-second mock track."""
    n_frames = 10 * SAMPLE_RATE
    t = np.linspace(0, 10, n_frames, endpoint=False, dtype=DTYPE)
    freq = 220 + (np.random.randint(0, 4) * 110)
    mono = np.sin(2 * np.pi * freq * t).astype(DTYPE) * 0.1
    samples = np.repeat(mono[:, None], CHANNELS, axis=1).ravel()
    return Track(title=f"Mock {freq}Hz", audio_samples=samples, duration_seconds=10.0, mood="ambient")


def main():
    print("=" * 60)
    print("Hybrid Broadcast Test: Real DJ + Mock Music")
    print("=" * 60)

    # Load real DJ in main thread (same thread scheduler will run in)
    dj = DJInterstitial(
        model_path="mlx-community/Qwen3-4B-4bit",
        backend="mlx",
        tts_backend="mlx",
        mode="resident",
    )

    buffer = AudioBuffer(seconds=60)
    stream = BroadcastStream(buffer)
    fusion = FusionEngine()

    def dj_gen(current, next_track) -> DJScript:
        return dj.generate(current, next_track)

    def fusion_fn(last, next_track):
        return fusion.morph(last, next_track, duration_seconds=2.0)

    scheduler = RadioScheduler(
        buffer=buffer,
        music_generator=mock_music_gen,
        dj_generator=dj_gen,
        fusion_engine=fusion_fn,
        interstitial_interval_tracks=2,
        min_buffer_seconds=10,
    )

    # Pre-fill
    first = mock_music_gen()
    buffer.write(first.audio_samples)
    scheduler.current_track = first

    stream.start()
    scheduler.start(threaded=False)

    print("Broadcasting... (Ctrl+C to stop)")
    start = time.time()

    # Auto-stop after 2 minutes in a background thread
    def stop_after(seconds):
        time.sleep(seconds)
        print(f"\n[Timer] Stopping after {seconds}s")
        scheduler.stop()

    timer = threading.Thread(target=stop_after, args=(120,), daemon=True)
    timer.start()

    try:
        scheduler.run()
    except KeyboardInterrupt:
        pass

    scheduler.stop()
    stream.stop()

    elapsed = time.time() - start
    print(f"\n[OK] Hybrid broadcast complete ({elapsed:.1f}s)")
    print(f"Tracks: {scheduler.track_count}, Underruns: {buffer.health().total_underruns}")


if __name__ == "__main__":
    main()
