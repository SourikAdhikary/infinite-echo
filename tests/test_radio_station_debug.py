"""Debug script for radio_station hang issue."""
import sys
import time
import threading
sys.path.insert(0, "/Users/sourik/Projects/infinite-echo")

import numpy as np

from pipeline.broadcast import AudioBuffer, BroadcastStream, CHANNELS, DTYPE, SAMPLE_RATE
from pipeline.scheduler import RadioScheduler, Track, DJScript
from pipeline.fusion_engine import FusionEngine
from pipeline.dj_interstitial import DJInterstitial


def mock_music_gen() -> Track:
    n_frames = 5 * SAMPLE_RATE
    t = np.linspace(0, 5, n_frames, endpoint=False, dtype=DTYPE)
    mono = np.sin(2 * np.pi * 440 * t).astype(DTYPE) * 0.1
    samples = np.repeat(mono[:, None], CHANNELS, axis=1).ravel()
    return Track(title="Mock", audio_samples=samples, duration_seconds=5.0, mood="ambient")


def main():
    dj = DJInterstitial(
        model_path="mlx-community/Qwen3-4B-4bit",
        backend="mlx",
        tts_backend="mlx",
        mode="resident",
    )

    buffer = AudioBuffer(seconds=30)
    stream = BroadcastStream(buffer)
    fusion = FusionEngine()

    scheduler = RadioScheduler(
        buffer=buffer,
        music_generator=mock_music_gen,
        dj_generator=lambda c, n: dj.generate(c, n),
        fusion_engine=lambda a, b: fusion.morph(a, b, duration_seconds=2.0),
        interstitial_interval_tracks=2,
        min_buffer_seconds=10,
    )

    first = mock_music_gen()
    buffer.write(first.audio_samples)
    scheduler.current_track = first

    print("[Debug] Starting stream...")
    stream.start()

    print("[Debug] Starting scheduler (sync)...")
    scheduler.start(threaded=False)

    print("[Debug] Spawning monitor thread...")
    monitor_running = True

    def monitor():
        for i in range(15):
            if not monitor_running:
                break
            print(f"  t={i}s | state={scheduler.state.value} | buffer={buffer.health().fill_seconds:.1f}s")
            time.sleep(1.0)
        print("[Debug] Monitor calling stop...")
        scheduler.stop()

    monitor_thread = threading.Thread(target=monitor, daemon=True)
    monitor_thread.start()

    print("[Debug] Running scheduler...")
    scheduler.run()
    print("[Debug] Scheduler.run() returned")

    monitor_running = False
    monitor_thread.join(timeout=2.0)

    print("[Debug] Stopping stream...")
    stream.stop()
    print("[Debug] Done")


if __name__ == "__main__":
    main()
