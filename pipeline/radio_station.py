"""
radio_station.py
Main entry point for Infinite Echo -- the nonstop AI radio station.

Wires together all pipeline components:
    - MusicGenerator (ACE-Step 1.5)
    - DJInterstitial (Qwen3-4B + Kokoro TTS)
    - FusionEngine (latent morph)
    - AudioBuffer + BroadcastStream (continuous output)
    - RadioScheduler (state machine)

Usage:
    uv run python pipeline/radio_station.py \
        --music-config acestep-v15-turbo \
        --dj-model mlx-community/Qwen3-4B-4bit \
        --dj-mode resident

Architecture:
    [MusicGenerator] -> [AudioBuffer] -> [BroadcastStream] -> [Speakers]
              ^                              ^
              |                              |
         [Scheduler] <---- [DJInterstitial]  |
              ^                              |
              |                              |
         [FusionEngine] -> [AudioBuffer] ----+

Dependencies:
    - All pipeline modules
    - sounddevice, numpy
"""

import argparse
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline.broadcast import AudioBuffer, BroadcastStream, SimulatedBroadcastStream
from pipeline.scheduler import RadioScheduler
from pipeline.music_gen import MusicGenerator
from pipeline.dj_interstitial import DJInterstitial
from pipeline.fusion_engine import FusionEngine
from pipeline.scheduler import Track, DJScript
from pipeline.lyrics import resolve_lyrics


def build_station(args):
    """Assemble all components into a working radio station."""

    print("=" * 60)
    print("Infinite Echo v2.0 -- Nonstop AI Radio")
    print("=" * 60)

    # 1. Broadcast output (always running)
    buffer = AudioBuffer(seconds=args.buffer_seconds)
    stream = (
        SimulatedBroadcastStream(buffer)
        if args.audio_backend == "simulated"
        else BroadcastStream(buffer)
    )

    # 2. Music generator (ACE-Step 1.5 2B DiT -- ~6.5GB)
    if args.mock_music:
        import numpy as np
        def mock_gen():
            t = np.linspace(0, args.track_duration, int(args.track_duration * 44100 * 2))
            freq = 220 + (np.random.randint(0, 4) * 110)
            samples = np.sin(2 * np.pi * freq * t).astype(np.float32) * 0.1
            return Track(title=f"Mock {freq}Hz", audio_samples=samples,
                        duration_seconds=args.track_duration, mood=args.mood)
        music = type('MockMusic', (), {
            'generate': lambda self, prompt, duration_seconds, **kwargs: (mock_gen(), None),
            'decode_latents': lambda self, latents: np.zeros(44100 * 2 * 3, dtype=np.float32),
            'extract_latents_from_audio': lambda self, audio: np.random.randn(128, 64).astype(np.float32),
            'unload': lambda self: None,
            '_initialized': False,
        })()
    else:
        music = MusicGenerator(
            config_path=args.music_config,
            backend=args.music_backend,
            device=args.music_device,
            init_llm=args.music_use_llm,
            checkpoint_dir=args.music_checkpoint_dir,
        )

    # 3. DJ interstitial (Qwen3-4B ~2.5GB + Kokoro ~0.3GB)
    # Total resident: ~9.3GB. Leaves ~6.7GB for buffers and overhead.
    dj = DJInterstitial(
        model_path=args.dj_model,
        backend=args.dj_backend,
        tts_backend=args.tts_backend,
        mode=args.dj_mode,
        script_mode=args.dj_script_mode,
    )

    # 4. Fusion transition engine -- connect to ACE-Step VAE
    fusion = FusionEngine(
        vae_decoder=music.decode_latents if music._initialized else None,
        vae_encoder=music.extract_latents_from_audio if music._initialized else None,
        use_mlx=True,
    )

    lyric_track_index = 0

    # 5. Music generator wrapper for scheduler and warmup
    def music_gen_fn(duration_seconds: float | None = None) -> Track:
        nonlocal lyric_track_index
        lyric_track_index += 1
        lyric_plan = resolve_lyrics(
            song_mode=args.song_mode,
            provided_lyrics=args.music_lyrics,
            prompt=args.music_prompt,
            genre=args.genre,
            mood=args.mood,
            vocal_language=args.vocal_language,
            track_index=lyric_track_index,
            lyric_theme=args.lyric_theme,
        )
        if lyric_plan.source != "instrumental":
            print(
                f"[Station] Lyrics mode: {lyric_plan.source}, "
                f"language={lyric_plan.vocal_language}"
            )
        track, metrics = music.generate(
            prompt=args.music_prompt,
            duration_seconds=duration_seconds or args.track_duration,
            genre=args.genre,
            mood=args.mood,
            lyrics=lyric_plan.lyrics,
            instrumental=lyric_plan.instrumental,
            vocal_language=lyric_plan.vocal_language,
            inference_steps=args.music_steps,
        )
        print(f"[Station] Generation metrics: {metrics}")
        return track

    # 6. DJ generator wrapper for scheduler
    def dj_gen_fn(current: Track, next_track: Track) -> DJScript:
        return dj.generate(current, next_track)

    # 7. Fusion wrapper for scheduler
    def fusion_fn(last: Track, next_track: Track):
        return fusion.morph(last, next_track, duration_seconds=args.fusion_duration)

    # 8. Assemble scheduler
    scheduler = RadioScheduler(
        buffer=buffer,
        music_generator=music_gen_fn,
        dj_generator=dj_gen_fn,
        fusion_engine=fusion_fn,
        interstitial_interval_tracks=args.dj_every_n_tracks,
        min_buffer_seconds=args.min_buffer_seconds,
    )

    return scheduler, stream, music, dj


def main():
    parser = argparse.ArgumentParser(description="Infinite Echo -- Nonstop AI Radio")

    # Music generation (ACE-Step 1.5)
    parser.add_argument("--music-config", default="acestep-v15-turbo",
                        help="ACE-Step config name (acestep-v15-turbo, acestep-v15-xl)")
    parser.add_argument("--music-backend", default="mlx", choices=["mlx", "mps", "cpu"])
    parser.add_argument("--music-device", default="mps", choices=["mps", "cpu"])
    parser.add_argument("--music-use-llm", action="store_true", default=False,
                        help="Use CoT LLM for music generation (slower, higher quality)")
    parser.add_argument("--no-music-llm", action="store_false", dest="music_use_llm",
                        help="Disable CoT LLM for music generation (faster turbo mode)")
    parser.add_argument("--music-checkpoint-dir", default=None,
                        help="Directory for ACE-Step checkpoints")
    parser.add_argument("--mock-music", action="store_true",
                        help="Use mock music generator (skip ACE-Step, no download)")
    parser.add_argument("--track-duration", type=float, default=60.0, help="Seconds per track")
    parser.add_argument("--music-prompt", default="Ambient electronic with soft pads",
                        help="Generation prompt")
    parser.add_argument("--song-mode", default="instrumental", choices=["instrumental", "lyrical"],
                        help="Generate instrumental tracks or lyrical/vocal songs")
    parser.add_argument("--music-lyrics", default=None,
                        help="Lyrics for lyrical mode. If omitted, template lyrics are generated.")
    parser.add_argument("--vocal-language", default="en",
                        help="ACE-Step vocal language code for lyrical mode, e.g. en, zh, ja")
    parser.add_argument("--lyric-theme", default=None,
                        help="Optional theme used by generated template lyrics")
    parser.add_argument("--music-steps", type=int, default=8,
                        help="DiT inference steps (8=turbo, 50=quality)")
    parser.add_argument("--genre", default="ambient")
    parser.add_argument("--mood", default="calm")

    # DJ (Qwen3-4B is the largest that fits alongside ACE-Step in 16GB)
    parser.add_argument("--dj-model", default="mlx-community/Qwen3-4B-4bit",
                        help="Path or HF repo for DJ LLM")
    parser.add_argument("--dj-backend", default="mlx", choices=["metalrt", "mlx"])
    parser.add_argument("--dj-mode", default="resident", choices=["resident", "swappable"])
    parser.add_argument("--tts-backend", default="mlx", choices=["metalrt", "mlx", "cosyvoice_mps"])
    parser.add_argument("--dj-script-mode", default="template", choices=["llm", "template"],
                        help="DJ script generation mode (template=fast, llm=slow but dynamic)")
    parser.add_argument("--dj-every-n-tracks", type=int, default=1, help="DJ break every N tracks")

    # Fusion
    parser.add_argument("--fusion-duration", type=float, default=3.0, help="Transition length in seconds")

    # Buffer (kept small to preserve 16GB budget)
    parser.add_argument("--buffer-seconds", type=int, default=120, help="Ring buffer size (seconds)")
    parser.add_argument("--min-buffer-seconds", type=float, default=30.0, help="Minimum safe buffer level")

    # Runtime
    parser.add_argument("--duration", type=int, help="Run for N minutes then exit")
    parser.add_argument("--profile", action="store_true", help="Enable memory/thermal profiling")
    parser.add_argument("--audio-backend", default="sounddevice", choices=["sounddevice", "simulated"],
                        help="Audio output backend. Use simulated for headless/logging runs.")
    parser.add_argument("--look-ahead", action=argparse.BooleanOptionalAction, default=False,
                        help="Generate future tracks in a background worker (default: False; MLX threading is fragile)")

    args = parser.parse_args()

    scheduler, stream, music, dj = build_station(args)

    # Pre-fill buffer BEFORE starting broadcast stream (avoids initial underruns)
    print("[Station] Pre-filling buffer with 2 tracks...")
    track1 = scheduler.music_generator(duration_seconds=min(args.track_duration, 30.0))
    scheduler.buffer.write(track1.audio_samples)
    scheduler.current_track = track1
    print(f"[Station] Track 1 ready: {track1.title}")

    track2 = scheduler.music_generator(duration_seconds=min(args.track_duration, 30.0))
    scheduler.buffer.write(track2.audio_samples)
    scheduler.next_track = track2
    print(f"[Station] Track 2 ready: {track2.title}")
    print(f"[Station] Total buffer pre-filled: {scheduler.buffer.health().fill_seconds:.1f}s")

    # Start broadcast stream NOW that buffer is full
    stream.start()

    # Start scheduler in main thread for MLX compatibility
    scheduler.start(threaded=False, look_ahead=args.look_ahead)

    # Monitoring thread (only reads buffer health, no MLX)
    monitor_running = True
    def monitor():
        start_time = time.time()
        while monitor_running:
            health = scheduler.buffer.health()
            status = f"[Monitor] State: {scheduler.state.value:12s} | Buffer: {health.fill_seconds:5.1f}s | Underruns: {health.total_underruns:3d} | Tracks: {scheduler.track_count:3d}"
            print(f"\r{status}", end="", flush=True)

            if args.duration and (time.time() - start_time) > args.duration * 60:
                print("\n[Station] Duration limit reached.")
                scheduler.stop()
                break

            if not scheduler.is_healthy:
                print("\n[Station] WARNING: Station unhealthy!")

            time.sleep(1.0)

    monitor_thread = threading.Thread(target=monitor, daemon=True)
    monitor_thread.start()

    try:
        scheduler.run()
    except KeyboardInterrupt:
        print("\n[Station] Shutting down...")

    finally:
        monitor_running = False
        monitor_thread.join(timeout=2.0)
        scheduler.stop()
        stream.stop()
        music.unload()
        if args.profile:
            print("[Station] Profiling report:")
            print(f"  State transitions: {len(scheduler.state_changes)}")
            print(f"  Final buffer: {scheduler.buffer.health()}")

        print("[Station] Goodbye.")


if __name__ == "__main__":
    main()
