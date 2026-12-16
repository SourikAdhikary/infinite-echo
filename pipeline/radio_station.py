"""
radio_station.py
Main entry point for Infinite Echo -- the nonstop AI radio station.

Wires together all pipeline components:
    - MusicGenerator (ACE-Step 1.5, native 48kHz stereo)
    - DJInterstitial (Qwen3-4B + Kokoro TTS, 48kHz stereo)
    - FusionEngine (equal-power crossfade + DJ ducking default; VAE latent morph opt-in)
    - AudioBuffer + BroadcastStream / SimulatedBroadcastStream
    - RadioScheduler (state machine)
"""

import argparse
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline.broadcast import (
    AudioBuffer,
    BroadcastStream,
    CHANNELS,
    DTYPE,
    SAMPLE_RATE,
    SimulatedBroadcastStream,
)
from pipeline.dj_interstitial import DJInterstitial
from pipeline.fusion_engine import FusionEngine
from pipeline.lyrics import resolve_lyrics
from pipeline.mp_music_worker import ProcessLookAheadClient
from pipeline.music_gen import MusicGenerator, PLANNER_MODE_LYRICAL_DEFAULT, derive_track_title
from pipeline.scheduler import DJScript, GenerationMetrics, RadioScheduler, Track
from pipeline.station_director import StationDirector
from pipeline.stream_sink import StreamBroadcastHub, StreamServerRunner
from pipeline.web_server import WebServerRunner, create_app


def build_station(args):
    """Assemble all components into a working radio station."""

    print("=" * 60)
    print("Infinite Echo v2.0 -- Nonstop AI Radio")
    print("=" * 60)

    # 1. Broadcast output (48kHz stereo, wired with min_buffer_seconds)
    buffer = AudioBuffer(
        seconds=args.buffer_seconds,
        sample_rate=SAMPLE_RATE,
        channels=CHANNELS,
        min_buffer_seconds=args.min_buffer_seconds,
    )
    stream = (
        SimulatedBroadcastStream(buffer)
        if args.audio_backend == "simulated"
        else BroadcastStream(buffer)
    )

    # 2. Music generator (ACE-Step 1.5 -- single-load MP worker when look-ahead + mp-look-ahead)
    director_rotation = getattr(args, "director_rotation", "auto")
    effective_rotation = args.song_mode if director_rotation == "auto" else director_rotation
    if args.music_use_llm is not None:
        init_llm = bool(args.music_use_llm)
    elif args.song_mode in ("lyrical", "mixed") or effective_rotation in ("lyrical", "mixed"):
        init_llm = PLANNER_MODE_LYRICAL_DEFAULT
    else:
        init_llm = False
    use_mp_worker = bool(getattr(args, "look_ahead", False)) and bool(
        getattr(args, "mp_look_ahead", True)
    )
    acestep_opt = bool(getattr(args, "acestep_opt", True))

    if use_mp_worker:
        print(
            "[Station] Initializing isolated ProcessLookAheadClient "
            f"(use_mock={args.mock_music}, acestep_opt={acestep_opt})..."
        )
        music = ProcessLookAheadClient(
            config_path=args.music_config,
            backend=args.music_backend,
            device=args.music_device,
            init_llm=init_llm,
            checkpoint_dir=args.music_checkpoint_dir,
            enable_acestep_opt=acestep_opt,
            use_mock=bool(args.mock_music),
            default_prompt=args.music_prompt,
            default_duration=args.track_duration,
        )
    elif args.mock_music:
        import numpy as np

        def mock_gen(prompt: str, duration_seconds: float, **kwargs):
            n_frames = max(1, int(round(duration_seconds * SAMPLE_RATE)))
            t = np.linspace(0, duration_seconds, n_frames, endpoint=False, dtype=DTYPE)
            freq = 220 + (np.random.randint(0, 4) * 110)
            mono = np.sin(2 * np.pi * freq * t).astype(DTYPE) * 0.1
            samples = np.repeat(mono[:, None], CHANNELS, axis=1).ravel()
            title = kwargs.get("title") or derive_track_title(
                prompt, genre=kwargs.get("genre"), mood=kwargs.get("mood")
            )
            track = Track(
                title=title,
                audio_samples=samples,
                duration_seconds=len(samples) / (SAMPLE_RATE * CHANNELS),
                mood=kwargs.get("mood") or args.mood,
                genre=kwargs.get("genre") or args.genre,
                bpm=kwargs.get("bpm"),
                keyscale=kwargs.get("keyscale") or None,
                lyrics=kwargs.get("lyrics"),
                prompt=prompt,
                vocal_language=kwargs.get("vocal_language", "unknown"),
                instrumental=bool(kwargs.get("instrumental", True)),
                arc_phase=kwargs.get("arc_phase"),
            )
            metrics = GenerationMetrics(
                duration_seconds=track.duration_seconds,
                generation_time_seconds=0.01,
                rtf=0.001,
                peak_memory_gb=0.0,
                active_backend="mock",
                vae_backend="mock",
            )
            return track, metrics

        music = type("MockMusic", (), {
            "generate": lambda self, prompt, duration_seconds, **kwargs: mock_gen(
                prompt, duration_seconds, **kwargs
            ),
            "decode_latents": lambda self, latents: np.zeros(SAMPLE_RATE * CHANNELS * 3, dtype=DTYPE),
            "extract_latents_from_audio": lambda self, audio, edge_seconds=None: np.random.randn(128, 64).astype(np.float32),
            "unload": lambda self: None,
            "_initialized": False,
        })()
    else:
        music = MusicGenerator(
            config_path=args.music_config,
            backend=args.music_backend,
            device=args.music_device,
            init_llm=init_llm,
            checkpoint_dir=args.music_checkpoint_dir,
            enable_acestep_opt=acestep_opt,
        )

    # 3. DJ interstitial
    dj = DJInterstitial(
        model_path=args.dj_model,
        backend=args.dj_backend,
        tts_backend=args.tts_backend,
        mode=args.dj_mode,
        script_mode=args.dj_script_mode,
    )

    # 4. Fusion transition engine -- connect to ACE-Step VAE when initialized
    fusion = FusionEngine(
        vae_decoder=music.decode_latents if music._initialized else None,
        vae_encoder=music.extract_latents_from_audio if music._initialized else None,
        use_mlx=True,
    )

    use_director = getattr(args, "director", True)
    director = (
        StationDirector(
            base_prompt=args.music_prompt,
            genre=args.genre,
            mood=args.mood,
            song_mode=args.song_mode,
            director_rotation=director_rotation,
            vocal_language=args.vocal_language,
            provided_lyrics=args.music_lyrics,
            lyric_theme=args.lyric_theme,
        )
        if use_director
        else None
    )

    lyric_track_index = 0

    # 5. Music generator wrapper for scheduler and warmup
    def music_gen_fn(duration_seconds: float | None = None) -> Track:
        nonlocal lyric_track_index
        if director is not None:
            plan = director.next_plan()
            if not plan.instrumental:
                print(
                    f"[Station] Director track {plan.track_index} ({plan.arc_phase}): "
                    f"'{plan.title}' | {plan.bpm} BPM {plan.keyscale} | lyrical ({plan.vocal_language})"
                )
            else:
                print(
                    f"[Station] Director track {plan.track_index} ({plan.arc_phase}): "
                    f"'{plan.title}' | {plan.bpm} BPM {plan.keyscale} | instrumental"
                )
            track, metrics = music.generate(
                prompt=plan.prompt,
                duration_seconds=duration_seconds or args.track_duration,
                genre=plan.genre,
                mood=plan.mood,
                title=plan.title,
                bpm=plan.bpm,
                keyscale=plan.keyscale,
                lyrics=plan.lyrics,
                instrumental=plan.instrumental,
                vocal_language=plan.vocal_language,
                arc_phase=plan.arc_phase,
                inference_steps=args.music_steps,
                use_llm=args.music_use_llm,
            )
            print(f"[Station] Generation metrics: {metrics}")
            return track

        lyric_track_index += 1
        effective_mode = effective_rotation
        if effective_mode == "mixed":
            effective_mode = "instrumental" if (lyric_track_index % 3 == 0) else "lyrical"
        lyric_plan = resolve_lyrics(
            song_mode=effective_mode,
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
            use_llm=args.music_use_llm,
        )
        print(f"[Station] Generation metrics: {metrics}")
        return track

    # 6. DJ generator wrapper for scheduler (forwards optional rich-context kwargs)
    def dj_gen_fn(current: Track, next_track: Track, **kwargs) -> DJScript:
        return dj.generate(current, next_track, **kwargs)

    # 7. Fusion wrapper for opt-in morph mode
    def fusion_fn(last: Track, next_track: Track):
        return fusion.morph(last, next_track, duration_seconds=args.fusion_duration)

    # 8. Assemble scheduler & optional streaming hub
    transition_mode = getattr(args, "transition_mode", "crossfade")
    # In MP look-ahead mode, ACE-Step runs in its own child PID/MLX context, so DJ LLM does not share MLX stream
    mlx_lock = threading.RLock() if (args.dj_script_mode == "llm" and not use_mp_worker) else None
    if use_mp_worker:
        music_gen_fn.is_mp_worker = True  # type: ignore[attr-defined]
        music_gen_fn.invalidate_queue = music.invalidate_queue  # type: ignore[attr-defined]
    scheduler = RadioScheduler(
        buffer=buffer,
        music_generator=music_gen_fn,
        dj_generator=dj_gen_fn,
        fusion_engine=fusion_fn,
        interstitial_interval_tracks=args.dj_every_n_tracks,
        min_buffer_seconds=args.min_buffer_seconds,
        fusion_obj=fusion,
        transition_mode=transition_mode,
        fusion_duration=args.fusion_duration,
        dj_script_preparer=dj.prepare_script,
        director=director,
        mlx_lock=mlx_lock,
    )
    stream_hub = None
    if getattr(args, "stream", True):
        stream_hub = StreamBroadcastHub(sample_rate=SAMPLE_RATE, channels=CHANNELS)
        stream_hub.attach_to_buffer(buffer)
    scheduler.stream_hub = stream_hub  # type: ignore[attr-defined]

    return scheduler, stream, music, dj


def prefill_station(scheduler: RadioScheduler, stream, track_duration: float) -> bool:
    """
    Pre-fill buffer at full track_duration (matching mx.compile warmup duration)
    using scheduler's broadcast-order commit & mix path before starting playback.
    Returns True if stream.start() was already called during prefill.
    """
    print(f"[Station] Pre-filling buffer (warmup duration={track_duration:.1f}s)...")
    stream_started = False

    track1 = scheduler.music_generator(duration_seconds=track_duration)
    if len(track1.audio_samples) > scheduler.buffer.available_write():
        stream.start()
        stream_started = True
    scheduler.commit_initial_track(track1)
    print(f"[Station] Track 1 ready: {track1.title}")

    if scheduler.buffer.available_write() >= len(track1.audio_samples):
        track2 = scheduler.music_generator(duration_seconds=track_duration)
        scheduler.track_count += 1
        dj_script = None
        if (
            scheduler.interstitial_interval > 0
            and scheduler.track_count % scheduler.interstitial_interval == 0
        ):
            director_ctx = scheduler._build_director_context(track1, track2)
            dj_script = scheduler._invoke_dj_generator(
                track1,
                track2,
                director_context=director_ctx,
            )
            scheduler.last_dj_script = dj_script
        scheduler.mix_and_commit_next_track(track2, dj_script=dj_script)
        print(f"[Station] Track 2 ready: {track2.title}")

    print(f"[Station] Total buffer pre-filled: {scheduler.buffer.health().fill_seconds:.1f}s")
    return stream_started


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Infinite Echo -- Nonstop AI Radio")

    # Music generation (ACE-Step 1.5)
    parser.add_argument("--music-config", default="acestep-v15-turbo",
                        help="ACE-Step config name (acestep-v15-turbo, acestep-v15-xl)")
    parser.add_argument("--music-backend", default="mlx", choices=["mlx", "mps", "cpu"])
    parser.add_argument("--music-device", default="mps", choices=["mps", "cpu"])
    parser.add_argument("--music-use-llm", action="store_true", default=None,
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
    parser.add_argument("--song-mode", default="instrumental", choices=["instrumental", "lyrical", "mixed"],
                        help="Generate instrumental tracks, lyrical songs, or mixed rotation")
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
    parser.add_argument("--director", action=argparse.BooleanOptionalAction, default=True,
                        help="Enable StationDirector dynamic show arc & titles (default: True)")
    parser.add_argument("--director-rotation", default="auto",
                        choices=["auto", "lyrical", "instrumental", "mixed"],
                        help="StationDirector vocal/instrumental rotation policy (default: auto)")

    # DJ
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
    parser.add_argument("--transition-mode", default="crossfade", choices=["crossfade", "morph"],
                        help="Track transition mode (crossfade=equal-power default, morph=VAE latent morph)")

    # Buffer
    parser.add_argument("--buffer-seconds", type=int, default=120, help="Ring buffer size (seconds)")
    parser.add_argument("--min-buffer-seconds", type=float, default=30.0, help="Minimum safe buffer level")

    # Runtime
    parser.add_argument("--duration", type=int, help="Run for N minutes then exit")
    parser.add_argument("--profile", action="store_true", help="Enable memory/thermal profiling")
    parser.add_argument("--audio-backend", default="sounddevice", choices=["sounddevice", "simulated"],
                        help="Audio output backend. Use simulated for headless/logging runs.")
    parser.add_argument("--look-ahead", action=argparse.BooleanOptionalAction, default=False,
                        help="Generate future tracks in a background worker (default: False)")
    parser.add_argument("--mp-look-ahead", action=argparse.BooleanOptionalAction, default=True,
                        help="Isolate look-ahead music generation in a spawned worker process (default: True)")
    parser.add_argument("--acestep-opt", action=argparse.BooleanOptionalAction, default=True,
                        help="Enable ACE-Step runtime optimizations: prefix KV cache + non-tiled 30-60s VAE decode (default: True)")

    # Web UI, Streaming Output & Track Export
    parser.add_argument("--web", action=argparse.BooleanOptionalAction, default=True,
                        help="Start local FastAPI + WebSocket control panel (default: True)")
    parser.add_argument("--web-host", default="127.0.0.1",
                        help="Bind host for local web UI (default: 127.0.0.1)")
    parser.add_argument("--web-port", type=int, default=8080,
                        help="Bind port for local web UI (default: 8080)")
    parser.add_argument("--stream", action=argparse.BooleanOptionalAction, default=True,
                        help="Enable HTTP /stream.wav & /stream.mp3 audio streaming sink (default: True)")
    parser.add_argument("--stream-port", type=int, default=None,
                        help="Optional standalone streaming port when --no-web is passed (default: None)")
    parser.add_argument("--saved-dir", default="outputs/saved",
                        help="Directory for exported WAV/MP3 tracks (default: outputs/saved)")
    return parser


def main():
    parser = build_arg_parser()
    args = parser.parse_args()

    scheduler, stream, music, dj = build_station(args)

    stream_hub = getattr(scheduler, "stream_hub", None)
    web_runner = None
    stream_runner = None
    if getattr(args, "web", True):
        app = create_app(
            scheduler=scheduler,
            director=scheduler.director,
            saved_dir=Path(getattr(args, "saved_dir", "outputs/saved")),
            stream_hub=stream_hub,
        )
        web_runner = WebServerRunner(
            app=app,
            host=getattr(args, "web_host", "127.0.0.1"),
            port=int(getattr(args, "web_port", 8080)),
        )
        web_runner.start()
        print(f"[Station] Web UI available at http://{web_runner.host}:{web_runner.port}")
        if stream_hub is not None:
            print(f"[Station] Live stream at http://{web_runner.host}:{web_runner.port}/stream.wav")
    elif stream_hub is not None and getattr(args, "stream_port", None):
        stream_runner = StreamServerRunner(
            stream_hub=stream_hub,
            host=getattr(args, "web_host", "127.0.0.1"),
            port=int(args.stream_port),
        )
        stream_runner.start()
        print(f"[Station] Standalone stream at http://{stream_runner.host}:{stream_runner.port}/stream.wav")

    monitor_running = True
    monitor_thread = None

    def monitor():
        start_time = time.time()
        while monitor_running:
            health = scheduler.buffer.health()
            status = (
                f"[Monitor] State: {scheduler.state.value:12s} | "
                f"Buffer: {health.fill_seconds:5.1f}s | "
                f"Underruns: {health.total_underruns:3d} | "
                f"Tracks: {scheduler.track_count:3d}"
            )
            print(f"\r{status}", end="", flush=True)

            if args.duration and (time.time() - start_time) > args.duration * 60:
                print("\n[Station] Duration limit reached.")
                scheduler.stop()
                break

            if not scheduler.is_healthy:
                print("\n[Station] WARNING: Station unhealthy!")

            time.sleep(1.0)

    try:
        stream_started = prefill_station(scheduler, stream, args.track_duration)
        if not stream_started:
            stream.start()

        scheduler.start(threaded=False, look_ahead=args.look_ahead)

        monitor_thread = threading.Thread(target=monitor, daemon=True)
        monitor_thread.start()

        scheduler.run()
    except KeyboardInterrupt:
        print("\n[Station] Shutting down...")
    finally:
        monitor_running = False
        if monitor_thread is not None:
            monitor_thread.join(timeout=2.0)
        scheduler.stop()
        stream.stop()
        if stream_runner is not None:
            stream_runner.stop()
        if stream_hub is not None:
            stream_hub.close()
        if web_runner is not None:
            web_runner.stop()
        music.unload()
        if args.profile:
            print("[Station] Profiling report:")
            print(f"  State transitions: {len(scheduler.state_changes)}")
            print(f"  Final buffer: {scheduler.buffer.health()}")

        print("[Station] Goodbye.")


if __name__ == "__main__":
    main()
