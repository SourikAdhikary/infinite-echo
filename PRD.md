# PRD: Infinite Echo — Grounded System Document

**Status**: Active, tested end-to-end across R1–R4  
**Last Updated**: 2026-12-16  
**Target Hardware**: Apple M-series (tested on M5 24GB unified memory)  
**Total Codebase**: ~7,138 LOC across 13 Python modules + 449-line Web UI (`pipeline/static/index.html`)

---

## 1. What This Is

Infinite Echo is an autonomous, nonstop AI radio station running locally on Apple Silicon. It generates continuous 48 kHz stereo music with ACE-Step 1.5, plans an evolving show arc via `StationDirector`, delivers Kokoro-82M DJ voiceovers (template or pre-generated Qwen3-4B scripts) ducked over equal-power crossfades (or opt-in VAE latent morphs), exposes a local FastAPI + WebSocket control panel with live listener steering and WAV/MP3 export, and fans out live HTTP audio streams alongside CoreAudio playback.

This document describes the **actual running system**. Every component, flag, and benchmark below matches the current codebase and verified measurements.

---

## 2. Architecture Overview

```
                     +----------------------+
                     |   StationDirector    |
                     | (5-phase arc, BPM,   |
                     |  key, live steering) |
                     +----------+-----------+
                                |
                                v
+--------------------+    +-----+------+    +-----------------------+
|  ACE-Step 1.5 MLX  |--->|  Radio     |--->|  AudioBuffer (48kHz)  |
|  (in-proc or spawn |    |  Scheduler |    |  locked, backpressure,|
|   worker + SHM)    |    |  + Fusion  |    |  playhead + read taps |
+--------------------+    +-----+------+    +----+-------------+----+
                                ^                |             |
+--------------------+          |                v             v
|  DJInterstitial    +----------+         +------+------+ +----+--------------+
|  (template or      |                    | sounddevice | | StreamBroadcastHub|
|   Qwen3-4B +       |                    | CoreAudio   | | /stream.wav & .mp3|
|   Kokoro 48kHz)    |                    +-------------+ +-------------------+
+--------------------+                                             ^
                                                                   |
                                          +------------------------+
                                          | FastAPI + WebSocket UI |
                                          | + Track Exporter       |
                                          +------------------------+
```

### 2.1 Component Inventory

| Module | File | Responsibility | Lines |
|--------|------|----------------|------:|
| Scheduler | `pipeline/scheduler.py` | Broadcast state machine, exact write ordering, async DJ pre-gen, steering & skip | 1,151 |
| MP Music Worker | `pipeline/mp_music_worker.py` | `spawn` process-isolated ACE-Step worker + `SharedMemory` audio/latent IPC | 944 |
| Music Generator | `pipeline/music_gen.py` | ACE-Step 1.5 MLX wrapper, native 48 kHz, VAE encode/decode, memory & MLX-cliff metrics | 731 |
| Stream Sink | `pipeline/stream_sink.py` | Non-blocking `AudioBuffer` read tap, `/stream.wav` & `/stream.mp3` fan-out (`ffmpeg`) | 574 |
| ACE-Step Opts | `pipeline/acestep_optimizations.py` | Instruction-prefix KV cache, prompt LRU, `[Instrumental]` shortcut, adaptive VAE chunking | 566 |
| Web Server | `pipeline/web_server.py` | FastAPI + WebSocket control panel, live steering, skip/like/save endpoints | 564 |
| Station Director | `pipeline/station_director.py` | 5-phase show arc, deduplicated titles, BPM/circle-of-fifths key progression, rotation | 544 |
| Radio Station | `pipeline/radio_station.py` | Main entrypoint, CLI parser, warmup prefill, component wiring | 499 |
| Broadcast | `pipeline/broadcast.py` | Thread-safe 48 kHz ring buffer, playhead tracking, CoreAudio & paced simulated stream | 480 |
| DJ Interstitial | `pipeline/dj_interstitial.py` | Template or Qwen3-4B scripts + Kokoro-82M TTS resampled 24→48 kHz (`soxr`/`scipy`) | 469 |
| Web UI | `pipeline/static/index.html` | Single-page live dashboard (Now Playing, lyrics, 64-bin waveform, Call the DJ, export) | 449 |
| Fusion Engine | `pipeline/fusion_engine.py` | Equal-power crossfade, DJ voiceover bed ducking, contiguous `(n_frames, 64)` VAE morph | 252 |
| Track Exporter | `pipeline/track_exporter.py` | 48 kHz WAV & 192 kbps MP3 export with `mutagen` ID3/WAVE tags + `USLT` lyrics | 201 |
| Lyrics | `pipeline/lyrics.py` | Instrumental/manual/template lyric resolution | 163 |

### 2.2 Broadcast Data Flow

1. **Boot**: Initialize `AudioBuffer` (48 kHz stereo, default 120s capacity, wired with `--min-buffer-seconds`), `BroadcastStream` (or `SimulatedBroadcastStream`), `MusicGenerator` (or `ProcessLookAheadClient` when `--look-ahead --mp-look-ahead` is enabled), `DJInterstitial`, `FusionEngine`, `StationDirector`, `StreamBroadcastHub`, and FastAPI/Uvicorn `WebServerRunner`.
2. **Warmup Prefill** (`prefill_station`): Generates initial track(s) at full `--track-duration` (so `mx.compile` traces the exact production shape once) and commits them through the scheduler's broadcast-order mix path before starting the steady-state loop.
3. **Steady-State Loop**:
   - `StationDirector.next_plan()` produces the next track's title, arc phase, BPM, key, prompt, and lyric plan (incorporating any queued listener steering requests).
   - Music generates either synchronously in-process or asynchronously in the spawned worker process (`SharedMemory` handoff, with epoch invalidation when steering arrives).
   - DJ script text can be pre-generated asynchronously off the critical path while the track renders.
   - Tracks are held in memory until their transition and DJ voiceover are mixed, then written to `AudioBuffer` in strict broadcast order: `[Track A body] → [Crossfade / DJ over ducked bed] → [Track B body]`.
   - `last_track` and `current_track` advance unconditionally on every track (whether or not a DJ break occurred).
   - `BroadcastStream` drains 48 kHz stereo frames to CoreAudio while `StreamBroadcastHub` fans out non-blocking copies to `/stream.wav` and `/stream.mp3` subscribers and `WebServerRunner` pushes playhead-aligned state over `/ws`.

---

## 3. Inference Stack & Audio Pipeline

### 3.1 Music Generation: ACE-Step 1.5 (MLX Native)

| Property | Current Implementation |
|----------|------------------------|
| Model | `acestep-v15-turbo` (2B DiT, 8 steps default) |
| Text Encoder | `Qwen3-Embedding-0.6B` |
| Optional Planner LM | `acestep-5Hz-lm-1.7B` (`PLANNER_MODE_LYRICAL_DEFAULT = False`; opt-in via `--music-use-llm`) |
| Backend | Native MLX (`mx.compile` on DiT + VAE); runtime telemetry detects silent fallback (`mlx_cliff_detected`) |
| Output Format | **48 kHz stereo float32** native (zero music resampling) |
| VAE Hooks | `extract_latents_from_audio()` and `decode_latents()` wired to ACE-Step's 1D waveform VAE |
| Runtime Opts | `install_acestep_optimizations()`: instruction-prefix `DynamicCache` KV cache (with auto-calibration), prompt LRU (`maxsize=16`), `[Instrumental]` shortcut, adaptive MLX VAE chunking (`800` on ≤26 GB hosts, `1536` on >26 GB, OOM fallback to `512`) |

### 3.2 DJ Voice & Script Engine

| Property | Current Implementation |
|----------|------------------------|
| TTS Model | `prince-canuma/Kokoro-82M` via `mlx-audio` |
| TTS Sample Rate | 24 kHz mono → resampled to **48 kHz stereo** via `soxr` (fallback `scipy.signal.resample_poly`) |
| Script Modes | `template` (default, ~0 ms; skips `_load_llm()`) or `llm` (`mlx-community/Qwen3-4B-4bit`, pre-generated asynchronously with `StationDirector` context + time-of-day + steering shout-outs) |
| Delivery | Speed mapped from track mood (`0.9x` calm, `1.0x` neutral, `1.1x` energetic); mixed over music bed via `FusionEngine.mix_dj_over_bed()` |

### 3.3 Broadcast Ring Buffer & Streaming

| Property | Current Implementation |
|----------|------------------------|
| Sample Rate / Format | **48 kHz**, 2 channels, `float32`, 256-frame CoreAudio callback (~5.3 ms) |
| Concurrency | `self._lock` + `threading.Condition` blocking backpressure; thread-safe `available_read()`/`available_write()`/`health()`; even stereo-frame alignment enforced to prevent L/R channel inversion |
| Playhead & Taps | Atomic segment playhead tracking (for accurate UI Now Playing) + non-blocking read taps (`StreamBroadcastHub`) |
| Simulated Stream | `SimulatedBroadcastStream` paces against monotonic `time.perf_counter()` to hold 1.0x real-time drain |
| Network Sinks | `/stream.wav` (48 kHz s16le PCM streaming RIFF header) and `/stream.mp3` (192 kbps via `ffmpeg` with Icecast headers & clean disconnect teardown), bounded per-client queue (`maxsize=64`, drop-oldest) |

### 3.4 What Is NOT in the Stack

| Technology | Status | Notes |
|------------|--------|-------|
| MetalRT | Not integrated | Inert stub in `infra/metalrt_bindings.py` + fallback CLI flag; no `libmetalrt.dylib` integration |
| CosyVoice2 | Not integrated | Inert CLI choice (`cosyvoice_mps`) falls back to mock; Kokoro-82M via `mlx-audio` is used |
| Whisper push-to-talk | Deferred | Live steering uses the Web UI text box (`POST /api/steer`) |
| Gemma 4 26B-A4B | Not used | Exceeds 16 GB budget alongside ACE-Step |
| AudioDriverKit / JAX-MPS | Not used | CoreAudio (`sounddevice`) and native MLX are used directly |

---

## 4. Station Director, Transitions & Web Control Panel

### 4.1 Station Director (`pipeline/station_director.py`)
- Cycles tracks across five phases (`Warmup → Lift → Peak → Afterglow → Late Night`), evolving sonic textures and moods per phase.
- Generates deduplicated titles via phase vocabulary (`derive_track_title()` fallback when `--no-director`), smooth BPM steps clamped to genre bounds, and circle-of-fifths key transitions.
- Supports `instrumental`, `lyrical`, and `mixed` rotation (`--director-rotation`).
- Consumes queued listener steering prompts (`steer(text)`), updating upcoming prompt/mood/theme and providing shout-out context to the DJ.

### 4.2 Fusion & Transitions (`pipeline/fusion_engine.py`)
- **Default (`--transition-mode crossfade`)**: Equal-power overlap crossfade between Track A's tail and Track B's head, with smooth gain ducking (`mix_dj_over_bed`) whenever a DJ voiceover is present.
- **Opt-in (`--transition-mode morph`)**: Contiguous `(n_frames, 64)` latent interpolation (`slerp`/`lerp`) decoded in a single VAE pass via `music.decode_latents()`.

### 4.3 Web UI, Steering & Export (`pipeline/web_server.py`, `pipeline/track_exporter.py`)
- Routes: `GET /`, `GET /api/status`, `WS /ws`, `POST /api/steer`, `POST /api/skip`, `POST /api/like`, `POST /api/save`, plus `/stream.wav` and `/stream.mp3` when `--stream` is enabled.
- Live steering invalidates stale look-ahead worker epochs (`InvalidatedGenerationError`) so requests take effect promptly without waiting out stale queued tracks.
- Track export writes 48 kHz stereo WAV (RIFF/ID3 via `mutagen.wave`) or 192 kbps MP3 (`ffmpeg` + `mutagen.id3`) embedding title, artist, album/arc phase, genre/mood, BPM, key, and `USLT` lyrics.

---

## 5. Measured Performance Benchmarks (M5 24GB)

### 5.1 Lyrical Planner Mode vs. DiT-Only (`bench/vocal_planner_results.md`)

Measured on `acestep-v15-turbo` (MLX DiT + MLX VAE) vs. Planner Mode (`+ acestep-5Hz-lm-1.7B`):

| Mode | Target | Actual | Gen Time | RTF | Peak Mem | Vocal Band | Energy Ratio |
|------|-------:|-------:|---------:|----:|---------:|-----------:|-------------:|
| `dit_only` | 60s | 60.0s | 37.40s | **0.623** | 12.02 GB | -57.5 dB | 7.8 dB |
| `dit_only` | 90s | 90.0s | 55.36s | **0.615** | 12.03 GB | -55.5 dB | 8.1 dB |
| `planner_llm` | 60s | 60.0s | 107.91s | 1.799 | 15.47 GB | -40.7 dB | 14.3 dB |
| `planner_llm` | 90s | 90.0s | 127.07s | 1.412 | 15.49 GB | -39.4 dB | 12.8 dB |

**Decision**: Planner Mode produces clearly stronger vocal formants (`+16–18 dB` vocal band energy, clean sung vocals), but at `RTF = 1.412` on 90s tracks it exceeds the `RTF < 0.8` real-time gate. Therefore `PLANNER_MODE_LYRICAL_DEFAULT = False` and Planner Mode remains opt-in via `--music-use-llm`. (`acestep-v15-base` checkpoint was not present locally; `tests/test_vocals_base_model.py` initializes handlers properly and skips gracefully when absent.)

### 5.2 ACE-Step Runtime Optimizations (`bench/r4_speedup_results.md`)

Measured on `acestep-v15-turbo` (`init_llm=False`, MLX):

| Mode | Target | Gen Time | RTF | Text Cond | VAE Decode | VAE Chunk | Peak Mem |
|------|-------:|---------:|----:|----------:|-----------:|----------:|---------:|
| Baseline | 30s | 37.46s | 1.249 | 0.074s | 6.04s | 512 | 11.32 GB |
| Optimized | 30s | 36.77s | **1.226** | 0.060s | **5.16s** | 800 | 14.57 GB |
| Baseline | 60s | 47.15s | **0.786** | 0.079s | 7.21s | 512 | 12.02 GB |
| Optimized | 60s | 54.69s | 0.911 | 0.082s | 7.96s | 800 | 15.11 GB |

---

## 6. Known Constraints & Remaining Gaps

1. **Planner Mode RTF > 1.0**: Singing vocals via `acestep-5Hz-lm-1.7B` currently run at `RTF ~1.41` (90s), so continuous live vocal radio requires either larger pre-buffers, mixed rotation (1 vocal track per several fast instrumentals), or a faster/quantized 5Hz LM.
2. **24GB VAE chunk trade-off on 60s tracks**: On ≤26 GB hosts, `chunk=800` speeds up 30s single-pass decode (`6.04s → 5.16s`) but slightly slows 60s 2-chunk decode (`7.21s → 7.96s`) and raises peak memory (`12.02 → 15.11 GB`) vs. baseline `chunk=512`. Tuning chunk selection by latent length (e.g., `800` for ≤800 frames, `512` for longer tracks on ≤26 GB hosts) is a straightforward follow-up.
3. **Threaded MLX look-ahead remains fragile**: `--look-ahead --no-mp-look-ahead` still faces MLX's non-thread-safe stream registry; process isolation (`--mp-look-ahead`, default) is the supported concurrent path.
4. **Inert legacy backend flags**: `--dj-backend metalrt` and `--tts-backend cosyvoice_mps` remain accepted CLI options that fall back to MLX/mock.
5. **MP3 depends on `ffmpeg`**: `/stream.mp3` and MP3 export require `ffmpeg` on `PATH` (WAV works natively).

---

## 7. CLI Reference

```bash
uv run python pipeline/radio_station.py \
    --music-config acestep-v15-turbo \
    --music-steps 8 \
    --track-duration 60 \
    --song-mode instrumental \
    --director \
    --dj-script-mode template \
    --transition-mode crossfade \
    --buffer-seconds 120 \
    --min-buffer-seconds 30 \
    --web --web-host 127.0.0.1 --web-port 8080 \
    --stream \
    --duration 10
```

| Flag | Default | Description |
|------|---------|-------------|
| `--music-config` | `acestep-v15-turbo` | ACE-Step config (`acestep-v15-turbo`, `acestep-v15-xl`) |
| `--music-backend` / `--music-device` | `mlx` / `mps` | Backend and device selection |
| `--music-use-llm` / `--no-music-llm` | Auto (`False`) | Enable/disable 5Hz LM Planner Mode |
| `--music-checkpoint-dir` | `~/Projects/ACE-Step-1.5/checkpoints` | ACE-Step checkpoint directory |
| `--music-steps` | `8` | DiT inference steps |
| `--track-duration` | `60.0` | Seconds per track (matched during warmup) |
| `--music-prompt` | `"Ambient electronic with soft pads"` | Seed prompt |
| `--song-mode` | `instrumental` | `instrumental`, `lyrical`, or `mixed` |
| `--music-lyrics` / `--vocal-language` / `--lyric-theme` | `None` / `en` / `None` | Manual lyrics, language code, and template theme |
| `--genre` / `--mood` | `ambient` / `calm` | Initial genre and mood seeds |
| `--director` / `--no-director` | `True` | Dynamic `StationDirector` programming |
| `--director-rotation` | `auto` | `auto`, `lyrical`, `instrumental`, or `mixed` |
| `--dj-script-mode` | `template` | `template` or `llm` |
| `--dj-model` / `--dj-mode` | `mlx-community/Qwen3-4B-4bit` / `resident` | DJ LLM model and memory lifecycle |
| `--dj-every-n-tracks` | `1` | DJ break interval |
| `--transition-mode` / `--fusion-duration` | `crossfade` / `3.0` | `crossfade` or `morph`, transition length in seconds |
| `--buffer-seconds` / `--min-buffer-seconds` | `120` / `30.0` | Ring buffer capacity and health threshold |
| `--look-ahead` / `--mp-look-ahead` | `False` / `True` | Background look-ahead and `spawn` worker process isolation |
| `--acestep-opt` / `--no-acestep-opt` | `True` | Prefix KV cache, prompt LRU, and adaptive VAE chunking |
| `--web` / `--web-host` / `--web-port` | `True` / `127.0.0.1` / `8080` | FastAPI + WebSocket control panel |
| `--stream` / `--stream-port` | `True` / `None` | `/stream.wav` & `/stream.mp3` sink (standalone port if `--no-web`) |
| `--saved-dir` | `outputs/saved` | Directory for exported WAV/MP3 tracks |
| `--audio-backend` | `sounddevice` | `sounddevice` or `simulated` |
| `--duration` / `--profile` / `--mock-music` | `None` / `False` / `False` | Runtime limit (minutes), profiling report, mock generator |

---

## 8. Verification Suite

- `tests/test_lyrics.py` — Lyric resolution and deterministic template generation
- `tests/test_r1_broadcast_core.py` — 48 kHz buffer thread-safety/alignment/backpressure, broadcast ordering, crossfade/ducking, telemetry
- `tests/test_r2_station_director.py` — 5-phase arc, BPM/key continuity, deduplicated titles, async DJ pre-generation
- `tests/test_r3_web_ui.py` — FastAPI/WebSocket status, live steering, skip, like, WAV/MP3 ID3/lyrics export
- `tests/test_r4_multiprocess_stream_opt.py` — `spawn` + `SharedMemory` worker, HTTP audio streaming, ACE-Step runtime optimizations
- `tests/test_r1_r4_regressions.py` — Cross-milestone regressions (steering epoch invalidation, SHM cleanup, disconnect teardown)
- `tests/test_integration_mock.py` — End-to-end 48 kHz mock broadcast run (zero underruns)

---

## 9. Changelog

| Date | Milestone | Summary |
|------|-----------|---------|
| 2026-04-28 | v1.0 | Mock music baseline and initial scheduler |
| 2026-04-29 | v2.0 | ACE-Step 1.5 MLX integration (`mx.compile`), zero-underrun playback, threaded look-ahead disabled by default |
| 2026-12-16 | R1–R4 | Broadcast core fixes (ordering, 48 kHz native, hardened buffer, real crossfade/ducking, telemetry), Station Director + vocal Planner Mode benchmarks, FastAPI/WebSocket UI + live steering + WAV/MP3 export, `spawn` + `SharedMemory` look-ahead, HTTP `/stream.wav` & `/stream.mp3`, and ACE-Step runtime optimizations |
