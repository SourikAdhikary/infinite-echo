# Infinite Echo

Autonomous nonstop AI radio station running entirely on Apple Silicon. No cloud. No API keys. Generates an evolving stream of AI music with a synthetic DJ, real crossfades and voiceover ducking, a local web control panel, and live network audio streaming.

## What It Does

- **AI Music Generation** — ACE-Step 1.5 (2B DiT) generates 30–90s instrumental or lyrical tracks in native **48 kHz stereo** via compiled MLX (`mx.compile`), with runtime optimizations (instruction-prefix KV cache + prompt LRU + adaptive non-tiled VAE decode).
- **Station Director** — Drives a 5-phase evolving show arc (`Warmup → Lift → Peak → Afterglow → Late Night`) with deduplicated song titles, smooth BPM continuity, circle-of-fifths key progression, evolving prompts, and instrumental/lyrical/mixed rotation.
- **DJ Interstitials** — Introduces upcoming tracks using template mode (instant) or Qwen3-4B via `mlx-lm` (pre-generated off the critical path) and Kokoro-82M TTS via `mlx-audio`, ducked over the music bed.
- **Seamless Transitions** — Equal-power crossfade with DJ voiceover ducking by default (`--transition-mode crossfade`), plus opt-in contiguous-sequence VAE latent morphing (`--transition-mode morph`).
- **Process-Isolated Look-Ahead** — Optional `--look-ahead` runs ACE-Step in a spawned child process (`--mp-look-ahead`, default on when `--look-ahead` is enabled) transferring audio over `multiprocessing.shared_memory` to avoid MLX thread-local stream crashes.
- **Local Web Control Panel & Live Steering** — FastAPI + WebSocket UI at `http://127.0.0.1:8080` showing Now Playing / Up Next, lyrics, live waveform & buffer gauge, RTF / MLX backend telemetry, "Call the DJ" vibe requests, click-free skip, and WAV/MP3 export with ID3 tags & embedded lyrics.
- **Live HTTP Audio Streaming** — Serves `/stream.wav` (and `/stream.mp3` when `ffmpeg` is installed) alongside `sounddevice` playback so phones, browsers, or local network players can tune in.

## Architecture

```
                     +----------------------+
                     |   StationDirector    |
                     | (arc, BPM/key, steer)|
                     +----------+-----------+
                                |
                                v
+--------------------+    +-----+------+    +----------------------+
|  ACE-Step 1.5 MLX  |--->|  Scheduler |--->|  48kHz AudioBuffer   |
| (in-proc or spawn  |    | & Fusion   |    |  (blocking, aligned) |
|  worker + SHM)     |    | (crossfade |    +----+------------+----+
+--------------------+    |  + ducking)|         |            |
                          +-----+------+         v            v
                                ^         +------+-----+ +----+--------------+
+--------------------+          |         | CoreAudio  | | StreamBroadcastHub|
|  DJ Script +       +----------+         | sounddevice| | /stream.wav & .mp3|
|  Kokoro TTS (48kHz)|                    +------------+ +-------------------+
+--------------------+                                            ^
                                                                  |
                                          +-----------------------+
                                          | FastAPI + WebSocket UI|
                                          |  127.0.0.1:8080       |
                                          +-----------------------+
```

## Project Structure

```
infinite-echo/
├── pipeline/
│   ├── radio_station.py          # Main entry point + CLI wiring
│   ├── scheduler.py              # Broadcast state machine + async DJ prep
│   ├── broadcast.py              # 48kHz thread-safe ring buffer + CoreAudio/simulated stream
│   ├── music_gen.py              # ACE-Step 1.5 wrapper + real memory/MLX-cliff telemetry
│   ├── acestep_optimizations.py  # Prefix KV cache, prompt LRU, adaptive VAE chunking
│   ├── mp_music_worker.py        # Spawned multiprocessing worker + SharedMemory IPC
│   ├── station_director.py       # 5-phase show arc, titles, BPM/key, live steering
│   ├── lyrics.py                 # Instrumental/manual/template lyric resolution
│   ├── dj_interstitial.py        # Template or Qwen3-4B scripts + Kokoro TTS (48kHz)
│   ├── fusion_engine.py          # Equal-power crossfade, DJ ducking, contiguous VAE morph
│   ├── web_server.py             # FastAPI + WebSocket control panel & steering API
│   ├── stream_sink.py            # Non-blocking HTTP /stream.wav & /stream.mp3 fan-out
│   ├── track_exporter.py         # WAV/MP3 track export with mutagen ID3 tags & lyrics
│   └── static/index.html         # Single-page live control panel UI
├── bench/                        # Benchmarks & measured reports (vocal planner, R4 speedups)
├── tests/                        # Unit, integration, and regression tests
├── docs/                         # Historical sprint deep-dives & early ADRs
├── PRD.md                        # Grounded system document
├── IMPROVEMENT_PLAN.md           # Performance roadmap & implementation status
└── pyproject.toml
```

## Hardware Requirements

| Spec | Minimum | Recommended |
|------|---------|-------------|
| Chip | Apple M3 | Apple M5 (24GB) |
| RAM | 16GB unified | 24GB unified |
| Storage | 10GB | 20GB (for models) |

**Tested on**: Apple M5 (24GB unified memory), macOS, Python 3.11.

**Measured Peak Memory (M5 24GB)**:

| Configuration | Measured Peak Memory |
|---------------|----------------------|
| ACE-Step 1.5 turbo (`dit_only`, 60–90s, `chunk=512`) | ~12.0 GB |
| ACE-Step 1.5 turbo (`--acestep-opt`, 30–60s, `chunk=800`) | ~14.6–15.1 GB |
| ACE-Step 1.5 turbo + 5Hz-LM-1.7B Planner Mode (`--music-use-llm`) | ~15.5 GB |
| Optional DJ LLM (`Qwen3-4B-4bit`, `--dj-script-mode llm`) | +~2.5 GB |
| Kokoro-82M TTS (`mlx-audio`) | +~0.3 GB |

## Installation

### 1. Enter the repo and create the Python environment (`uv`)

```bash
cd ~/Projects/infinite-echo
uv venv --python 3.11
source .venv/bin/activate
uv pip install -e ".[mlx,dev]"
```

### 2. Install Kokoro TTS (`mlx-audio`) and optional `ffmpeg`

Infinite Echo synthesizes DJ speech via `mlx-audio` (`prince-canuma/Kokoro-82M`, downloaded automatically from Hugging Face on first run):

```bash
uv pip install mlx-audio
```

For `/stream.mp3` and MP3 track export (WAV streaming and WAV export work without it), ensure `ffmpeg` is installed (`brew install ffmpeg`).

### 3. Install ACE-Step 1.5

Clone ACE-Step alongside this repo (`~/Projects/ACE-Step-1.5`) and sync its dependencies:

```bash
cd ~/Projects
git clone https://github.com/ace-step/ACE-Step-1.5.git
cd ACE-Step-1.5
uv sync
```

Place or download checkpoints (`acestep-v15-turbo`, `vae`, `Qwen3-Embedding-0.6B`, and optionally `acestep-5Hz-lm-1.7B` for Planner Mode) into `~/Projects/ACE-Step-1.5/checkpoints/` (or pass `--music-checkpoint-dir`).

## Quick Start

### Standard live broadcast (Station Director + Web UI + HTTP stream)

```bash
uv run python pipeline/radio_station.py \
    --music-config acestep-v15-turbo \
    --music-steps 8 \
    --track-duration 60 \
    --dj-script-mode template \
    --duration 10
```

Then open `http://127.0.0.1:8080` for the control panel, or play `http://127.0.0.1:8080/stream.wav` (or `/stream.mp3`) in VLC, a browser, or another device on your network (pass `--web-host 0.0.0.0` for LAN access).

### Mock run (no ACE-Step weights required)

```bash
uv run python pipeline/radio_station.py \
    --mock-music \
    --audio-backend simulated \
    --track-duration 15 \
    --duration 2
```

### Process-isolated look-ahead + LLM DJ

```bash
uv run python pipeline/radio_station.py \
    --track-duration 60 \
    --look-ahead \
    --mp-look-ahead \
    --dj-script-mode llm \
    --dj-model mlx-community/Qwen3-4B-4bit
```

### Lyrical / vocal rotation

Template or manual lyrics run with fast DiT-only generation by default; add `--music-use-llm` to enable ACE-Step's 5Hz LM Planner Mode for higher vocal clarity (higher RTF — see benchmarks below):

```bash
uv run python pipeline/radio_station.py \
    --song-mode mixed \
    --music-prompt "late-night synthpop with intimate vocals and a wide chorus" \
    --lyric-theme "after hours in the city" \
    --vocal-language en \
    --track-duration 60 \
    --music-use-llm
```

## Web UI & HTTP API

When `--web` is enabled (default), FastAPI serves on `--web-host`:`--web-port` (`127.0.0.1:8080`):

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | `GET` | Live radio control panel UI |
| `/api/status` | `GET` | Current playhead track, Up Next, lyrics, buffer health, waveform bins, RTF, active backend, steering queue |
| `/ws` | `WebSocket` | Real-time status push stream |
| `/api/steer` | `POST` | Queue a live listener vibe request (`{"text": "rainy jazz piano"}`) with on-air DJ shout-out |
| `/api/skip` | `POST` | Click-free skip to next track |
| `/api/like` | `POST` | Toggle like state on the current or specified track |
| `/api/save` | `POST` | Export track to `--saved-dir` (`outputs/saved`) as WAV or MP3 with ID3 tags & lyrics |
| `/stream.wav` | `GET` | Live 48 kHz stereo PCM WAV audio stream (when `--stream` is enabled) |
| `/stream.mp3` | `GET` | Live 192 kbps MP3 stream with Icecast headers (requires `ffmpeg`) |

To expose streaming without the Web UI, pass `--no-web --stream-port 8081`.

## Key CLI Arguments

| Flag | Default | Description |
|------|---------|-------------|
| `--music-config` | `acestep-v15-turbo` | ACE-Step config name (`acestep-v15-turbo`, `acestep-v15-xl`) |
| `--music-steps` | `8` | DiT inference steps (`8`=turbo, `50`=quality) |
| `--track-duration` | `60.0` | Seconds per track (also used for warmup to avoid `mx.compile` retracing) |
| `--music-prompt` | `"Ambient electronic with soft pads"` | Seed prompt (evolved by `StationDirector` unless `--no-director`) |
| `--song-mode` | `instrumental` | `instrumental`, `lyrical`, or `mixed` |
| `--music-use-llm` / `--no-music-llm` | Auto (`False`) | Enable/disable ACE-Step 5Hz LM Planner Mode |
| `--music-lyrics` | `None` | Manual lyrics for lyrical mode; omitted uses generated template lyrics |
| `--vocal-language` | `en` | ACE-Step vocal language code (e.g. `en`, `zh`, `ja`) |
| `--lyric-theme` | `None` | Theme seed for generated template lyrics |
| `--director` / `--no-director` | `--director` | Enable `StationDirector` 5-phase arc, titles, and BPM/key progression |
| `--director-rotation` | `auto` | `auto`, `lyrical`, `instrumental`, or `mixed` |
| `--dj-script-mode` | `template` | `template` (instant) or `llm` (Qwen3-4B pre-generated off critical path) |
| `--dj-model` | `mlx-community/Qwen3-4B-4bit` | DJ LLM repo or local path |
| `--dj-every-n-tracks` | `1` | DJ break frequency |
| `--transition-mode` | `crossfade` | `crossfade` (equal-power + DJ ducking) or `morph` (VAE latent morph) |
| `--fusion-duration` | `3.0` | Transition overlap length in seconds |
| `--buffer-seconds` | `120` | Ring buffer capacity in seconds (48 kHz stereo) |
| `--min-buffer-seconds` | `30.0` | Minimum healthy buffer threshold |
| `--look-ahead` / `--no-look-ahead` | `--no-look-ahead` | Enable background look-ahead generation |
| `--mp-look-ahead` / `--no-mp-look-ahead` | `--mp-look-ahead` | Use spawned worker process + `SharedMemory` when `--look-ahead` is on |
| `--acestep-opt` / `--no-acestep-opt` | `--acestep-opt` | Prefix KV cache + prompt LRU + adaptive MLX VAE chunking |
| `--web` / `--no-web` | `--web` | Start FastAPI + WebSocket UI (`--web-host`, `--web-port`) |
| `--stream` / `--no-stream` | `--stream` | Enable `/stream.wav` & `/stream.mp3` sink (`--stream-port` if `--no-web`) |
| `--saved-dir` | `outputs/saved` | Export directory for saved WAV/MP3 tracks |
| `--audio-backend` | `sounddevice` | `sounddevice` (CoreAudio) or `simulated` (headless real-time drain) |
| `--duration` | `None` | Run for N minutes then exit |
| `--mock-music` | `False` | Use mock sine generator (no ACE-Step weights needed) |

## Measured Benchmarks (Apple M5 24GB)

Full tables live in [bench/vocal_planner_results.md](bench/vocal_planner_results.md) and [bench/r4_speedup_results.md](bench/r4_speedup_results.md).

### Lyrical vs. DiT-Only (`acestep-v15-turbo`, warm MLX)

| Mode | Duration | Gen Time | RTF | Peak Memory | Notes |
|------|----------|----------|-----|-------------|-------|
| `dit_only` | 60s | 37.40s | **0.623** | 12.02 GB | Real-time sustainable (`RTF < 1.0`) |
| `dit_only` | 90s | 55.36s | **0.615** | 12.03 GB | Real-time sustainable (`RTF < 1.0`) |
| `planner_llm` (`5Hz-lm-1.7B`) | 60s | 107.91s | 1.799 | 15.47 GB | Clean vocals, above real-time |
| `planner_llm` (`5Hz-lm-1.7B`) | 90s | 127.07s | 1.412 | 15.49 GB | Clean vocals; opt-in via `--music-use-llm` |

### Runtime Optimizations (`--acestep-opt`, `acestep-v15-turbo`)

| Mode | Duration | Gen Time | RTF | Text Cond | VAE Decode | VAE Chunk | Peak Memory |
|------|----------|----------|-----|-----------|------------|-----------|-------------|
| Baseline | 30s | 37.46s | 1.249 | 0.074s | 6.04s | 512 | 11.32 GB |
| Optimized | 30s | 36.77s | **1.226** | 0.060s | **5.16s** | 800 | 14.57 GB |
| Baseline | 60s | 47.15s | **0.786** | 0.079s | 7.21s | 512 | 12.02 GB |
| Optimized | 60s | 54.69s | 0.911 | 0.082s | 7.96s | 800 | 15.11 GB |

> On 24GB Macs, `recommended_mlx_vae_chunk_size()` caps the MLX VAE chunk size at `800` (~32s single-pass) to stay under the 16GB budget. For 60s tracks on 24GB systems, passing `--no-acestep-opt` (chunk `512`) currently achieves slightly lower RTF (`0.786` vs `0.911`) and peak memory (`12.02 GB` vs `15.11 GB`).

## Running Tests

```bash
.venv/bin/python -m pytest \
    tests/test_lyrics.py \
    tests/test_r1_broadcast_core.py \
    tests/test_r2_station_director.py \
    tests/test_r3_web_ui.py \
    tests/test_r4_multiprocess_stream_opt.py \
    tests/test_r1_r4_regressions.py -v

# Headless mock broadcast integration run
.venv/bin/python tests/test_integration_mock.py
```

## Troubleshooting

- **MLX threading / silent PyTorch fallback ("MLX Cliff")**: Threaded `--look-ahead --no-mp-look-ahead` is discouraged because MLX's stream registry is not thread-safe. Keep `--mp-look-ahead` (default) when using `--look-ahead`, or leave `--no-look-ahead`. Check the Web UI backend badge or `GenerationMetrics.mlx_cliff_detected` in logs to confirm MLX stayed active.
- **High RTF on the first track**: Expected. `mx.compile` traces the DiT/VAE graph on the first call; warmup runs at full `--track-duration` so steady-state tracks hit the compiled path without retracing.
- **`/stream.mp3` or MP3 export unavailable**: Install `ffmpeg` (`brew install ffmpeg`). `/stream.wav` and WAV export work out of the box without `ffmpeg`.
- **No audio output**: Verify CoreAudio devices via `python -c "import sounddevice as sd; print(sd.query_devices())"`, or use `--audio-backend simulated` for headless runs.

## License

MIT
