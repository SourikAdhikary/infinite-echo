# Infinite Echo v2.0

Autonomous nonstop AI radio station running entirely on Apple Silicon. No cloud. No API keys. Just an infinite stream of AI-generated music with a DJ that never sleeps.

## What It Does

Infinite Echo generates a continuous radio broadcast on your Mac:

- **AI Music Generation** — ACE-Step 1.5 (2B DiT) generates 30-60s instrumental tracks in real time via native MLX
- **DJ Interstitials** — A synthetic DJ introduces each track, comments on the vibe, and bridges transitions using Kokoro TTS
- **Gapless Playback** — A look-ahead scheduler pre-generates tracks so the stream never drops, even when generation takes 25s for a 30s track
- **Fusion Transitions** — Latent-space morphing between tracks (when enabled) for smooth crossfades
- **Zero Underruns** — After a 2-track warmup, the buffer grows continuously. No silence, no stutter.

## Architecture

```
                    +------------------+
                    |   ACE-Step 1.5   |
                    |  (MLX, compiled) |
                    +--------+---------+
                             |
                             v
+----------------+     +-----+------+     +----------------+
|  DJ Script +   |     |   Audio    |     |  SoundDevice   |
|  Kokoro TTS    +---->|   Buffer   +---->|  (speakers)    |
+----------------+     +-----+------+     +----------------+
                             ^
                             |
                    +--------+---------+
                    | RadioScheduler   |
                    | (look-ahead gen) |
                    +------------------+
```

## Project Structure

```
infinite-echo/
├── pipeline/
│   ├── radio_station.py      # Main entry point
│   ├── scheduler.py           # State machine + look-ahead generation
│   ├── music_gen.py           # ACE-Step 1.5 wrapper
│   ├── dj_interstitial.py     # DJ script generation + TTS
│   ├── fusion_engine.py       # Latent morph transitions
│   └── broadcast.py           # Ring buffer + audio output
├── bench/                     # Benchmarks
├── tests/                     # Unit tests
├── IMPROVEMENT_PLAN.md        # Performance roadmap
└── pyproject.toml
```

## Hardware Requirements

| Spec | Minimum | Recommended |
|------|---------|-------------|
| Chip | Apple M3 | Apple M5 (24GB) |
| RAM | 16GB unified | 24GB unified |
| Storage | 10GB | 20GB (for models) |

**Tested on**: Apple M5 (24GB unified memory) with macOS.

**Memory Budget (24GB)**:

| Component | Memory |
|-----------|--------|
| ACE-Step 1.5 DiT + VAE | ~6.5 GB |
| Qwen3-Embedding-0.6B (text encoder) | ~0.6 GB |
| Qwen3-4B 4-bit (DJ LLM, optional) | ~2.5 GB |
| Kokoro-82M (TTS) | ~0.3 GB |
| Audio buffers + overhead | ~2.5 GB |
| **Total (template DJ mode)** | **~10 GB** |
| **Total (LLM DJ mode)** | **~12.5 GB** |

## Installation

### 1. Clone and enter the repo

```bash
cd ~/Projects/infinite-echo
```

### 2. Set up Python environment (using `uv`)

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install -e ".[mlx,dev]"
```

### 3. Install ACE-Step 1.5

ACE-Step manages its own dependencies. Clone and set it up alongside:

```bash
cd ~/Projects
git clone https://github.com/YourFork/ACE-Step-1.5.git  # or your fork
cd ACE-Step-1.5
uv sync
```

Download the checkpoints (`acestep-v15-turbo`, `vae`, `Qwen3-Embedding-0.6B`) into `~/Projects/ACE-Step-1.5/checkpoints/`.

### 4. Install Kokoro TTS (for DJ voice)

```bash
uv pip install kokoro-onnx soundfile
```

Download Kokoro weights (e.g. `kokoro-v0_19.onnx`) into the project root or specify path via `--kokoro-voice-path`.

## Quick Start

### Basic run (template DJ — fastest, recommended)

```bash
uv run python pipeline/radio_station.py \
    --music-config acestep-v15-turbo \
    --music-steps 8 \
    --track-duration 30 \
    --dj-script-mode template \
    --duration 10
```

This starts the station, pre-generates 2 tracks (60s buffer), and broadcasts for 10 minutes.

### Lyrical/vocal songs

ACE-Step can generate vocal songs when lyrics are provided. Infinite Echo defaults to
instrumental mode, but lyrical mode can use either manual lyrics or local template lyrics.

Manual lyrics:

```bash
uv run python pipeline/radio_station.py \
    --song-mode lyrical \
    --music-prompt "dreamy synthpop song with soft female vocals, 90 BPM, emotional chorus" \
    --music-lyrics "[Verse 1]
City lights are fading slow
I hear your voice in the afterglow

[Chorus]
We keep running through the night
Holding echoes, chasing light" \
    --vocal-language en \
    --track-duration 90
```

Auto-template lyrics:

```bash
uv run python pipeline/radio_station.py \
    --song-mode lyrical \
    --music-prompt "late-night synthpop with intimate vocals and a wide chorus" \
    --lyric-theme "after hours in the city" \
    --vocal-language en \
    --track-duration 90
```

### With LLM DJ (slower but more dynamic scripts)

```bash
uv run python pipeline/radio_station.py \
    --music-config acestep-v15-turbo \
    --music-steps 8 \
    --track-duration 30 \
    --dj-script-mode llm \
    --dj-model mlx-community/Qwen3-4B-4bit \
    --duration 10
```

### Key Arguments

| Flag | Default | Description |
|------|---------|-------------|
| `--music-config` | `acestep-v15-turbo` | ACE-Step config name |
| `--music-steps` | 8 | DiT inference steps (8=turbo, 50=quality) |
| `--track-duration` | 30.0 | Seconds per track |
| `--music-prompt` | `"Ambient electronic with soft pads"` | Generation prompt |
| `--song-mode` | `instrumental` | `instrumental` or `lyrical` |
| `--music-lyrics` | — | Manual lyrics for lyrical mode; omitted means generated template lyrics |
| `--vocal-language` | `en` | ACE-Step vocal language code for lyrical songs |
| `--lyric-theme` | — | Theme for generated template lyrics |
| `--dj-script-mode` | `template` | `template` (fast) or `llm` (dynamic) |
| `--dj-every-n-tracks` | 1 | DJ break every N tracks |
| `--fusion-duration` | 3.0 | Transition length in seconds |
| `--buffer-seconds` | 120 | Ring buffer size |
| `--duration` | — | Run for N minutes then exit |
| `--look-ahead` / `--no-look-ahead` | `--no-look-ahead` | Generate future tracks in a background worker (fragile on MLX) |
| `--audio-backend` | `sounddevice` | Use `simulated` for headless logging runs |
| `--mock-music` | — | Use mock generator (no ACE-Step, for testing) |

## How the Look-Ahead Scheduler Works

The core trick: **hide generation latency inside playback time**.

1. **Warmup phase** (before audio starts):
   - Generate Track 1 (~25s) → write to buffer
   - Generate Track 2 (~25s) → write to buffer
   - Buffer now holds 60s of audio

2. **Broadcast starts** — speakers begin draining the buffer

3. **While Track 1 plays** (~30s), the scheduler generates Track 3
   - Text conditioning: ~6s
   - DiT diffusion (8 steps, compiled): ~2s
   - VAE decode: ~5s
   - Total: ~26s for 30s of audio → RTF ≈ 0.87

4. **Buffer health**: Because we started with 60s and generation takes 26s, the buffer **grows** over time. After 5 tracks, the buffer holds ~80s of audio. Zero underruns.

## Performance Benchmarks (M5 24GB)

| Metric | Value |
|--------|-------|
| DiT 8-step (compiled MLX) | ~2.0s |
| VAE decode (tiled) | ~4.8s |
| Text conditioning | ~6-7s |
| **Total generation (30s track)** | **~25-28s** |
| **RTF (after warmup)** | **~0.85-0.93** |
| DJ script (template mode) | 0.0s |
| DJ script (LLM mode) | ~8-10s |
| TTS (Kokoro) | ~1s |
| **Buffer underruns** | **0** |

## Optimization Flags

| Flag | What it does |
|------|-------------|
| `--music-steps 8` | Turbo mode. Fastest. Quality is still good for ambient/electronic. |
| `--dj-script-mode template` | Skip the LLM entirely for DJ scripts. Instant. |
| `--no-music-llm` | Disable Chain-of-Thought LLM for music prompts. Saves memory and time. |
| `--mock-music` | Bypass ACE-Step entirely. Use for testing scheduler/DJ logic. |

## State Machine

The scheduler runs through these states continuously:

```
IDLE → GENERATING → PLAYING → INTERSTITIAL → FUSION → GENERATING → ...
```

- **GENERATING**: Pull a pre-generated track from the queue, or generate synchronously if the queue is empty
- **PLAYING**: Track is broadcasting; decide if DJ break is needed
- **INTERSTITIAL**: Generate DJ voiceover and inject into buffer
- **FUSION**: Compute latent-space transition between tracks
- **EMERGENCY**: Buffer critically low — inject silence and force generation (never hit in normal operation)

## Known Limitations

1. **MLX threading**: Look-ahead generation runs in a background worker by default. The worker initializes its own MLX stream because MLX streams are thread-local. If worker generation repeatedly fails, the scheduler falls back to synchronous generation and logs the failure.

2. **Text conditioning is the bottleneck**: The Qwen3-Embedding text encoder takes ~6-7s per track. This is the single largest opportunity for optimization (caching, faster encoder, or prompt reuse).

3. **Tiled VAE**: ACE-Step uses tiled VAE decode to save VRAM. On 24GB, non-tiled decode might be possible and would save ~3s. Not yet enabled.

4. **Same prompt reuse**: Currently every track uses the same `--music-prompt`. Per-track prompt variation requires either LLM CoT (slower) or a prompt roulette system.

## Roadmap

See `IMPROVEMENT_PLAN.md` for the full roadmap. Next priorities:

1. **Text embedding cache** — Cache Qwen embeddings for repeated prompts. Cuts 6-7s to ~0s.
2. **Non-tiled VAE** — For 24GB systems, disable tiling. Saves ~3s.
3. **48kHz native streaming** — Eliminate 44.1kHz resample overhead.
4. **Prompt roulette** — Pre-computed prompt variations without LLM latency.
5. **Gemma 4 integration** — For DJ reasoning (when memory allows, or with model swapping).

## Troubleshooting

### "RuntimeError: There is no Stream(gpu, 0) in current thread"
This happens if MLX generation is called from a thread without an initialized MLX stream. The look-ahead worker initializes a GPU stream on startup. If your ACE-Step build still has thread-safety issues, run with `--no-look-ahead` to fall back to main-thread generation.

### High RTF (> 1.0) on first track
Expected. MLX `mx.compile` needs a warmup pass. The second track and onward hit the compiled path (~2s DiT vs ~16s on first call).

### No audio output
Check that `sounddevice` can see your output device:
```python
import sounddevice as sd
print(sd.query_devices())
```

### "Station unhealthy" warnings during GENERATING
This is normal in older versions. The health check now correctly allows buffer levels > 5s during generation. Update to the latest commit.

## License

MIT

## Credits

- **ACE-Step 1.5** — Music generation model
- **Qwen3** — Text embedding and DJ reasoning
- **Kokoro** — Lightweight TTS
- **MLX** — Apple's machine learning framework
