# Infinite Echo v2.0

Autonomous nonstop AI radio station for Apple Silicon.

## Architecture

```
[MusicGenerator: LeVo] -> [AudioBuffer] -> [BroadcastStream] -> [Speakers]
              ^                              ^
              |                              |
         [Scheduler] <---- [DJInterstitial]  |
              ^                              |
              |                              |
         [FusionEngine] -> [AudioBuffer] ----+
```

## Project Structure

```
infinite-echo/
  infra/
    metalrt_bindings.py      # Python ctypes wrapper for libmetalrt.dylib
  pipeline/
    broadcast.py             # Ring buffer + continuous audio output
    scheduler.py             # Radio state machine
    music_gen.py             # LeVo music generation
    dj_interstitial.py       # DJ script + TTS synthesis
    fusion_engine.py         # Latent morph transitions
    radio_station.py         # Main entry point
  bench/
    levo_bench.py            # LeVo generation speed + memory
    dj_quality_bench.py      # DJ script quality across models
    stt_bench.py             # MetalRT vs mlx-whisper (for call-ins)
    tts_bench.py             # MetalRT Kokoro vs CosyVoice2 MPS
    llm_bench.py             # MetalRT vs mlx-lm
  docs/
    DEEP_DIVE_METALRT_SPRINT.md   # Full technical document with sources
  tests/
  pyproject.toml
```

## Memory Budget

Infinite Echo runs within a **16GB total memory ceiling** on your 24GB M5:

| Component | Memory |
|-----------|--------|
| LeVo base-new (music) | ~10 GB |
| Qwen3-4B 4-bit (DJ brain) | ~2.5 GB |
| Kokoro-82M (TTS) | ~0.3 GB |
| Audio buffers + overhead | ~2.5 GB |
| **Headroom** | **~0.7 GB** |

Gemma 4 26B-A4B (~15GB) and LeVo large (~22GB) are **impossible** under this
constraint. All models stay resident simultaneously -- no hot-swapping.

## Quick Start

1. Install MetalRT via RCLI:
   ```bash
   rcli setup
   ```

2. Install Python dependencies:
   ```bash
   uv pip install -e ".[mlx,dev]"
   ```

3. Run the radio station:
   ```bash
   uv run python pipeline/radio_station.py \
       --music-model ~/models/levo2 \
       --dj-model ~/models/Qwen3-4B-4bit \
       --dj-mode resident
   ```

## Sprint Goal

Validate local nonstop broadcast on M5 24GB.
Target: LeVo generates faster than real-time, DJ interstitials inject
seamlessly, zero buffer underruns over a 30-minute stress test.

## Key Document

Read `docs/DEEP_DIVE_METALRT_SPRINT.md` for the full technical analysis,
including benchmark sources, memory budget, risk register, and model
scheduling strategy.
