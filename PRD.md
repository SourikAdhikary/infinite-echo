# PRD: Infinite Echo v2.0 — Grounded System Document

**Status**: Stable, in production use  
**Last Updated**: 2026-04-29  
**Target Hardware**: Apple M-series (tested on M5 24GB)  
**Total Codebase**: ~1,800 LOC across 7 Python modules  

---

## 1. What This Is

Infinite Echo is an autonomous, nonstop AI radio station that runs entirely on Apple Silicon. It generates music continuously using ACE-Step 1.5, injects a synthetic DJ voice between tracks, and bridges transitions via latent-space morphing. The system is designed to never drop audio: a 2-track warmup creates a 60-second buffer, and track generation (25-28s for 30s audio) is fully hidden inside playback time.

This document describes the **actual running system**, not a wishlist. Every component listed here is in the codebase and has been verified on the target hardware.

---

## 2. Architecture Overview

```
                    +------------------+
                    |  ACE-Step 1.5    |
                    |  (MLX compiled)  |
                    +--------+---------+
                             |
                             v
+----------------+     +-----+------+     +----------------+
|  DJ Script +   |     |   Audio    |     |  sounddevice   |
|  Kokoro TTS    +---->|   Buffer   +---->|  (CoreAudio)   |
+----------------+     +-----+------+     +----------------+
                             ^
                             |
                    +--------+---------+
                    |  RadioScheduler  |
                    |  (state machine) |
                    +------------------+
```

### 2.1 Component Inventory

| Module | File | Responsibility | Lines |
|--------|------|----------------|-------|
| Music Generator | `pipeline/music_gen.py` | ACE-Step 1.5 wrapper, MLX DiT + VAE | 405 |
| DJ Interstitial | `pipeline/dj_interstitial.py` | Script generation (template or LLM) + Kokoro TTS | 378 |
| Scheduler | `pipeline/scheduler.py` | Broadcast state machine + look-ahead queue | 371 |
| Broadcast | `pipeline/broadcast.py` | Ring buffer + sounddevice stream | 229 |
| Fusion Engine | `pipeline/fusion_engine.py` | Latent interpolation (slerp/lerp) | 185 |
| Lyrics | `pipeline/lyrics.py` | Template lyric generation + CLI resolution | 137 |
| Radio Station | `pipeline/radio_station.py` | Main entry, CLI, component wiring | 283 |

### 2.2 Data Flow

```
1. BOOT:
   Load ACE-Step DiT + VAE (~6.5GB) + optional Qwen3-4B (~2.5GB) + Kokoro (~0.3GB)
   → Total resident: ~10GB (template DJ) to ~12.5GB (LLM DJ)

2. WARMUP:
   Generate Track 1 (~25s) → write to AudioBuffer
   Generate Track 2 (~25s) → write to AudioBuffer
   → Buffer now holds ~60s of audio

3. BROADCAST START:
   sounddevice OutputStream opens at 44.1kHz, 256 frames, stereo
   Callback drains buffer every 5.8ms

4. MAIN LOOP (state machine):
   PLAYING track N → decide if DJ break or direct transition
   INTERSTITIAL → generate Kokoro voiceover (~1-2s), write to buffer
   FUSION → compute slerp transition (~3s), write to buffer
   GENERATING → call ACE-Step for track N+1 (~25-28s total)
   → Track N+1 written to buffer. Loop repeats.
```

---

## 3. Inference Stack

### 3.1 Music Generation: ACE-Step 1.5 (MLX Backend)

| | |
|---|---|
| Model | ACE-Step 1.5 2B DiT (turbo config) |
| Text encoder | Qwen3-Embedding-0.6B |
| Optional CoT LLM | Qwen3-4B (disabled by default) |
| Backend | MLX native (not PyTorch MPS fallback) |
| Compilation | `mx.compile` on DiT forward pass + VAE encode/decode |
| Precision | `mlx.core.float32` (no quantization yet) |
| VAE decode | Tiled (always on; non-tiled path not yet enabled) |
| Output | 48kHz stereo float32 → resampled to 44.1kHz via `librosa` |

**Critical path timing (30s track, after warmup)**:

| Stage | Time | Notes |
|-------|------|-------|
| Text conditioning (instruction + caption + lyrics) | ~6-7s | Single biggest bottleneck. No caching yet. |
| DiT diffusion (8 steps, mx.compile) | ~2s | Compiled MLX. First call ~16s, then ~2s. |
| VAE decode (tiled) | ~4-5s | Could drop to ~1-2s if non-tiled for 30s segments. |
| Audio normalization + resample 48→44.1kHz | ~1.5s | `librosa.resample` is CPU-bound. |
| **Total** | **~25-28s** | **RTF ≈ 0.85-0.93** |

### 3.2 DJ Voice: Kokoro via mlx-audio

| | |
|---|---|
| Model | Kokoro-82M (prince-canuma/Kokoro-82M via mlx-audio) |
| Backend | mlx-audio `load_model` + `generate()` |
| Sample rate | 24kHz mono → resampled to 44.1kHz stereo interleaved |
| Speed adjustment | 0.9x for calm, 1.1x for energetic (based on mood) |
| Generation time | ~1-2s per 5-8 word script |

### 3.3 DJ Reasoning (Optional): Qwen3-4B via mlx-lm

| | |
|---|---|
| Model | mlx-community/Qwen3-4B-4bit |
| Backend | mlx-lm `load` + `generate` |
| Mode | Resident (loaded at boot) or swappable (load/unload per track) |
| Script mode | `template` (default, ~0ms) or `llm` (~8-10s) |
| Fallback | If LLM fails, falls back to template |

**Why template is default**: LLM DJ adds ~9s of blocking latency per track. Template mode is instant and uses 10 rotating slot-filled strings.

### 3.4 What Is NOT in the Stack

The following technologies are **not used** in the current system, despite appearing in earlier draft documents:

| Technology | Status | Why Not Used |
|------------|--------|--------------|
| MetalRT | Not used | Third-party closed-source inference engine. No integration exists. |
| CosyVoice2 | Not used | Not integrated. Kokoro is lighter and sufficient for DJ voice. |
| LeVo / SongGeneration | Not used | ACE-Step handles music. No plans to switch. |
| JAX-MPS / jax-metal | Not used | No JAX in the codebase. ACE-Step uses MLX natively. |
| AudioDriverKit 21 | Not used | Uses sounddevice + CoreAudio. DriverKit adds complexity with no clear latency win for this use case. |
| FSQ (Finite Scalar Quantization) | Not used | ACE-Step does not use FSQ. |
| Gemma 4 26B-A4B | Not used | Too large (15GB+ at 4-bit) to fit alongside ACE-Step in 24GB. Qwen3-4B is the practical choice. |
| FastVoice RAG | Not used | No vector search or DJ memory system exists. |
| StableHLO-to-MLX lowering | Not used | No JAX/StableHLO in the pipeline. |

---

## 4. Scheduler & State Machine

### 4.1 States

| State | What happens |
|-------|--------------|
| `IDLE` | Initial state. Transitions to GENERATING immediately. |
| `GENERATING` | Calls `music_generator()` to produce the next track. Writes audio to buffer. |
| `PLAYING` | Track is broadcasting. Decides if DJ interstitial is due. |
| `INTERSTITIAL` | Generates DJ voiceover (template or LLM + Kokoro). Writes to buffer. |
| `FUSION` | Computes latent-space transition (slerp/lerp) between last and next track. |
| `EMERGENCY` | Buffer < 10s. Injects 5s silence and forces generation. Never hit in normal operation. |

### 4.2 Look-Ahead Generation (DISABLED by default)

The scheduler has a background worker thread (`_generation_worker`) that pre-generates tracks into a bounded queue (`maxsize=2`). This was designed to hide generation latency completely.

**Why it is disabled**:
- MLX GPU streams are **thread-local**. Each thread must call `mx.set_default_stream(mx.new_stream(mx.gpu))` on startup.
- Even with proper stream initialization, the worker thread occasionally crashes with `RuntimeError: There is no Stream(gpu, 0) in current thread`.
- When the crash occurs, ACE-Step falls back to PyTorch MPS, which is **~12x slower** on DiT diffusion (22s vs 1.8s).
- The fallback causes buffer drain and nearly triggers underruns.

**Decision**: `--look-ahead` defaults to `False`. Generation runs synchronously in the main scheduler loop. The buffer is pre-filled with 2 tracks at boot, and since generation (~25s) is less than track duration (~30s), the buffer grows over time without needing background workers.

---

## 5. Broadcast System

### 5.1 AudioBuffer

- **Type**: Thread-safe circular buffer (numpy array)
- **Capacity**: 120 seconds × 44.1kHz × 2 channels × 4 bytes = ~42MB
- **Producer**: Scheduler thread writes tracks, DJ segments, fusion transitions
- **Consumer**: sounddevice callback reads 256 frames (~5.8ms) every block
- **Underrun handling**: If callback requests more than available, zeros are returned and an underrun counter increments

### 5.2 Output Stream

| Parameter | Value |
|-----------|-------|
| Backend | `sounddevice` (PortAudio → CoreAudio) |
| Sample rate | 44.1 kHz |
| Block size | 256 frames (~5.8ms latency) |
| Channels | 2 (stereo) |
| Format | float32 |
| Simulated mode | `SimulatedBroadcastStream` drains buffer in a thread without audio hardware |

---

## 6. Fusion & Transitions

### 6.1 Latent Morph (Primary Path)

The FusionEngine interpolates between the final latent frame of Track A and the first latent frame of Track B using spherical linear interpolation (slerp) or linear interpolation (lerp).

**Current limitation**: ACE-Step's VAE encoder/decoder is not fully wired into the FusionEngine. The `extract_latents_from_audio` and `decode_latents` methods in `music_gen.py` are stubbed with random/mock fallbacks. When a real VAE decoder is unavailable, the engine falls back to generating a mock sine-sweep transition.

### 6.2 Crossfade (Fallback)

When latent morph is unavailable or disabled, a simple equal-power amplitude crossfade is computed over the tail of Track A and head of Track B.

---

## 7. Lyrics System

| Mode | How it works |
|------|-------------|
| `instrumental` (default) | Passes `"[Instrumental]"` to ACE-Step. No vocals. |
| `lyrical` + manual lyrics | User provides lyrics via `--music-lyrics`. Passed verbatim to ACE-Step. |
| `lyrical` + template | Generates structured pop lyrics (Verse/Chorus/Verse/Chorus) using deterministic hash-seeded variation. No model call. Track index + prompt hash seed the word choices. |

ACE-Step receives lyrics in a structured format:
```
# Languages
en

# Lyric
[Verse 1]
...
[Chorus]
...
```

---

## 8. Memory Budget (M5 24GB)

| Component | Size | Notes |
|-----------|------|-------|
| ACE-Step 1.5 DiT | ~6.5 GB | 2B params, fp32 weights + activations |
| Qwen3-Embedding-0.6B | ~0.6 GB | Text encoder, always loaded |
| Qwen3-4B 4-bit (DJ) | ~2.5 GB | Only if `--dj-script-mode llm` |
| Kokoro-82M | ~0.3 GB | TTS model, always loaded |
| Audio buffer | ~0.04 GB | 120s ring buffer |
| Overhead | ~1-2 GB | Python runtime, MLX cache, tensors |
| **Total (template DJ)** | **~10 GB** | **Leaves ~14GB headroom** |
| **Total (LLM DJ)** | **~12.5 GB** | **Leaves ~11.5GB headroom** |

---

## 9. Performance Benchmarks

All numbers from M5 (24GB unified memory), macOS, ACE-Step with `mx.compile`.

### 9.1 Generation Pipeline (30s track)

| Metric | Cold Start | Warm (track 2+) |
|--------|-----------|-----------------|
| Text conditioning | ~7-8s | ~6-7s |
| DiT diffusion (8 steps) | ~16s | **~2s** |
| VAE decode (tiled) | ~5s | ~4-5s |
| Audio prep (norm + resample) | ~1.5s | ~1.5s |
| **Total** | **~30s** | **~25-28s** |
| **RTF** | **~1.0** | **~0.85-0.93** |

### 9.2 DJ Interstitial

| Mode | Script Time | TTS Time | Total |
|------|------------|----------|-------|
| Template | **0.0s** | ~1-2s | ~1-2s |
| LLM (Qwen3-4B) | ~8-10s | ~1-2s | ~9-12s |

### 9.3 Buffer Health (verified run)

- Start buffer: **60s** (2 pre-filled tracks)
- After 10 minutes: **~80-100s** (buffer grows as RTF < 1.0)
- Underruns: **0** (in verified 3-minute run)

---

## 10. Known Constraints & Limitations

### 10.1 MLX Thread-Local Streams
MLX GPU streams are thread-local. Calling MLX operations from a thread other than the main thread requires explicit stream initialization. Even then, stream creation can race with MLX's internal thread registry, causing `RuntimeError: There is no Stream(gpu, 0) in current thread`.

**Impact**: Background generation workers are unreliable. Synchronous generation is the safe path.

**Mitigation**: Pre-fill buffer with 2 tracks at boot. Generate the next track while the current one plays (same thread, sequential). Since RTF < 1.0, the buffer grows.

### 10.2 Text Conditioning is the Bottleneck
Qwen3-Embedding-0.6B takes ~6-7s per track to encode the instruction + caption + lyrics. This is static work that is recomputed every track.

**Impact**: Even if DiT were instant, total generation would still be ~10s.

**Mitigation (future)**: Cache the instruction embedding (it's identical every time). Short-circuit lyric encoding for instrumentals.

### 10.3 44.1kHz Resampling Overhead
ACE-Step outputs 48kHz. `librosa.resample` to 44.1kHz is CPU-bound and adds ~1.5s per track.

**Impact**: Small but measurable.

**Mitigation (future)**: Run `BroadcastStream` at 48kHz natively to eliminate resampling entirely.

### 10.4 Tiled VAE is Slower
Tiled VAE decode is used unconditionally to prevent OOM on smaller GPUs. On 24GB unified memory, a 30s track (750 latent frames) should fit without tiling.

**Impact**: ~2-3s overhead per track.

**Mitigation (future)**: Detect small latent shapes and skip tiling.

### 10.5 Fusion Engine Uses Mock Latents
The VAE encoder/decoder hooks are not fully wired to ACE-Step's internal VAE.

**Impact**: Fusion transitions generate mock sine-sweep audio instead of real latent morphs.

**Mitigation (future)**: Wire `music_gen.py` `extract_latents_from_audio` and `decode_latents` to ACE-Step's `vae.encode` / `vae.decode`.

### 10.6 Same Prompt Every Track
Unless LLM CoT is enabled (slow), every track uses the same `--music-prompt`.

**Impact**: The station sounds repetitive.

**Mitigation (future)**: Prompt roulette (pre-computed variations) or lightweight prompt generator.

---

## 11. CLI Reference

```bash
uv run python pipeline/radio_station.py \
    --music-config acestep-v15-turbo \
    --music-steps 8 \
    --track-duration 30 \
    --music-prompt "Ambient electronic with soft pads" \
    --song-mode instrumental \
    --dj-script-mode template \
    --dj-every-n-tracks 1 \
    --fusion-duration 3.0 \
    --buffer-seconds 120 \
    --min-buffer-seconds 30 \
    --audio-backend sounddevice \
    --no-look-ahead \
    --duration 10
```

| Flag | Default | Description |
|------|---------|-------------|
| `--music-config` | `acestep-v15-turbo` | ACE-Step config |
| `--music-steps` | 8 | DiT steps (8=turbo, 50=quality) |
| `--track-duration` | 60.0 | Seconds per track |
| `--music-prompt` | `"Ambient electronic..."` | Generation prompt |
| `--song-mode` | `instrumental` | `instrumental` or `lyrical` |
| `--music-lyrics` | — | Manual lyrics (for lyrical mode) |
| `--vocal-language` | `en` | ACE-Step vocal language |
| `--lyric-theme` | — | Theme for template lyrics |
| `--dj-script-mode` | `template` | `template` (fast) or `llm` (dynamic) |
| `--dj-model` | `mlx-community/Qwen3-4B-4bit` | DJ LLM path |
| `--dj-every-n-tracks` | 1 | DJ break frequency |
| `--fusion-duration` | 3.0 | Transition length |
| `--buffer-seconds` | 120 | Ring buffer size |
| `--duration` | — | Run for N minutes then exit |
| `--look-ahead` / `--no-look-ahead` | `False` | Background worker (fragile) |
| `--audio-backend` | `sounddevice` | `sounddevice` or `simulated` |
| `--mock-music` | — | Bypass ACE-Step (testing) |

---

## 12. Project File Layout

```
infinite-echo/
├── pipeline/
│   ├── __init__.py
│   ├── radio_station.py      # Main entry + CLI
│   ├── scheduler.py           # State machine (IDLE/GENERATING/PLAYING/...)
│   ├── music_gen.py           # ACE-Step 1.5 wrapper (MLX path)
│   ├── dj_interstitial.py     # Script + TTS (template/LLM + Kokoro)
│   ├── fusion_engine.py       # Latent morph + crossfade
│   ├── broadcast.py           # Ring buffer + sounddevice stream
│   └── lyrics.py              # Lyric resolution + template generation
├── logs/                      # Execution logs
├── README.md                  # User-facing docs
├── IMPROVEMENT_PLAN.md        # Performance roadmap (outdated but useful)
├── PRD.md                     # This document
└── pyproject.toml
```

---

## 13. Development Notes

### 13.1 Adding a New Backend

The codebase has stubs for future backends:
- `dj_interstitial.py`: `if self.backend == "metalrt"` — falls back to `mlx` if import fails
- `radio_station.py`: `--dj-backend` accepts `metalrt` but defaults to `mlx`
- `--tts-backend` accepts `cosyvoice_mps` but defaults to `mlx`

These are **inert** — no MetalRT or CosyVoice integration code exists. To add a real backend, implement the interface in `dj_interstitial.py` and wire it in `build_station()`.

### 13.2 Testing Without ACE-Step

Use `--mock-music` to bypass ACE-Step entirely. This generates sine-wave mock tracks and is useful for testing scheduler logic, DJ timing, and buffer behavior without GPU load.

### 13.3 Logging

ACE-Step logs extensively. Infinite Echo adds its own prefixed logs:
- `[Station]` — Main orchestration
- `[Scheduler]` — State transitions
- `[MusicGen]` — Generation timing + RTF
- `[DJ]` — Script + TTS timing
- `[Broadcast]` — Stream events
- `[Monitor]` — Live buffer health (1Hz)

---

## 14. Changelog

| Date | Commit | Change |
|------|--------|--------|
| 2025-04-28 | Initial | v1.0 baseline — mock music, basic scheduler |
| 2025-04-29 | v2.0 | ACE-Step 1.5 integration, `mx.compile`, gapless playback, zero underruns |
| 2025-04-29 | v2.0-fix | Disabled `--look-ahead` by default (MLX thread-local stream crashes) |

---

*This PRD is a living document. Update it when architecture changes. Do not let it drift from reality.*
