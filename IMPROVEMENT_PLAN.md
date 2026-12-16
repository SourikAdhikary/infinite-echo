# Infinite Echo -- Performance Improvement Plan (v2.1)

> **Status Update (2026-12-16):** Most of the roadmap below has been implemented and benchmarked on Apple M5 (24GB). See [PRD.md](PRD.md), [bench/r4_speedup_results.md](bench/r4_speedup_results.md), and [bench/vocal_planner_results.md](bench/vocal_planner_results.md) for current live numbers.
>
> | Area | Status | Implementation / Measured Result |
> |------|--------|----------------------------------|
> | Look-ahead generation (§2) | **Implemented (Process-Isolated)** | Threaded MLX proved unsafe; replaced with `spawn` + `SharedMemory` worker in `pipeline/mp_music_worker.py` (`--look-ahead --mp-look-ahead`). |
> | Adaptive non-tiled VAE decode (§3.1) | **Implemented & Measured** | `pipeline/acestep_optimizations.py` (`recommended_mlx_vae_chunk_size()`, `800` on ≤26 GB, `1536` on >26 GB, OOM fallback to `512`). 30s VAE decode: `6.04s → 5.16s` (`14.57 GB` peak); 60s `chunk=800` ran `7.96s` vs `7.21s` at `chunk=512`. |
> | Text conditioning cache & instrumental shortcut (§4) | **Implemented & Measured** | `install_acestep_optimizations()`: instruction-prefix `DynamicCache` KV cache (with auto-calibration), prompt LRU (`maxsize=16`), and `[Instrumental]` shortcut. Text conditioning measured `0.060–0.082s` after removing MPS sync stalls. |
> | Native 48 kHz audio pipeline (§5) | **Implemented** | `pipeline/broadcast.py`, `pipeline/music_gen.py`, `pipeline/dj_interstitial.py` run natively at 48 kHz stereo (eliminated `librosa.resample` on music; Kokoro 24→48 kHz uses `soxr`/`scipy`). |
> | DJ off-critical-path & template mode (§6) | **Implemented** | Template DJ is default (`0ms`); LLM DJ scripts pre-generate asynchronously in `pipeline/scheduler.py` using `StationDirector` context. |
> | Dynamic track prompts & titles (§9) | **Implemented** | `pipeline/station_director.py` drives a 5-phase arc, deduplicated titles, BPM/circle-of-fifths key progression, and live steering. |
> | VAE / DiT fp16 quantization (§3.2, §7.1) | **Open** | Not yet enabled; good candidate to reduce 12–15 GB peak memory and unlock Planner Mode vocals below `RTF 1.0`. |
> | Batch generation / CPU offload / thermal throttling (§7.3, §8) | **Open** | Deferred; monitor real `GenerationMetrics.peak_memory_gb` and tune 60s VAE chunking (`512` vs `800`) on 24GB hosts first. |

---

## Executive Summary (Original v2.1 Plan)

The station is **sustainable** (RTF 0.69-0.80 in steady state, buffer growing), but not yet **seamless**. The current critical path wastes ~15-20s of every track cycle on sequential blocking work that could be pipelined or pre-computed.

Target: **Zero audible gaps** + **Sub-15s generation latency** + **50%+ buffer headroom**.

---

## 1. Where Time Actually Goes (Track 7 Profile)

```
Current 30s track pipeline (~20.8s total, RTF 0.69):

  Scheduler overhead / text prep      ~4-8s     ████████
  Qwen3-Embedding-0.6B encode         ~3-5s     █████
  DiT diffusion (8 steps, compiled)   ~1.6s     ██
  VAE decode (tiled)                  ~4.1s     █████
  Audio normalization + resample      ~1.5s     ██
  DJ interstitial (script + TTS)      ~10s      ████████████   <-- BLOCKING
  Fusion transition (mock)            ~0s
  -------------------------------------------------------------------
  Total per cycle                     ~32s effective
```

The **DiT is no longer the bottleneck**. The bottleneck is:
1. **Scheduler sequentialism** -- everything happens one-after-another
2. **Text conditioning overhead** -- instruction formatting + embedding every time
3. **Tiled VAE decode** -- adds ~2-3s vs non-tiled
4. **DJ script generation** -- ~9s of LLM inference blocks the pipeline

---

## 2. The "Look-Ahead" Architecture (Highest Impact)

### 2.1 Problem

Current state machine:
```
PLAY track N -> DJ interstitial -> FUSION -> GENERATE track N+1 -> PLAY track N+1
```
This is **sequential**. While track N plays, the scheduler does NOTHING for ~15s, then starts generation.

### 2.2 Solution: Async Track Generation

Refactor `RadioScheduler` to maintain a **generation queue**:

```
Timeline (30s tracks):
  t=0s   Track 1 starts playing. Immediately spawn generation of Track 2.
  t=22s  Track 2 generation completes. Buffer now has 30s + 30s = 60s.
  t=30s  Track 1 ends. Track 2 already in buffer. Seamless.
  t=30s  Track 2 starts. Immediately spawn generation of Track 3.
  ...
```

With this architecture, the generation time (22s) is **fully hidden** inside the playback time (30s). The buffer never drops.

### 2.3 Implementation Details

The scheduler needs:
- A `next_track_ready: Event` flag set by a background generation thread
- The generation thread must NOT hold the GIL during MLX compute (it doesn't -- MLX releases GIL)
- A queue of 1-2 pre-generated tracks
- DJ interstitial must be generated AFTER `next_track` is ready, or pre-scripted

**Threading model for MLX**:
```python
# In scheduler init:
self._gen_thread = threading.Thread(target=self._generation_worker, daemon=True)
self._gen_queue = queue.Queue(maxsize=2)  # Double buffer

# Generation worker runs in separate thread:
# - Must call mx.set_default_stream(mx.new_stream(mx.gpu)) on start
# - Must catch Stream(gpu,0) errors and retry with stream init
# - Puts completed Track objects into queue
```

**Caution**: MLX streams are thread-local. We fixed this before. The generation worker must:
```python
def _generation_worker(self):
    import mlx.core as mx
    mx.set_default_stream(mx.new_stream(mx.gpu))
    while self._running:
        track = self.music_generator()
        self._gen_queue.put(track)
```

### 2.4 State Machine Changes

```
IDLE -> PLAYING
PLAYING:
  - If gen_queue empty AND not generating:
      - Spawn async generation of next track
  - If gen_queue has track AND current track ending soon (<5s):
      - If DJ due: generate DJ (can be async too)
      - Write DJ + fusion + next_track to buffer
      - current_track = next_track
```

---

## 3. VAE Decode Optimization (Second Highest Impact)

### 3.1 Disable Tiled Decode for Short Tracks

ACE-Step uses tiled VAE decode unconditionally. For 30s tracks (750 latent frames, [1, 750, 64]), this should fit in 24GB unified memory without tiling.

**Investigate** in `acestep/core/generation/handler/vae_decode.py`:
- The `tiled_decode` method has a `chunk_size` parameter
- For MLX path, it may be calling `_tiled_decode_inner` even when unnecessary
- We need to detect when latents are small enough for single-pass decode

**Potential approach**:
```python
# In ACE-Step's mlx_vae_decode_native:
if latents.shape[1] <= 750:  # 30s = 750 frames
    # Try single-shot decode first
    try:
        return self.vae.decode(latents)
    except MemoryError:
        pass
# Fall back to tiled
return self._tiled_decode(latents, chunk_size=...)
```

**Expected savings**: 2-3s per track (VAE drops from ~4s to ~1-2s).

### 3.2 VAE Weight Quantization

The VAE is currently `mlx.core.float32`. MLX supports `float16` and `bfloat16` natively.

**Test**:
```python
# In init_service_setup or mlx_vae_init:
# Cast VAE weights to float16
for name, arr in vae_params.items():
    if arr.dtype == mx.float32:
        vae_params[name] = arr.astype(mx.float16)
```

**Risk**: Audio quality degradation. Need A/B test.
**Expected savings**: ~1-2s on decode (less memory bandwidth).

### 3.3 Compile VAE More Aggressively

ACE-Step already compiles VAE with `mx.compile`, but only the top-level `encode`/`decode` methods. If the VAE contains sub-modules (ResNet blocks, attention), compiling the full forward pass may help.

---

## 4. Text Conditioning Optimization (Third Highest Impact)

### 4.1 Cache the Instruction Embedding

The text encoder input is always:
```
# Instruction
Fill the audio semantic mask based on the given conditions:

# Caption
{variable_caption}

# Metas
- bpm: N/A
...
```

The instruction part (`# Instruction
Fill...`) is static. Pre-compute its embedding once and concatenate.

**In ACE-Step**: `conditioning_embed.py` calls the text encoder on the full prompt. We can:
1. Cache `tokenizer.encode(instruction_text)`
2. Cache `model.encode(instruction_tokens)` -> `instruction_embed`
3. For each track, encode only `caption_tokens`
4. Concatenate `instruction_embed + caption_embed` along sequence dim

**Expected savings**: ~2-3s per track (cuts text encoder work in half).

### 4.2 Avoid Lyrics Encoding for Instrumentals

When `lyrics="[Instrumental]"`, the lyric encoder still runs. Short-circuit this.

**In ACE-Step**: `conditioning_embed.py` line ~113: `[preprocess_batch] Inferring lyric embeddings...`

Return a zero embedding or cached instrumental embedding instead.

**Expected savings**: ~1-2s per track.

---

## 5. Audio Pipeline Optimization

### 5.1 Eliminate librosa Resampling

Current pipeline (in `music_gen.py`):
```python
audio_44k = librosa.resample(audio_np, orig_sr=48000, target_sr=44100)
```

`librosa.resample` is single-threaded and CPU-bound. Options:

**Option A**: Run `BroadcastStream` at 48kHz natively
- `sounddevice` supports 48kHz
- Eliminates resampling entirely
- Requires changing buffer frame calculations

**Option B**: Use `soxr` (SOX Resampler)
```python
import soxr
audio_44k = soxr.resample(audio_np, 48000, 44100)
```
soxr is 5-10x faster than librosa for the same quality.

**Option C**: Use `scipy.signal.resample_poly`
```python
from scipy import signal
audio_44k = signal.resample_poly(audio_np, 441, 480)  # 44100/48000 = 441/480
```
Fast, good quality, no new deps.

**Expected savings**: ~0.5-1s per track.

### 5.2 Stereo Interleaving Optimization

Current code:
```python
samples = np.zeros(audio_44k.shape[1] * 2, dtype=np.float32)
samples[0::2] = audio_44k[0]
samples[1::2] = audio_44k[1]
```

This is slow (Python-level loop). Use `np.interleave` or `np.ravel` with Fortran order:
```python
samples = np.asfortranarray(audio_44k).ravel(order='K')
```
Or `np.stack([L, R], axis=-1).ravel()`.

**Expected savings**: ~0.1s (small but free).

---

## 6. DJ Interstitial Optimization

### 6.1 Parallel DJ + Music Generation

Currently the DJ is generated AFTER the next track is ready but BEFORE it's written to buffer. This blocks the pipeline.

**Fix**: Generate DJ script in parallel with music generation.
```python
# In look-ahead worker:
def _generation_worker(self):
    while running:
        track = music_generator.generate()  # 22s
        # While track generates, also generate DJ script for PREVIOUS -> track
        dj_script = dj_generator.generate(previous_track, track)  # 10s, but parallel!
        gen_queue.put((track, dj_script))
```

Since DJ uses Qwen3-4B (MLX) and music uses ACE-Step DiT (MLX), they share the GPU. But MLX queues kernels asynchronously. Running both concurrently may actually slow things down.

**Better approach**: Pre-generate DJ scripts.
- When track N starts playing, we already know what track N+1 will be (we're generating it)
- But the DJ script references current and next track -- we need both
- So: as soon as track N+1 generation starts, we know its title/mood
- Generate DJ script immediately, store it
- When track N ends, DJ is already ready

### 6.2 Smaller DJ Model

Qwen3-4B takes ~9s for 48 tokens. Qwen3-1.5B-4bit would take ~3-4s.

**Trade-off**: Script quality drops slightly, but 1.5B is still capable of 1-2 sentence transitions.

**Alternative**: Template-based DJ with slot filling
```python
TEMPLATES = [
    "That was {current_title}. Next up: {next_title} -- {next_mood} vibes.",
    "Smooth transition from {current_mood} to {next_mood}. Here's {next_title}.",
]
```
Zero LLM latency. Use LLM only for "special" transitions (genre change, mood shift).

### 6.3 DJ TTS: Use mlx-audio Streaming

Kokoro via mlx-audio returns a generator. We can stream chunks directly to the buffer instead of waiting for full synthesis + resample.

---

## 7. Model-Level Optimizations

### 7.1 ACE-Step Quantization

ACE-Step turbo (2B params) in fp32 = ~8GB just for weights. With fp16:
- Weights: ~4GB
- Activations: ~2-3GB
- Total: ~7GB vs ~12GB currently

MLX quantization:
```python
# In init_service_loader or init_service_setup:
if quantization == "fp16":
    params = {k: v.astype(mx.float16) for k, v in params.items()}
```

**Expected impact**:
- Faster memory bandwidth (2x)
- Faster compute (GPU does fp16 at 2x throughput)
- Lower power / thermals
- Risk: slight quality loss in audio

### 7.2 Reduce DiT Inference Steps Further

8 steps is "turbo". Can we do 4 steps with a distilled model?

ACE-Step doesn't ship a 4-step model, but we could:
- Train a student (out of scope for now)
- Use classifier-free guidance at 1.0 (already doing this)
- Or: accept that 1.6s for DiT is already fast enough

**Verdict**: Not worth pursuing until VAE + text conditioning are fixed.

### 7.3 Batch Music Generation

Generate 2 tracks at once. ACE-Step `GenerationConfig(batch_size=2)`.

**Pros**:
- Text conditioning amortized across 2 tracks
- DiT can process 2 latents in parallel (better GPU utilization)
- VAE decode can batch

**Cons**:
- 2x memory for latents and activations
- Track N+1 must wait for track N to finish generating (if sequential in batch)
- Actually, ACE-Step may generate them simultaneously

**Investigate**: Does ACE-Step support `batch_size > 1` for `text2music`?

---

## 8. Thermal & Scheduling Optimization

### 8.1 M5 Unified Memory Topology

M5 has:
- Performance cores (P-cores) with GPU tiles
- Efficiency cores (E-cores)
- Unified memory pool (24GB)
- 153 GB/s bandwidth

Current behavior: Everything runs on GPU via MLX. The CPU (E-cores) is idle.

### 8.2 Offload Text Encoder to E-Cores / CPU

Qwen3-Embedding-0.6B is tiny. Running it on CPU (via PyTorch MPS fallback or MLX CPU backend) frees GPU cycles for DiT.

MLX supports CPU backend:
```python
import mlx.core as mx
cpu_stream = mx.new_stream(mx.cpu)
with mx.stream(cpu_stream):
    text_embeds = text_encoder(tokens)
```

**Expected impact**:
- DiT can start while text encoder still runs
- Text encoder on CPU: ~5-8s (slower than GPU)
- BUT: parallel with DiT on GPU means zero added latency

### 8.3 Thermal Throttling Awareness

M5 throttles when junction temp > ~95C. Monitor `powermetrics` or `sudo thermal_levels`.

If thermals spike during generation:
- Reduce batch size
- Lower precision (fp16 generates less heat)
- Insert cooldown periods (buffer already growing, we can afford it)

---

## 9. Prompt Engineering & Caching

### 9.1 Prompt Cache for Similar Tracks

If the station plays mostly ambient/lo-fi, the prompt embeddings are similar. Cache the top-10 most-used prompt embeddings in an LRU cache.

### 9.2 Track Metadata Pre-generation

Instead of generating "Ambient electronic with soft pads" every time, pre-generate a playlist of prompts and cycle through them. This makes the text encoding cacheable.

---

## 10. Implementation Roadmap

### Phase 1: Look-Ahead Pipelining (1-2 days)
**Impact**: Eliminates all audible gaps. Buffer grows monotonically.
**Files**: `scheduler.py`, `radio_station.py`
**Risk**: MLX thread-local streams
**Validation**: Run for 10 tracks, verify buffer never drops below 20s.

### Phase 2: VAE + Audio Pipeline (1 day)
**Impact**: -3s per track
**Files**: ACE-Step patches (`vae_decode.py`), `music_gen.py`
**Validation**: A/B audio quality test

### Phase 3: Text Conditioning Cache (1 day)
**Impact**: -3s per track
**Files**: ACE-Step patches (`conditioning_embed.py`, `conditioning_text.py`)
**Validation**: Compare embedding outputs byte-for-byte

### Phase 4: DJ Optimization (1 day)
**Impact**: -6s per cycle (pipeline overlap)
**Files**: `scheduler.py`, `dj_interstitial.py`
**Options**: Template DJ (fastest) or Qwen3-1.5B (balanced)

### Phase 5: Quantization Experiment (2 days)
**Impact**: -2s per track, lower thermals
**Files**: ACE-Step patches (`init_service_setup.py`, `mlx_vae_init.py`)
**Validation**: Blind audio quality test

---

## 11. Expected Final Performance

After all phases:

```
Per-track pipeline (30s audio):
  Text conditioning (cached)          ~2s
  DiT diffusion (8 steps, compiled)   ~1.5s
  VAE decode (non-tiled)              ~1.5s
  Audio prep (no resample)            ~0.5s
  -------------------------------------------
  Total generation time               ~5.5s
  RTF                                 0.18

With look-ahead pipelining:
  Effective gap between tracks        0s (seamless)
  Buffer growth rate                  +24.5s per track
  Tracks until 120s buffer full       ~5 tracks
```

The station would feel like a **real radio station** -- continuous, no gaps, DJ talking over transitions.

---

## 12. Risk Assessment

| Risk | Likelihood | Mitigation |
|------|-----------|------------|
| MLX stream error in async thread | Medium | Ensure `mx.new_stream(mx.gpu)` in worker init |
| VAE non-tiled OOM | Medium | Detect and fall back to tiled |
| fp16 quantization degrades audio | Low | A/B test before committing |
| DJ template becomes repetitive | Low | Use 10-20 templates, randomize |
| Thread contention on GPU | Medium | Profile with `mx.metal.get_peak_memory()` |
| ACE-Step patches break on update | High | Keep patches minimal, document them |

---

## 13. Quick Wins (Can Do Today)

1. **Run at 48kHz** -- change `BroadcastStream` sample rate to 48000, remove librosa resample
2. **Template DJ** -- replace Qwen3-4B with 5 template strings
3. **Async generation** -- add `_generation_worker` thread to scheduler
4. **Batch size probe** -- test `batch_size=2` in ACE-Step

These 4 changes alone would bring RTF from 0.69 to ~0.35 and eliminate all gaps.

---

*Prepared for Infinite Echo v2.1 sprint.*
