================================================================================
HISTORICAL DOCUMENT NOTICE (Updated 2026-12-16)
--------------------------------------------------------------------------------
This document is a historical sprint deep-dive from April 2026 evaluating
MetalRT, CosyVoice2, and early 16GB budget options. MetalRT and CosyVoice2 were
never integrated into Infinite Echo.

For the current implemented system, see ../PRD.md and ../README.md.
================================================================================

================================================================================
PROJECT INFINITE ECHO v2.0 -- TECHNICAL DEEP DIVE (16GB BUDGET)
Sprint: "MetalRT Feasibility & Local PoC"
Target Hardware: Apple M5 (24GB Unified Memory), 16GB allocated to Infinite Echo
Document Version: 4.0  (ACE-Step 1.5 Edition)
Date: 2026-04-26
================================================================================

TABLE OF CONTENTS
--------------------------------------------------------------------------------
1.  Executive Summary
2.  The 16GB Constraint
3.  Hardware Context: Apple M5 24GB Unified Memory
4.  Technology Deep Dives (with Sources)
    4.1  MetalRT Inference Engine
    4.2  CosyVoice2-0.5B on Apple Silicon
    4.3  JAX on Metal: The MPS Backend Reality
    4.4  Gemma 4 26B-A4B: Out of Scope for 16GB
    4.5  ACE-Step 1.5 Music Foundation Model
    4.6  Audio I/O: CoreAudio vs AudioDriverKit
5.  Architecture Decision Record (ADR)
6.  The Radio Pipeline Architecture
    6.1  Track Generation Layer (ACE-Step 1.5)
    6.2  DJ Interstitial Layer (Qwen3-4B + Kokoro)
    6.3  Fusion Transition Engine (Latent Morph)
    6.4  Broadcast Output Layer (Continuous Audio)
7.  Memory Budget & Model Scheduling (16GB)
8.  Sprint Plan (2 Weeks)
9.  Risk Register
10. Source Bibliography
11. Appendices
    A.  M5 Neural Accelerator Speculation
    B.  FastVoice RAG & Listener Personalization

================================================================================
1. EXECUTIVE SUMMARY
================================================================================

Infinite Echo is an autonomous, nonstop AI radio station running entirely on a
local Apple M5 Mac. It generates music via ACE-Step 1.5, delivers DJ
voiceovers between tracks, and performs seamless latent-space transitions.

CRITICAL CONSTRAINT: Only 16GB of the 24GB unified memory is allocated to
Infinite Echo. 8GB is reserved for macOS, other applications, and headroom.

This 16GB ceiling fundamentally determines every architectural decision.
However, ACE-Step 1.5 changes the game:

  - ACE-Step 1.5 2B DiT:  ~6.5GB total footprint (beats Suno v4.5)
  - ACE-Step 1.5 4B XL:   ~12GB total footprint (beats Suno v5)
  - LeVo base-new:        ~10GB footprint (lower quality, slower)
  - Gemma 4 26B-A4B:      ~15GB footprint -- IMPOSSIBLE alongside music
  - Qwen3-4B:             ~2.5GB 4-bit -- our DJ reasoning model
  - Kokoro-82M:           ~0.3GB -- our TTS engine

With ACE-Step 1.5 2B, we have ~4.7GB of headroom. With ACE-Step 1.5 4B XL,
we still have ~1.7GB of headroom. Both scenarios are viable. The 2B variant
is the sprint target; 4B XL is a stretch goal.

================================================================================
2. THE 16GB CONSTRAINT
================================================================================

Why 16GB and not 24GB?
  The M5's 24GB unified memory is shared by:
    - macOS kernel + system services: ~3-4GB
    - WindowServer + GUI apps: ~1-2GB
    - Browser, terminal, development tools: ~1-3GB
    - MLX/Metal runtime overhead: ~0.5-1GB
    - Swap pressure headroom: ~1-2GB

  Total system baseline: ~6-8GB before Infinite Echo loads.
  This leaves ~16-18GB for the application. We budget 16GB to be safe.

What fits in 16GB:
  The sum of ALL simultaneously loaded models, buffers, caches, and code
  must stay below 16GB at all times. This means:
    - No two large models can be resident simultaneously (unless they are small)
    - Model weights must fit + KV cache + audio buffers + code
    - Quantization is mandatory (4-bit or lower)
    - CPU offloading for non-critical layers may be needed

================================================================================
3. HARDWARE CONTEXT: APPLE M5 24GB UNIFIED MEMORY
================================================================================

Your machine:
  - SoC: Apple M5 (base)
  - RAM: 24GB LPDDR5X Unified Memory
  - Bandwidth: ~100 GB/s
  - GPU: Integrated
  - Neural Engine: 16-core
  - OS: macOS (latest)

In 16GB budget mode:
  - Active model budget: ~12-14GB
  - Audio buffers + runtime: ~1-2GB
  - MLX/Metal overhead: ~0.5-1GB

================================================================================
4. TECHNOLOGY DEEP DIVES (WITH SOURCES)
================================================================================

--------------------------------------------------------------------------------
4.1 METALRT INFERENCE ENGINE
--------------------------------------------------------------------------------

What it is:
  MetalRT is a closed-source C++ inference engine by RunAnywhere, Inc.
  (YC W26). It programs Metal GPU directly with no abstraction layers.

Real benchmark numbers (M4 Max, 64GB):
  Source: https://huggingface.co/blog/runanywhere/metalrt-fastest-inference-apple-silicon
  Date: March 12, 2026

  TTS (Kokoro-82M):
    4 words:  178ms (vs mlx-audio 493ms)
    10 words: 230ms
    36 words: 604ms

  LLM Decode:
    Qwen3-0.6B: 658 tok/s
    Qwen3-4B:   186 tok/s

  STT (Whisper Tiny):
    70s audio transcribed in 101ms

Installation:
  Distributes via RCLI or GitHub Releases. No pip package.
  Components: libmetalrt.dylib, default.metallib, metalrt_c_api.h
  Source: https://github.com/RunanywhereAI/metalrt-binaries

Supported models (v0.2.1):
  LLMs: Qwen3-0.6B, Qwen3-4B, Llama-3.2-3B (all 4-bit)
  TTS:  Kokoro-82M
  STT:  Whisper Tiny (4-bit)

Relevance at 16GB:
  - Qwen3-4B at ~2.5GB 4-bit is our DJ model
  - Kokoro-82M at ~300MB is our TTS engine
  - Both fit comfortably alongside ACE-Step 1.5

--------------------------------------------------------------------------------
4.2 COSYVOICE2-0.5B ON APPLE SILICON
--------------------------------------------------------------------------------

Status:
  No native Apple Silicon GPU acceleration. Open issue:
  https://github.com/FunAudioLLM/CosyVoice/issues/134

Options on Mac:
  1. CPU: ~2-5s per sentence
  2. PyTorch MPS: ~800ms-1.5s per sentence
  3. ONNX/Core ML: requires manual conversion

At 16GB:
  CosyVoice2 uses ~3-4GB on MPS. Adding this to ACE-Step 1.5 4B XL (~12GB) +
  Qwen3-4B (2.5GB) = ~17.5GB. Too tight. CosyVoice2 is OUT for 4B XL mode.
  For 2B mode: 6.5 + 2.5 + 3.5 = 12.5GB. Technically fits, but why? Kokoro
  at 300MB is 10x smaller and 5x faster. CosyVoice2 is OUT.

--------------------------------------------------------------------------------
4.3 JAX ON METAL
--------------------------------------------------------------------------------

Both JAX-MPS paths (community and Apple official) add translation overhead:
  JAX -> StableHLO -> MLX/MPS.

At 16GB with tight margins, adding a translation framework is wasteful.
Use native MLX or raw Metal compute shaders for latent morphing.

Sources:
  https://github.com/tillahoffmann/jax-mps
  https://developer.apple.com/metal/jax/

--------------------------------------------------------------------------------
4.4 GEMMA 4 26B-A4B: OUT OF SCOPE FOR 16GB
--------------------------------------------------------------------------------

Memory footprint: ~15GB for 4-bit MLX (validated in Tracer v4 session).
At 16GB total, Gemma 4 leaves ~1GB for everything else. IMPOSSIBLE.

Even if we hot-swap:
  - Load Gemma 4 (15GB), generate script (2s at 186 tok/s), unload (3s)
  - Total swap window: ~5 seconds
  - Audio buffer must survive 5s without new ACE-Step output
  - But ACE-Step cannot be loaded while Gemma 4 is resident
  - Gemma 4 + anything else = OOM

VERDICT: Gemma 4 is deferred to Phase 2 (cloud rendering of DJ scripts
or future hardware upgrade). Qwen3-4B (2.5GB) is the 16GB DJ model.

--------------------------------------------------------------------------------
4.5 ACE-STEP 1.5 MUSIC FOUNDATION MODEL
--------------------------------------------------------------------------------

What it is:
  ACE-Step 1.5 is an open-source music generation model by ACE Studio.
  It uses a hybrid architecture: a Qwen-based LM planner generates song
  blueprints, and a Diffusion Transformer (DiT) renders the audio.

Architecture details:
  - LM: Qwen3-0.6B planner (composes metadata, lyrics, structure via CoT)
  - DiT: ~2B or ~4B parameter diffusion transformer
  - VAE: 1D waveform domain, 48kHz stereo input
  - Latent space: 64-dimensional @ 25Hz (1920x compression)
  - Tokenizer: Finite Scalar Quantization (FSQ) -> 5Hz discrete codes
  - Alignment: Intrinsic reinforcement learning (no external reward model)

Available variants:

  | Model | Params | Weights | Total VRAM | Quality | Status |
  |-------|--------|---------|------------|---------|--------|
  | 2B base | ~2B DiT | ~4.7GB | ~6.5GB | Medium | Available |
  | 2B sft | ~2B DiT | ~4.7GB | ~6.5GB | High | Available |
  | 2B turbo | ~2B DiT | ~4.7GB | ~6.5GB | Very High | Available |
  | 4B XL base | ~4B DiT | ~9GB | ~12GB | Medium | Available |
  | 4B XL sft | ~4B DiT | ~9GB | ~12GB | High | Available |
  | 4B XL turbo | ~4B DiT | ~9GB | ~12GB | Very High | Available |

  Source: https://github.com/ace-step/ACE-Step-1.5
  Source: https://huggingface.co/ACE-Step
  Source: https://arxiv.org/abs/2602.00744

Key numbers:
  - Speed: <2s per full song on A100; <10s on RTX 3090
  - VRAM: <4GB for small configs; ~6.5GB for 2B; ~12GB for 4B XL
  - Duration: 10 seconds to 10 minutes
  - Batch: Up to 8 songs simultaneously
  - Quality: Beats Suno v4.5 (2B) and rivals Suno v5 (4B XL)
  - Languages: 50+ languages for lyrics and prompts
  - License: MIT

Apple Silicon support:
  Native MLX backend is supported. The repo includes `uv sync` setup and
  portable macOS packages. Models auto-download on first run.

For 16GB budget:
  - ACE-Step 1.5 2B (~6.5GB) + Qwen3-4B (2.5GB) + Kokoro (0.3GB) + buffers
    = ~10.3GB. Massive ~5.7GB headroom. Very safe.
  - ACE-Step 1.5 4B XL (~12GB) + Qwen3-4B (2.5GB) + Kokoro (0.3GB) + buffers
    = ~15.8GB. Tight but viable with careful buffer sizing.

RTF reality check:
  - RTX 3090: <10s per 4-min song -> RTF ~0.04
  - M5 Apple Silicon via MLX: Expect slower but still fast. Target RTF < 0.5.
  - If M5 RTF < 1.0, music generation is FASTER than real-time, and the
    broadcast buffer will easily refill while playing.

  CRITICAL SPRINT OBJECTIVE: Measure ACE-Step 1.5 RTF on M5.

Fusion compatibility:
  ACE-Step 1.5 uses a 1D waveform VAE with 64-dimensional latent vectors
  at 25Hz. The "Source Latent" (FSQ-compressed at 5Hz) and the VAE latent
  (64-dim @ 25Hz) are both extractable. The Fusion Engine can:
    1. Extract final latent frame of Track A and first frame of Track B
    2. Interpolate in the 64-dim latent space (slerp/lerp)
    3. Decode through the VAE to produce transition audio
  This is architecturally cleaner than LeVo's 2D mel-spectrogram approach
  because it operates directly in the waveform latent space with 1920x
  compression.

--------------------------------------------------------------------------------
4.6 AUDIO I/O: COREAUDIO
--------------------------------------------------------------------------------

At 16GB, AudioDriverKit is even more unjustified. CoreAudio at 256 frames
(~5.8ms latency) is the only sane choice. The strategy is:
  - Large ring buffer (60-120 seconds of audio)
  - Pre-fill before any model operations begin
  - Callback reads from buffer; never blocks on generation

================================================================================
5. ARCHITECTURE DECISION RECORD (ADR)
================================================================================

ADR-001: 16GB hard ceiling
  Status: ACCEPTED
  Rationale: 8GB reserved for macOS + apps + headroom. All Infinite Echo
    code, models, and buffers must fit in 16GB.

ADR-002: ACE-Step 1.5 as the music model (replaces LeVo)
  Status: ACCEPTED
  Rationale: ACE-Step 1.5 2B DiT at ~6.5GB is smaller, faster, and
    higher-quality than LeVo base-new at ~10GB. It beats Suno v4.5 (2B)
    and rivals Suno v5 (4B XL). Native MLX support. MIT license.
  Trade-off: Newer model, less community testing on Apple Silicon.

ADR-002a: ACE-Step 1.5 2B as sprint target, 4B XL as stretch goal
  Status: ACCEPTED
  Rationale: 2B gives us 5.7GB headroom and is safer for a 2-week sprint.
    4B XL at ~12GB is viable but leaves less margin for runtime spikes.

ADR-003: Qwen3-4B as the DJ reasoning model
  Status: ACCEPTED
  Rationale: At ~2.5GB 4-bit, it is the largest LLM that fits alongside
    ACE-Step in 16GB. Gemma 4 at 15GB is impossible.
  Trade-off: Weaker reasoning than Gemma 4. DJ scripts will be simpler.

ADR-004: Kokoro via MetalRT as the TTS engine
  Status: ACCEPTED
  Rationale: 300MB footprint. 178ms for 4-word responses. CosyVoice2 at
    3-4GB is impossible alongside ACE-Step 4B XL.
  Trade-off: Limited emotional control (speed only).

ADR-005: CoreAudio for broadcast output
  Status: ACCEPTED
  Rationale: Lowest engineering cost. 5-10ms latency acceptable. Buffer
    sizing (not driver choice) is the anti-dropout strategy.

ADR-006: Native MLX for latent morphing kernels
  Status: ACCEPTED
  Rationale: JAX-MPS adds overhead. At 16GB, direct MLX is more efficient.

ADR-007: No model hot-swapping in sprint
  Status: ACCEPTED
  Rationale: ACE-Step 2B (~6.5GB) + Qwen3-4B (2.5GB) + Kokoro (0.3GB) = ~9.3GB.
    All three can stay resident simultaneously with massive headroom.
    No swap complexity needed.
  Trade-off: Cannot use Gemma 4. Must accept simpler DJ reasoning.

================================================================================
6. THE RADIO PIPELINE ARCHITECTURE
================================================================================

The system has four layers operating concurrently within 16GB:

--------------------------------------------------------------------------------
6.1 TRACK GENERATION LAYER (ACE-STEP 1.5)
--------------------------------------------------------------------------------

Responsibility: Generate music into a memory-mapped playback buffer.

Scheduling:
  - ACE-Step is loaded at boot and STAYS RESIDENT (6.5GB for 2B).
  - It generates tracks ahead of playback.
  - If RTF < 1.0: buffer fills while playing. Success.
  - If RTF > 1.0: buffer drains. We need countermeasures.

Countermeasures for RTF > 1.0:
  1. Larger initial buffer (5+ minutes pre-generated)
  2. Batch generation during idle periods (overnight, startup)
  3. Shorter tracks (1-2 min instead of 3-5 min)
  4. CPU offloading for non-critical DiT layers
  5. Accept occasional "station ID" interstitials while buffer refills

--------------------------------------------------------------------------------
6.2 DJ INTERSTITIAL LAYER (QWEN3-4B + KOKORO)
--------------------------------------------------------------------------------

Responsibility: Generate short voiceovers between tracks.

Scheduling:
  - Qwen3-4B stays RESIDENT (2.5GB) alongside ACE-Step.
  - Kokoro stays RESIDENT (0.3GB).
  - At track boundaries, the scheduler triggers DJ generation.
  - Script generation: <1 second at 186 tok/s (Qwen3-4B).
  - Voice synthesis: 178-600ms (Kokoro via MetalRT).
  - Total DJ break: 2-5 seconds.

Memory at rest:
  ACE-Step 2B (6.5GB) + Qwen3-4B (2.5GB) + Kokoro (0.3GB) = 9.3GB.
  Remaining: 6.7GB for buffers, KV cache, system overhead. Very safe.

--------------------------------------------------------------------------------
6.3 FUSION TRANSITION ENGINE (LATENT MORPH)
--------------------------------------------------------------------------------

Responsibility: Seamless latent-space transitions between tracks.

Implementation:
  - Extract final latent frame from Track A, first frame from Track B
  - Spherical linear interpolation (slerp) via NumPy/MLX in the 64-dim
    ACE-Step VAE latent space
  - Decode interpolated latents through ACE-Step's 1D waveform VAE
  - Insert transition audio into broadcast buffer

At 16GB:
  - The VAE is already part of ACE-Step. No extra model load.
  - Latent interpolation is lightweight (<100MB working memory).
  - The 64-dim @ 25Hz representation is smaller than LeVo's 2D mel specs.

--------------------------------------------------------------------------------
6.4 BROADCAST OUTPUT LAYER (CONTINUOUS AUDIO)
--------------------------------------------------------------------------------

Responsibility: Never drop audio.

Implementation:
  - Ring buffer: 120-300 seconds of stereo float32 (~40-100MB)
  - sounddevice OutputStream with 256-frame callback
  - Callback reads from buffer; never blocks
  - Health monitoring: fill level, underrun count

================================================================================
7. MEMORY BUDGET & MODEL SCHEDULING (16GB)
================================================================================

HARD CEILING: 16GB

SCENARIO A: The Sprint Target (Recommended) -- ACE-Step 1.5 2B
  ACE-Step 1.5 2B (weights + runtime):  ~6.5 GB
  Qwen3-4B 4-bit (MetalRT/MLX):         ~2.5 GB
  Kokoro-82M (MetalRT):                 ~0.3 GB
  Qwen3 KV cache (128 tokens):          ~0.2 GB
  Audio ring buffer (120s stereo):      ~0.04 GB
  MLX/Metal runtime overhead:           ~1.0 GB
  Application code + Python:            ~0.5 GB
  Headroom:                             ~4.96 GB
  -----------------------------------------
  TOTAL:                                ~16.0 GB

SCENARIO B: Stretch Goal -- ACE-Step 1.5 4B XL
  ACE-Step 1.5 4B XL (weights + runtime): ~12.0 GB
  Qwen3-4B 4-bit:                         ~2.5 GB
  Kokoro-82M:                             ~0.3 GB
  Buffers + overhead:                     ~1.0 GB
  -----------------------------------------
  TOTAL:                                  ~15.8 GB
  HEADROOM:                               ~0.2 GB
  STATUS: Viable but tight. Only after 2B is proven stable.

SCENARIO C: Conservative (2B + tiny DJ)
  ACE-Step 1.5 2B:                      ~6.5 GB
  Qwen3-0.6B 4-bit:                     ~0.4 GB
  Kokoro-82M:                           ~0.3 GB
  Buffers + overhead:                   ~3.0 GB
  -----------------------------------------
  TOTAL:                                ~10.2 GB
  HEADROOM:                             ~5.8 GB
  STATUS: Extremely safe. DJ scripts will be much simpler.

SCENARIO D: Gryffindor (Gemma 4 hot-swap -- NOT RECOMMENDED)
  ACE-Step 1.5 4B XL (12GB) stays resident.
  Gemma 4 26B-A4B (15GB) loads temporarily.
  Total during swap: 27GB in a 16GB machine.
  STATUS: OOM. IMPOSSIBLE.

--------------------------------------------------------------------------------
MODEL LOADING STRATEGY
--------------------------------------------------------------------------------

For the sprint, ALL models are resident simultaneously. No hot-swapping.
This is only possible because we chose the smallest viable variants:
  - ACE-Step 1.5 2B (not 4B XL for sprint)
  - Qwen3-4B (not Gemma 4)
  - Kokoro (not CosyVoice2)

The 4.96GB headroom in Scenario A is a massive safety margin. If actual
memory usage exceeds estimates, we have plenty of room. If we want higher
quality, we can upgrade to 4B XL in Phase 2.

================================================================================
8. SPRINT PLAN (2 WEEKS)
================================================================================

WEEK 1: MUSIC GENERATION & BUFFER VALIDATION
-------------------------------------------

Day 1-2: ACE-Step 1.5 Setup & Memory Audit
  Task: Clone ACE-Step 1.5 repo. Install via `uv sync`. Download 2B weights.
        Profile memory on M5. Test simple mode vs turbo mode.
        Measure actual GPU memory usage during generation.
  Output: docs/acestep_memory_audit.md
          - Load size (GB) for 2B base, 2B turbo, 4B XL
          - Generation RTF at 30s, 60s, 120s tracks on M5
          - Peak memory during generation
          - Quality assessment (subjective listening test)

Day 3-4: Ring Buffer Broadcast System
  Task: Build AudioBuffer + BroadcastStream with 120s minimum buffer.
        Test continuous playback for 10 minutes with pre-generated audio.
        Count underruns.
  Output: pipeline/broadcast.py (validated)
          - Ring buffer confirmed thread-safe
          - Underrun detection working
          - Buffer health monitoring confirmed

Day 5: Decision Gate 1 -- ACE-Step Viability
  Task: Can ACE-Step 1.5 2B generate at RTF < 1.0 on M5?
        If YES: proceed with real-time generation.
        If NO: switch to batch-pre generation strategy.
  Output: docs/gate1_acestep_viability.md

Day 6-7: DJ Layer (Qwen3-4B + Kokoro)
  Task: Load Qwen3-4B via MLX or MetalRT. Load Kokoro via MetalRT.
        Generate 20 DJ scripts + synthesize voice.
        Profile total memory with all three models loaded.
  Output: pipeline/dj_interstitial.py (validated)
          - Memory profile confirms <16GB
          - Script quality acceptable
          - Synthesis latency <1 second

WEEK 2: INTEGRATION & STRESS TEST
----------------------------------

Day 8-9: Fusion Transition Engine
  Task: Implement slerp-based latent morph using ACE-Step's 64-dim VAE
        latents. Test with mock latents. Measure working memory during
        interpolation.
  Output: pipeline/fusion_engine.py
          - slerp confirmed smooth
          - Memory usage <100MB per morph
          - Crossfade fallback implemented

Day 10-11: Scheduler Integration
  Task: Wire MusicGenerator + DJInterstitial + FusionEngine + Broadcast.
        Implement state machine: GENERATING -> PLAYING -> INTERSTITIAL -> FUSION.
  Output: pipeline/scheduler.py
          - State transitions confirmed
          - Buffer never drops below 30s

Day 12-13: 30-Minute Stress Test
  Task: Run full station for 30 minutes.
        - Monitor buffer health every second
        - Log all state transitions
        - Profile memory with vmmap
        - Count underruns
        - Detect thermal throttling
  Output: docs/stress_test_report.md

Day 14: Sprint Demo & Report
  Task: Document final architecture, memory usage, and known gaps.
        Record recommendations for Phase 2 (ACE-Step 4B XL upgrade,
        CosyVoice2 integration, FastVoice RAG, Metal shader for latent morph).
  Output: docs/sprint_final_report.md

================================================================================
9. RISK REGISTER
================================================================================

| ID | Risk | Prob | Impact | Mitigation |
|----|------|------|--------|------------|
| R1 | ACE-Step 1.5 >6.5GB on M5 (unified memory overhead) | Low | Critical | Use --low_mem. Fall back to batch pre-generation. |
| R2 | ACE-Step 1.5 RTF >1.0 on M5 (cannot keep buffer full) | Med | Critical | Pre-generate tracks to disk. Stream from files. |
| R3 | Qwen3-4B + ACE-Step 1.5 2B + Kokoro >16GB together | Low | Critical | Drop DJ to Qwen3-0.6B (400MB). Simpler scripts. |
| R4 | MetalRT C API unstable | Low | High | Pivot to mlx-lm + mlx-audio. Qwen3-4B works on both. |
| R5 | CoreAudio underruns during generation spikes | Med | High | 120s+ buffer. Pre-fill before going live. |
| R6 | Thermal throttling reduces generation speed | Med | High | Adaptive batch sizing. Reduce generation rate thermally. |
| R7 | ACE-Step 1.5 quality below broadcast threshold | Low | High | Upgrade to 4B XL (~12GB). Still fits in 16GB. |
| R8 | No ACE-Step 4-bit quant available | Med | Med | 2B is already small. Quant would be nice-to-have. |
| R9 | ACE-Step MLX backend has bugs on M5 | Med | High | Report issues upstream. Fallback to PyTorch MPS. |
| R10| ACE-Step VAE latents incompatible with slerp morph | Low | Med | Use amplitude crossfade fallback. Investigate latent space. |

================================================================================
10. SOURCE BIBLIOGRAPHY
================================================================================

[1] S. Monga, "MetalRT: The Fastest AI Inference Engine for Apple
    Silicon," Hugging Face Blog, March 12, 2026.
    URL: https://huggingface.co/blog/runanywhere/metalrt-fastest-inference-apple-silicon

[2] RunAnywhere, Inc., "MetalRT: First Complete AI Inference Engine for
    Apple Silicon," RunAnywhere Blog, March 2026.
    URL: https://www.runanywhere.ai/blog/metalrt-speech-fastest-stt-tts-apple-silicon

[3] RunAnywhereAI, "Pre-built MetalRT binaries for RCLI," GitHub, 2026.
    URL: https://github.com/RunanywhereAI/metalrt-binaries

[4] FunAudioLLM, "CosyVoice2-0.5B," Hugging Face, 2025.
    URL: https://huggingface.co/FunAudioLLM/CosyVoice2-0.5B

[5] FunAudioLLM, "CosyVoice GPU acceleration issue #134," GitHub.
    URL: https://github.com/FunAudioLLM/CosyVoice/issues/134

[6] T. Hoffmann, "jax-mps: A JAX backend for Apple Metal," GitHub, 2025.
    URL: https://github.com/tillahoffmann/jax-mps

[7] Apple Inc., "Accelerated JAX on Mac," Apple Developer, 2025.
    URL: https://developer.apple.com/metal/jax/

[8] Google, "Gemma 4: Our most capable open models to date,"
    Google Blog, February 2026.
    URL: https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/

[9] ACE Studio, "ACE-Step 1.5: Pushing the Boundaries of Open-Source Music
    Generation," arXiv:2602.00744v1, January 31, 2026.
    URL: https://arxiv.org/abs/2602.00744

[10] ACE Studio, "ACE-Step-1.5 GitHub Repository," GitHub, 2026.
     URL: https://github.com/ace-step/ACE-Step-1.5

[11] ACE Studio, "ACE-Step Hugging Face Model Hub," Hugging Face, 2026.
     URL: https://huggingface.co/ACE-Step

[12] Apple Inc., "AudioDriverKit," Apple Developer Documentation.
     URL: https://developer.apple.com/documentation/audiodriverkit/

[13] Tracer v4 Session, Hermes Agent, April 16, 2026.
     (Internal validation: Gemma 4 26B-A4B on M5 24GB)

[14] Mimix S2S Deployment Session, Hermes Agent, April 14, 2026.
     (Internal validation: LeVo 2 Large at 22GB VRAM on L40S)

================================================================================
11. APPENDICES
================================================================================

--------------------------------------------------------------------------------
A. M5 NEURAL ACCELERATOR SPECULATION
--------------------------------------------------------------------------------

The PRD mentions "Neural Accelerator in every GPU core." As of April 2026,
public Metal APIs do not expose per-core Neural Accelerator control.

Practical impact: All models run on GPU compute units via MLX/MetalRT.
The dedicated Neural Engine (16-core) is only accessible via Core ML,
which does not support ACE-Step, Gemma 4, or Qwen3 architectures.

--------------------------------------------------------------------------------
B. FASTVOICE RAG & LISTENER PERSONALIZATION
--------------------------------------------------------------------------------

Background personalization using local vector search:
  - Embeddings: all-MiniLM-L6-v2 (22MB)
  - Vector store: sqlite-vss
  - Retrieval: <50ms
  - Integration: Prepend context to Qwen3-4B prompt

Deferred to Phase 2 unless time permits in Week 2. With ACE-Step 2B's
lower memory footprint, we actually have room to add this in the sprint.

================================================================================
END OF DOCUMENT
================================================================================
