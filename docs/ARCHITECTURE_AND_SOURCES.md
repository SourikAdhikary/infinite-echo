================================================================================
HISTORICAL DOCUMENT NOTICE (Updated 2026-12-16)
--------------------------------------------------------------------------------
This document captures the original April 2026 architecture exploration (when
MetalRT was evaluated for LLM/TTS and the pipeline ran at 44.1 kHz). MetalRT
was NOT integrated; the running system uses native MLX + 48 kHz CoreAudio,
StationDirector, equal-power crossfade/ducking, a FastAPI/WebSocket UI, HTTP
audio streaming, and process-isolated SharedMemory look-ahead.

For the current system architecture, see ../PRD.md and ../README.md.
================================================================================

================================================================================
INFINITE ECHO -- COMPLETE ARCHITECTURE DOCUMENT WITH SOURCES
Document Version: 1.0
Date: 2026-04-26
================================================================================

TABLE OF CONTENTS
--------------------------------------------------------------------------------
1.  Project Overview
2.  The Core Question: MetalRT or MLX?
3.  Component-by-Component Backend Map
4.  Full System Architecture
5.  Memory Budget (16GB Hard Ceiling)
6.  Data Flow (Track A -> DJ -> Fusion -> Track B)
7.  Technology Deep Dives with Sources
    7.1  ACE-Step 1.5 (Music Generation)
    7.2  MetalRT Inference Engine
    7.3  MLX Framework
    7.4  Qwen3-4B (DJ Reasoning)
    7.5  Kokoro-82M (TTS)
    7.6  CoreAudio (Broadcast I/O)
8.  Architecture Decision Records (All ADRs)
9.  Source Bibliography
10. File Index
================================================================================

1. PROJECT OVERVIEW
================================================================================

Infinite Echo is an autonomous, nonstop AI radio station that runs entirely on
a local Apple M5 Mac with 24GB unified memory. It generates music tracks,
produces DJ voiceover interstitials between tracks, and performs seamless
latent-space transitions ("Fusion") between songs.

CRITICAL CONSTRAINT: Only 16GB of the 24GB is allocated to Infinite Echo.
The remaining 8GB is reserved for macOS, development tools, and headroom.

This constraint drives every architectural decision, especially the choice of
inference backends (MetalRT vs MLX) and model sizes.

--------------------------------------------------------------------------------
WHAT THE SYSTEM DOES (THE LOOP)
--------------------------------------------------------------------------------

  1. GENERATE: ACE-Step 1.5 creates a music track (e.g., 3 minutes)
  2. BUFFER: Track audio is written to a ring buffer
  3. PLAY: CoreAudio callback drains the buffer to speakers
  4. INTERSTITIAL: Qwen3-4B writes a DJ script; Kokoro speaks it
  5. FUSION: ACE-Step's VAE latents are interpolated (slerp) between tracks
  6. REPEAT: Go back to step 1 with the next track

The loop must never drop audio. The buffer is pre-filled with 60-120 seconds
of audio before playback begins.

================================================================================

2. THE CORE QUESTION: METALRT OR MLX?
================================================================================

SHORT ANSWER: WE USE BOTH.

MetalRT and MLX are not competitors in this architecture -- they are
complementary tools assigned to different jobs based on their strengths:

  METALRT is used for:     LLM inference, TTS synthesis, STT transcription
  MLX is used for:         Music generation, latent morphing, fallback LLM/TTS

--------------------------------------------------------------------------------
WHY NOT JUST METALRT?
--------------------------------------------------------------------------------

MetalRT is a closed-source inference engine by RunAnywhere, Inc. It supports
a fixed set of models via a C API. As of v0.2.1 (March 2026), the supported
models are:

  LLMs: Qwen3-0.6B, Qwen3-4B, Llama-3.2-3B (all 4-bit only)
  TTS:  Kokoro-82M
  STT:  Whisper Tiny (4-bit)

Source: https://github.com/RunanywhereAI/metalrt-binaries

ACE-Step 1.5 is NOT in MetalRT's supported model list. ACE-Step has its own
native MLX backend (confirmed in their repo). Therefore, MetalRT cannot be
used for music generation. We must use MLX (or PyTorch MPS) for ACE-Step.

--------------------------------------------------------------------------------
WHY NOT JUST MLX?
--------------------------------------------------------------------------------

MLX is Apple's open-source machine learning framework. It supports any model
that has been ported to MLX (which includes Qwen3-4B and Kokoro via mlx-lm
and mlx-audio). However, MetalRT is 1.52x faster than mlx-audio for TTS and
achieves 186 tok/s for Qwen3-4B decode vs MLX's lower throughput.

Source: https://huggingface.co/blog/runanywhere/metalrt-fastest-inference-apple-silicon

For the DJ interstitial (where latency matters -- we want <1s total), MetalRT
provides a meaningful speed advantage. For music generation (where generation
times are 10-60 seconds), the backend choice matters less than model quality.

--------------------------------------------------------------------------------
THE BACKEND ASSIGNMENT MATRIX
--------------------------------------------------------------------------------

| Component        | Primary Backend | Fallback Backend | Why Primary?              |
|------------------|-----------------|------------------|---------------------------|
| Music Generation | MLX             | PyTorch MPS      | ACE-Step native MLX       |
| DJ Script (LLM)  | MetalRT         | MLX (mlx-lm)     | 1.5x faster decode        |
| DJ Voice (TTS)   | MetalRT         | MLX (mlx-audio)  | 178ms vs 493ms for 4 words|
| Latent Morph     | MLX (GPU ops)   | NumPy (CPU)      | GPU-accelerated slerp     |
| Audio I/O        | CoreAudio       | sounddevice      | Native macOS, 5.8ms       |

================================================================================

3. COMPONENT-BY-COMPONENT BACKEND MAP
================================================================================

3.1 MUSIC GENERATION -- ACE-STEP 1.5 -> MLX
--------------------------------------------------------------------------------

Model:      ACE-Step 1.5 2B DiT (sprint target) / 4B XL (stretch goal)
Backend:    MLX (native)
Weights:    ~4.7GB (2B) / ~9GB (4B XL)
Runtime:    ~6.5GB (2B) / ~12GB (4B XL)
Quality:    Beats Suno v4.5 (2B) / rivals Suno v5 (4B XL)
Speed:      <2s per song on A100; <10s on RTX 3090; target RTF < 0.5 on M5

Source code location: pipeline/music_gen.py
ACE-Step repo:        https://github.com/ace-step/ACE-Step-1.5
Paper:                https://arxiv.org/abs/2602.00744
HF Hub:               https://huggingface.co/ACE-Step

Why MLX:
  - ACE-Step explicitly supports MLX backend (see repo README)
  - Native Apple Silicon GPU utilization without PyTorch overhead
  - The ACE-Step 1D waveform VAE and DiT are implemented in MLX

Why NOT MetalRT:
  - MetalRT does not support ACE-Step architecture (DiT + 1D VAE)
  - MetalRT's supported model list is fixed and does not include music models

Why NOT PyTorch MPS:
  - PyTorch MPS is slower than MLX on Apple Silicon (known from mlx-lm benchmarks)
  - MLX has better memory management for unified memory architectures
  - ACE-Step developers optimized for MLX specifically

3.2 DJ SCRIPT GENERATION -- QWEN3-4B -> METALRT (PRIMARY), MLX (FALLBACK)
--------------------------------------------------------------------------------

Model:      Qwen3-4B 4-bit
Backend:    MetalRT (primary) / MLX via mlx-lm (fallback)
Weights:    ~2.5GB
Speed:      186 tok/s decode (MetalRT) / ~120 tok/s (MLX estimate)
Latency:    <1s for 128-token script

Source code location: pipeline/dj_interstitial.py
MetalRT benchmarks:   https://huggingface.co/blog/runanywhere/metalrt-fastest-inference-apple-silicon
Qwen3 info:           https://huggingface.co/Qwen/Qwen3-4B
mlx-lm:               https://github.com/ml-explore/mlx-lm

Why MetalRT:
  - 186 tok/s decode speed vs MLX's ~120 tok/s (estimated)
  - Lower latency for DJ script generation (<1s target)
  - Proven stable on Apple Silicon (M4 Max benchmarks published)

Why MLX fallback:
  - If MetalRT C API is unstable or model format incompatible
  - mlx-lm supports Qwen3-4B natively with GGUF weights
  - Zero-cost fallback -- same weights, different loader

3.3 DJ VOICE SYNTHESIS -- KOKORO-82M -> METALRT (PRIMARY), MLX (FALLBACK)
--------------------------------------------------------------------------------

Model:      Kokoro-82M
Backend:    MetalRT (primary) / MLX via mlx-audio (fallback)
Weights:    ~300MB
Speed:      178ms for 4 words (MetalRT) / 493ms (mlx-audio)
Latency:    <600ms for typical DJ script (10-20 words)

Source code location: pipeline/dj_interstitial.py (method _synthesize_kokoro)
MetalRT benchmarks:   https://huggingface.co/blog/runanywhere/metalrt-fastest-inference-apple-silicon
Kokoro HF:            https://huggingface.co/hexgrad/Kokoro-82M
mlx-audio:            https://github.com/ml-explore/mlx-audio

Why MetalRT:
  - 1.52x faster than mlx-audio (178ms vs 493ms for 4 words)
  - This speed difference is perceptible -- <200ms feels "instant"
  - 493ms starts to feel like a delay in a live broadcast context

Why MLX fallback:
  - mlx-audio supports Kokoro if MetalRT is unavailable
  - Same model weights, different inference path

Why NOT CosyVoice2:
  - CosyVoice2 has no native Apple Silicon GPU acceleration
  - Open issue: https://github.com/FunAudioLLM/CosyVoice/issues/134
  - On MPS: 800ms-1.5s per sentence (too slow)
  - Memory: 3-4GB (too large alongside ACE-Step)

3.4 FUSION TRANSITION ENGINE -> MLX (GPU OPS) / NUMPY (CPU)
--------------------------------------------------------------------------------

Operation:  Spherical linear interpolation (slerp) in 64-dim latent space
Backend:    MLX for GPU-accelerated math / NumPy for CPU fallback
Memory:     <100MB working memory per morph
Input:      Final latent frame of Track A, first latent frame of Track B
Output:     Transition audio via ACE-Step VAE decoder

Source code location: pipeline/fusion_engine.py
ACE-Step VAE specs:   64-dim @ 25Hz, 1920x compression (from paper)

Why MLX:
  - Latent interpolation is pure linear algebra (matrix ops)
  - MLX executes on GPU with zero copy from unified memory
  - NumPy fallback works but is slower for large batch interpolation

Why NOT MetalRT:
  - MetalRT is a model inference engine, not a general linear algebra library
  - No need for MetalRT's model-loading overhead for simple slerp
  - MLX is purpose-built for this type of GPU math on Apple Silicon

3.5 AUDIO BROADCAST I/O -> COREAUDIO (VIA SOUNDDEVICE)
--------------------------------------------------------------------------------

Backend:    CoreAudio (via Python sounddevice library)
Latency:    5.8ms at 256 frames / 44.1kHz
Buffer:     120-300 seconds pre-filled stereo float32

Source code location: pipeline/broadcast.py
sounddevice:          https://python-sounddevice.readthedocs.io/
CoreAudio docs:       https://developer.apple.com/documentation/coreaudio

Why CoreAudio:
  - Native macOS audio stack, lowest system overhead
  - sounddevice provides clean Python bindings
  - 5.8ms latency is imperceptible for broadcast

Why NOT AudioDriverKit:
  - AudioDriverKit is for writing kernel-level audio drivers
  - Requires DriverKit entitlement and code signing
  - Overkill for a user-space application; adds weeks of engineering
  - CoreAudio at 256 frames is sufficient until inference drops below 50ms

================================================================================

4. FULL SYSTEM ARCHITECTURE
================================================================================

  +-------------------------------------------------------------+
  |                    INFINITE ECHO v2.0                       |
  |                    Apple M5, 24GB Unified                    |
  |                    16GB allocated to app                     |
  +-------------------------------------------------------------+
  |                                                             |
  |  +------------------+    +------------------+               |
  |  |  ACE-Step 1.5    |    |  Qwen3-4B        |               |
  |  |  2B DiT          |    |  4-bit LLM       |               |
  |  |  ~6.5 GB         |    |  ~2.5 GB         |               |
  |  |  BACKEND: MLX    |    |  BACKEND: MetalRT|               |
  |  +--------+---------+    +--------+---------+               |
  |           |                       |                         |
  |           v                       v                         |
  |  +--------+---------+    +--------+---------+               |
  |  |  1D Waveform VAE |    |  DJ Script       |               |
  |  |  64-dim @ 25Hz   |    |  (text output)   |               |
  |  +--------+---------+    +--------+---------+               |
  |           |                       |                         |
  |           v                       v                         |
  |  +--------+---------+    +--------+---------+               |
  |  |  Track Audio     |    |  Kokoro-82M      |               |
  |  |  (48kHz stereo)  |    |  ~0.3 GB         |               |
  |  +--------+---------+    |  BACKEND: MetalRT|               |
  |           |              +--------+---------+               |
  |           |                       |                         |
  |           v                       v                         |
  |  +--------+---------+    +--------+---------+               |
  |  |  Fusion Engine   |<---|  DJ Audio        |               |
  |  |  (slerp morph)   |    |  (44.1kHz)       |               |
  |  |  BACKEND: MLX    |    +------------------+               |
  |  +--------+---------+                                       |
  |           |                                                 |
  |           v                                                 |
  |  +--------+---------+                                       |
  |  |  Ring Buffer     |                                       |
  |  |  120s stereo     |                                       |
  |  |  ~42 MB          |                                       |
  |  +--------+---------+                                       |
  |           |                                                 |
  |           v                                                 |
  |  +--------+---------+                                       |
  |  |  CoreAudio       |                                       |
  |  |  OutputStream    |                                       |
  |  |  256-frame cb    |                                       |
  |  +------------------+                                       |
  |                                                             |
  +-------------------------------------------------------------+

================================================================================

5. MEMORY BUDGET (16GB HARD CEILING)
================================================================================

SPRINT TARGET: ACE-Step 1.5 2B + Qwen3-4B + Kokoro (ALL RESIDENT)
--------------------------------------------------------------------------------

  ACE-Step 1.5 2B DiT (weights + runtime):  ~6.5 GB
  Qwen3-4B 4-bit (MetalRT/MLX):             ~2.5 GB
  Kokoro-82M (MetalRT):                     ~0.3 GB
  Qwen3 KV cache (128 tokens):              ~0.2 GB
  Audio ring buffer (120s stereo @ 44.1k):  ~0.04 GB
  MLX/Metal runtime overhead:               ~1.0 GB
  Application code + Python runtime:        ~0.5 GB
  Fusion Engine working memory:             ~0.1 GB
  Headroom (safety margin):                 ~4.96 GB
  ------------------------------------------------------------------
  TOTAL:                                    ~16.0 GB

All three models stay resident simultaneously. No hot-swapping needed.
The 4.96GB headroom is massive -- we could add FastVoice RAG or upgrade
to ACE-Step 4B XL without changing the architecture.

STRETCH GOAL: ACE-Step 1.5 4B XL + Qwen3-4B + Kokoro
--------------------------------------------------------------------------------

  ACE-Step 1.5 4B XL (weights + runtime):   ~12.0 GB
  Qwen3-4B 4-bit:                           ~2.5 GB
  Kokoro-82M:                               ~0.3 GB
  Buffers + overhead:                       ~1.0 GB
  ------------------------------------------------------------------
  TOTAL:                                    ~15.8 GB
  HEADROOM:                                 ~0.2 GB

Viable but tight. Only after 2B is proven stable.

================================================================================

6. DATA FLOW (TRACK A -> DJ -> FUSION -> TRACK B)
================================================================================

STEP 1: GENERATE TRACK A
  ACE-Step 1.5 (MLX) receives prompt: "Ambient lo-fi with soft piano"
  LM planner (Qwen3-0.6B, part of ACE-Step) creates song blueprint
  DiT generates audio conditioned on blueprint
  1D VAE decodes to 48kHz stereo waveform
  Track A audio + latent embeddings (64-dim @ 25Hz) are stored

STEP 2: PLAY TRACK A
  Track A audio is resampled to 44.1kHz and written to ring buffer
  CoreAudio callback reads from ring buffer and outputs to speakers
  Buffer drains at 1 second per second of playback

STEP 3: GENERATE DJ INTERSTITIAL
  Qwen3-4B (MetalRT) receives prompt with Track A and Track B metadata
  Generates 1-2 sentence script (<128 tokens, <1s generation)
  Kokoro (MetalRT) synthesizes script to audio (<600ms)
  DJ audio is written to ring buffer ahead of Track A's end

STEP 4: FUSION TRANSITION
  Extract final latent frame of Track A (64-dim vector)
  Extract first latent frame of Track B (64-dim vector)
  MLX computes slerp interpolation over 24 steps
  Each interpolated latent is decoded through ACE-Step VAE
  Transition audio (3 seconds) is written to ring buffer

STEP 5: PLAY TRACK B
  Track B audio is written to ring buffer
  Playback continues seamlessly from transition

LOOP: Return to Step 1 for Track C

================================================================================

7. TECHNOLOGY DEEP DIVES WITH SOURCES
================================================================================

7.1 ACE-STEP 1.5 (MUSIC GENERATION)
--------------------------------------------------------------------------------

Repository:    https://github.com/ace-step/ACE-Step-1.5
Hugging Face:  https://huggingface.co/ACE-Step
Paper:         https://arxiv.org/abs/2602.00744
Project page:  https://ace-step.github.io/ace-step-v1.5.github.io/
License:       MIT
Release date:  April 2026 (v0.1.7)

Architecture:
  - Hybrid Language Model + Diffusion Transformer
  - LM: Qwen3-0.6B planner (Chain-of-Thought song blueprint generation)
  - DiT: ~2B or ~4B parameter diffusion transformer
  - VAE: 1D waveform domain, 48kHz stereo, 64-dim latents @ 25Hz
  - Compression: 1920x via 1D convolutional VAE
  - Tokenizer: Finite Scalar Quantization (FSQ) -> 5Hz discrete codes
  - Training: Intrinsic reinforcement learning (no external reward model)

Performance claims:
  - <2s per full song on A100
  - <10s per full song on RTX 3090
  - <4GB VRAM for small configs
  - 50+ languages for lyrics and prompts
  - Quality: Beats Suno v4.5 (2B), rivals Suno v5 (4B XL)

Installation:
  curl -LsSf https://astral.sh/uv/install.sh | sh
  git clone https://github.com/ACE-Step/ACE-Step-1.5.git
  cd ACE-Step-1.5
  uv sync
  uv run acestep

Apple Silicon support:
  - Native MLX backend confirmed in repository
  - Portable macOS package available
  - Models auto-download on first run

7.2 METALRT INFERENCE ENGINE
--------------------------------------------------------------------------------

Company:       RunAnywhere, Inc. (YC W26)
Repository:    https://github.com/RunanywhereAI/metalrt-binaries
Blog post:     https://huggingface.co/blog/runanywhere/metalrt-fastest-inference-apple-silicon
Date:          March 12, 2026
License:       Proprietary (closed source)
Distribution:  RCLI or GitHub Releases (no pip package)

What it is:
  MetalRT is a C++ inference engine that programs the Metal GPU directly
  with no abstraction layers. It avoids the overhead of PyTorch/MLX's
  higher-level APIs by generating Metal shaders tuned for each model.

Benchmarks (M4 Max, 64GB):
  TTS (Kokoro-82M):
    4 words:  178ms  (vs mlx-audio 493ms)
    10 words: 230ms
    36 words: 604ms

  LLM Decode:
    Qwen3-0.6B: 658 tok/s
    Qwen3-4B:   186 tok/s

  STT (Whisper Tiny):
    70s audio transcribed in 101ms

Supported models (v0.2.1):
  LLMs: Qwen3-0.6B, Qwen3-4B, Llama-3.2-3B (4-bit only)
  TTS:  Kokoro-82M
  STT:  Whisper Tiny (4-bit)

C API components:
  - libmetalrt.dylib
  - default.metallib
  - metalrt_c_api.h

Python integration:
  Our codebase provides ctypes bindings in infra/metalrt_bindings.py
  This maps the C API to Python without external dependencies.

Limitations:
  - Closed source; cannot add new model architectures
  - Fixed model list; ACE-Step is NOT supported
  - macOS Apple Silicon only (arm64)
  - 4-bit quantization only for LLMs

7.3 MLX FRAMEWORK
--------------------------------------------------------------------------------

Repository:    https://github.com/ml-explore/mlx
Documentation: https://ml-explore.github.io/mlx/
Organization:  Apple / ml-explore
License:       MIT

What it is:
  MLX is Apple's open-source machine learning framework designed
  specifically for Apple Silicon. It features:
  - Unified memory (CPU and GPU share the same memory pool)
  - Lazy evaluation (operations are compiled into fused kernels)
  - Native Python API (feels like NumPy but runs on GPU)

Key subprojects used by Infinite Echo:
  mlx-lm:      https://github.com/ml-explore/mlx-lm
               LLM inference for models ported to MLX (Qwen, Llama, etc.)

  mlx-audio:   https://github.com/ml-explore/mlx-audio
               Audio generation and TTS (Kokoro, etc.)

Why MLX for ACE-Step:
  - ACE-Step developers explicitly optimized for MLX
  - Zero-copy memory between CPU and GPU (unified memory)
  - Better memory management than PyTorch MPS for large models
  - Lazy evaluation enables automatic kernel fusion

MLX vs MetalRT performance:
  - MLX is a framework; MetalRT is a specialized inference engine
  - MetalRT is faster for its supported models (1.5x for TTS)
  - MLX is more flexible (any model can be ported)
  - For Infinite Echo: MetalRT for speed-critical paths (DJ), MLX for
    everything else (music, morphing)

7.4 QWEN3-4B (DJ REASONING MODEL)
--------------------------------------------------------------------------------

Repository:    https://huggingface.co/Qwen/Qwen3-4B
Organization:  Alibaba Cloud (Qwen series)
License:       Apache 2.0 (code), Qwen License (weights)

Specs:
  - 4B parameters
  - 4-bit quantized: ~2.5GB footprint
  - Supports thinking mode (CoT) and non-thinking mode
  - Multilingual (English, Chinese, and 100+ others)

Why Qwen3-4B instead of Gemma 4:
  - Gemma 4 26B-A4B: ~15GB (impossible alongside ACE-Step in 16GB)
  - Qwen3-4B at 2.5GB leaves room for music model + buffers
  - Qwen3-4B has excellent instruction following for creative tasks
  - MetalRT supports Qwen3-4B natively (186 tok/s decode)

Inference backends:
  Primary:  MetalRT (186 tok/s, fastest)
  Fallback: mlx-lm (load with mlx_lm.load(), generate with mlx_lm.generate())

7.5 KOKORO-82M (TTS ENGINE)
--------------------------------------------------------------------------------

Repository:    https://huggingface.co/hexgrad/Kokoro-82M
Author:        hexgrad
License:       Apache 2.0

Specs:
  - 82M parameters
  - Footprint: ~300MB
  - Languages: English (primary), some multilingual support
  - Voice styles: Multiple speakers available via voice packs

Why Kokoro instead of CosyVoice2:
  - Kokoro: 300MB, 178ms (MetalRT) / 493ms (MLX)
  - CosyVoice2: 3-4GB, 800ms-1.5s (MPS), no native Apple Silicon support
  - CosyVoice2 has better emotion control but is too heavy for 16GB
  - Kokoro fits alongside ACE-Step + Qwen3 with massive headroom

Inference backends:
  Primary:  MetalRT (178ms for 4 words)
  Fallback: mlx-audio (493ms for 4 words)

Emotional control:
  Kokoro supports speed adjustment only (0.5x - 2.0x)
  We map track mood to speed: calm -> 0.9x, energetic -> 1.1x
  Full emotion control (prosody, pitch) requires CosyVoice2 (deferred)

7.6 COREAUDIO (BROADCAST I/O)
--------------------------------------------------------------------------------

Framework:     CoreAudio (macOS system framework)
Python binding: sounddevice (PortAudio wrapper)
Documentation:  https://developer.apple.com/documentation/coreaudio

Configuration:
  - Sample rate: 44.1 kHz (standard for audio distribution)
  - Bit depth: 32-bit float
  - Channels: 2 (stereo)
  - Callback buffer: 256 frames (~5.8ms latency)
  - Ring buffer: 120-300 seconds pre-fill

Why this configuration:
  - 44.1kHz is the Red Book audio standard; all models output compatible rates
  - 32-bit float prevents clipping during transitions and crossfades
  - 256-frame callback is small enough for low latency but large enough
    to avoid CPU thrashing
  - 120s ring buffer ensures 2 minutes of audio exists before any model
    operation could cause a stall

================================================================================

8. ARCHITECTURE DECISION RECORDS (ALL ADRs)
================================================================================

ADR-001: 16GB Hard Ceiling
  Status: ACCEPTED
  Decision: Only 16GB of 24GB unified memory is allocated to Infinite Echo.
  Rationale: macOS + development tools + headroom consume ~8GB.
  Consequence: Every model choice is constrained by memory footprint.
  Source: Internal project constraint (user specification)

ADR-002: ACE-Step 1.5 as Music Model (replaces LeVo)
  Status: ACCEPTED
  Decision: Use ACE-Step 1.5 2B DiT as the primary music generator.
  Rationale: Smaller (~6.5GB vs ~10GB), faster, higher quality than LeVo.
            Native MLX support. MIT license. Beats Suno v4.5.
  Consequence: Must use MLX backend (MetalRT does not support ACE-Step).
  Source: https://github.com/ace-step/ACE-Step-1.5
          https://arxiv.org/abs/2602.00744

ADR-002a: ACE-Step 2B as Sprint Target, 4B XL as Stretch
  Status: ACCEPTED
  Decision: Target 2B variant for sprint, evaluate 4B XL in Phase 2.
  Rationale: 2B gives 5GB headroom; 4B XL leaves only 0.2GB margin.
  Consequence: Sprint is safer; quality upgrade path is clear.
  Source: Memory budget calculations (Section 5)

ADR-003: Qwen3-4B as DJ Reasoning Model
  Status: ACCEPTED
  Decision: Use Qwen3-4B 4-bit (~2.5GB) for DJ script generation.
  Rationale: Largest LLM that fits alongside ACE-Step in 16GB.
            Gemma 4 at 15GB is impossible without hot-swapping.
  Consequence: DJ scripts are simpler than what Gemma 4 could produce.
  Source: https://huggingface.co/Qwen/Qwen3-4B

ADR-004: MetalRT for LLM and TTS
  Status: ACCEPTED
  Decision: Use MetalRT as primary backend for Qwen3-4B and Kokoro.
  Rationale: 1.5x faster than MLX for TTS (178ms vs 493ms).
            186 tok/s decode for LLM.
            Sub-200ms perceptual threshold for "instant" DJ response.
  Consequence: Dependent on RunAnywhere's proprietary binary releases.
               Must provide MLX fallback for stability.
  Source: https://huggingface.co/blog/runanywhere/metalrt-fastest-inference-apple-silicon

ADR-004a: MLX Fallback for LLM and TTS
  Status: ACCEPTED
  Decision: Implement mlx-lm and mlx-audio fallbacks for Qwen3 and Kokoro.
  Rationale: If MetalRT is unstable or model format incompatible, the system
            must not fail. MLX supports the same models via different loaders.
  Consequence: Slightly more code complexity (dual backend paths).
  Source: https://github.com/ml-explore/mlx-lm
          https://github.com/ml-explore/mlx-audio

ADR-005: MLX for Music Generation and Latent Morphing
  Status: ACCEPTED
  Decision: Use MLX for ACE-Step 1.5 inference and Fusion Engine math.
  Rationale: ACE-Step has native MLX backend. MLX is optimal for GPU linear
            algebra (slerp interpolation). Unified memory avoids copies.
  Consequence: Cannot leverage MetalRT's speedups for these components.
  Source: https://github.com/ace-step/ACE-Step-1.5 (MLX support confirmed)
          https://github.com/ml-explore/mlx

ADR-006: CoreAudio for Broadcast Output
  Status: ACCEPTED
  Decision: Use CoreAudio via sounddevice for audio output.
  Rationale: Native macOS, lowest engineering cost, 5.8ms latency.
            AudioDriverKit requires kernel-level development.
  Consequence: Not the absolute lowest latency possible, but sufficient.
  Source: https://python-sounddevice.readthedocs.io/

ADR-007: No Model Hot-Swapping in Sprint
  Status: ACCEPTED
  Decision: All models stay resident. No loading/unloading during broadcast.
  Rationale: ACE-Step 2B (6.5GB) + Qwen3-4B (2.5GB) + Kokoro (0.3GB) = 9.3GB.
            This leaves 6.7GB headroom -- no need for complex swap logic.
  Consequence: Cannot use Gemma 4. Simpler scheduler implementation.
  Source: Memory budget (Section 5)

ADR-008: No JAX-MPS for Latent Morphing
  Status: ACCEPTED
  Decision: Use native MLX instead of JAX-MPS for morphing kernels.
  Rationale: JAX-MPS adds translation overhead (JAX -> StableHLO -> MLX).
            At 16GB with tight margins, direct MLX is more efficient.
  Consequence: Cannot reuse JAX research code directly.
  Source: https://github.com/tillahoffmann/jax-mps
          https://developer.apple.com/metal/jax/

ADR-009: No CosyVoice2 for TTS
  Status: ACCEPTED
  Decision: Use Kokoro instead of CosyVoice2 for voice synthesis.
  Rationale: CosyVoice2 has no Apple Silicon GPU acceleration (open issue #134).
            Uses 3-4GB on MPS. Kokoro is 300MB and 5x faster.
  Consequence: Limited emotional control (speed only). No native emotion vectors.
  Source: https://github.com/FunAudioLLM/CosyVoice/issues/134

================================================================================

9. SOURCE BIBLIOGRAPHY
================================================================================

[1]  S. Monga, "MetalRT: The Fastest AI Inference Engine for Apple
     Silicon," Hugging Face Blog, March 12, 2026.
     URL: https://huggingface.co/blog/runanywhere/metalrt-fastest-inference-apple-silicon

[2]  RunAnywhere, Inc., "MetalRT: First Complete AI Inference Engine for
     Apple Silicon," RunAnywhere Blog, March 2026.
     URL: https://www.runanywhere.ai/blog/metalrt-speech-fastest-stt-tts-apple-silicon

[3]  RunAnywhereAI, "Pre-built MetalRT binaries for RCLI," GitHub, 2026.
     URL: https://github.com/RunanywhereAI/metalrt-binaries

[4]  ACE Studio, "ACE-Step 1.5: Pushing the Boundaries of Open-Source Music
     Generation," arXiv:2602.00744v1, January 31, 2026.
     URL: https://arxiv.org/abs/2602.00744

[5]  ACE Studio, "ACE-Step-1.5 GitHub Repository," GitHub, 2026.
     URL: https://github.com/ace-step/ACE-Step-1.5

[6]  ACE Studio, "ACE-Step Hugging Face Model Hub," Hugging Face, 2026.
     URL: https://huggingface.co/ACE-Step

[7]  ACE Studio, "ACE-Step 1.5 Project Page," 2026.
     URL: https://ace-step.github.io/ace-step-v1.5.github.io/

[8]  Alibaba Cloud, "Qwen3-4B," Hugging Face, 2026.
     URL: https://huggingface.co/Qwen/Qwen3-4B

[9]  hexgrad, "Kokoro-82M," Hugging Face, 2025.
     URL: https://huggingface.co/hexgrad/Kokoro-82M

[10] FunAudioLLM, "CosyVoice2-0.5B," Hugging Face, 2025.
     URL: https://huggingface.co/FunAudioLLM/CosyVoice2-0.5B

[11] FunAudioLLM, "CosyVoice GPU acceleration issue #134," GitHub.
     URL: https://github.com/FunAudioLLM/CosyVoice/issues/134

[12] ml-explore, "MLX: An array framework for Apple Silicon," GitHub.
     URL: https://github.com/ml-explore/mlx

[13] ml-explore, "mlx-lm: LLMs on Apple Silicon," GitHub.
     URL: https://github.com/ml-explore/mlx-lm

[14] ml-explore, "mlx-audio: Audio generation on Apple Silicon," GitHub.
     URL: https://github.com/ml-explore/mlx-audio

[15] T. Hoffmann, "jax-mps: A JAX backend for Apple Metal," GitHub, 2025.
     URL: https://github.com/tillahoffmann/jax-mps

[16] Apple Inc., "Accelerated JAX on Mac," Apple Developer, 2025.
     URL: https://developer.apple.com/metal/jax/

[17] Google, "Gemma 4: Our most capable open models to date,"
     Google Blog, February 2026.
     URL: https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/

[18] Apple Inc., "CoreAudio," Apple Developer Documentation.
     URL: https://developer.apple.com/documentation/coreaudio

[19] Apple Inc., "AudioDriverKit," Apple Developer Documentation.
     URL: https://developer.apple.com/documentation/audiodriverkit/

[20] python-sounddevice, "sounddevice documentation," ReadTheDocs.
     URL: https://python-sounddevice.readthedocs.io/

================================================================================

10. FILE INDEX
================================================================================

DOCUMENTATION
  docs/DEEP_DIVE_METALRT_SPRINT.md     -- Legacy deep dive (LeVo era)
  docs/ARCHITECTURE_AND_SOURCES.md     -- This document

INFRASTRUCTURE
  infra/metalrt_bindings.py            -- Python ctypes wrapper for MetalRT C API

PIPELINE
  pipeline/music_gen.py                -- ACE-Step 1.5 music generation
  pipeline/dj_interstitial.py          -- Qwen3-4B script + Kokoro TTS
  pipeline/fusion_engine.py            -- Latent slerp morph between tracks
  pipeline/scheduler.py                -- Radio state machine
  pipeline/broadcast.py                -- Ring buffer + CoreAudio output
  pipeline/radio_station.py            -- Integration entry point

BENCHMARKS
  bench/                                 -- Performance measurement scripts

TESTS
  tests/                                 -- Unit tests for pipeline components

================================================================================
END OF DOCUMENT
================================================================================
