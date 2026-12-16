"""Black-box acceptance & regression tests for Milestone 4 (R4: Multi-Process Look-Ahead, Streaming & Speedups).

Covers SPEC.md §5.3, §6 M4, §7, and §8.4 without model downloads or multi-GB weight loads:
1. ProcessLookAheadClient (`spawn` + `SharedMemory`, `use_mock=True`):
   - Runs ACE-Step generation in a distinct OS PID concurrently with main-process work.
   - Transfers 48kHz stereo `float32` audio and `(T, 64)` latents over `SharedMemory`.
   - `invalidate_queue()` / `stop()` / `unload()` cleanly drains and unlinks all SHM segments.
2. Network streaming sink (`StreamBroadcastHub` + `wav_stream_generator` + `mp3_stream_generator` + FastAPI routes):
   - Streams valid 44-byte RIFF/WAV header (48kHz, 2ch, 16-bit) + live PCM frames.
   - Streams MP3 via `ffmpeg` (when installed) and terminates `ffmpeg` cleanly on disconnect.
   - Slow/full subscriber drops oldest chunks without blocking `AudioBuffer.read()`.
3. ACE-Step optimizations (`pipeline/acestep_optimizations.py`):
   - Instruction-prefix KV-cache numerical equivalence (`< 1e-4`) vs uncached forward using `DynamicCache`,
     plus fallback on `batch_size > 1` / prefix mismatch and `[Instrumental]` shortcut caching.
   - Non-tiled VAE decode (`mlx_vae_chunk_size >= 1536`) with `(MemoryError, RuntimeError)` OOM fallback to `512`.
4. `radio_station.py` CLI flags (`--mp-look-ahead`, `--no-mp-look-ahead`, `--stream`, `--no-stream`,
   `--stream-port`, `--acestep-opt`, `--no-acestep-opt`).
"""

from __future__ import annotations

import inspect
from multiprocessing import shared_memory
import os
import shutil
import struct
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import psutil
import pytest
import torch
from fastapi.testclient import TestClient
from transformers.cache_utils import DynamicCache

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pipeline.acestep_optimizations as opt_mod
import pipeline.mp_music_worker as mp_mod
import pipeline.radio_station as radio_station_mod
import pipeline.stream_sink as stream_mod
import pipeline.web_server as web_server_mod
from pipeline.broadcast import AudioBuffer, BLOCK_SIZE, CHANNELS, SAMPLE_RATE
from pipeline.fusion_engine import FusionEngine
from pipeline.scheduler import DJScript, RadioScheduler, Track


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _attach_hub_to_buffer(hub, buf: AudioBuffer) -> None:
    if hasattr(hub, "attach") and callable(hub.attach):
        hub.attach(buf)
        return
    for method_name in ("on_audio", "push_samples", "publish", "broadcast", "write_chunk"):
        fn = getattr(hub, method_name, None)
        if callable(fn):
            buf.add_tap(fn)
            return
    raise AttributeError("StreamBroadcastHub has no attach/tap callback method")


def _apply_acestep_opts(dit_handler):
    for fn_name in (
        "apply_acestep_optimizations",
        "install_acestep_optimizations",
        "optimize_dit_handler",
        "enable_acestep_optimizations",
    ):
        fn = getattr(opt_mod, fn_name, None)
        if callable(fn):
            return fn(dit_handler)
    raise AttributeError("pipeline.acestep_optimizations has no recognized apply/install function")


# ---------------------------------------------------------------------------
# 1. Multi-process `spawn` worker & SharedMemory cleanup
# ---------------------------------------------------------------------------


def test_mp_look_ahead_worker_separate_pid_shm_and_zero_leaks(monkeypatch):
    """ProcessLookAheadClient runs in separate spawn PID, transfers 48kHz audio via SHM, and unlinks all SHM."""
    opened_shm_names: list[str] = []
    orig_shm = shared_memory.SharedMemory

    def tracked_shm(*args, **kwargs):
        shm = orig_shm(*args, **kwargs)
        if not kwargs.get("create", False):
            opened_shm_names.append(shm.name)
        return shm

    monkeypatch.setattr(shared_memory, "SharedMemory", tracked_shm)
    if hasattr(mp_mod, "shared_memory"):
        monkeypatch.setattr(mp_mod.shared_memory, "SharedMemory", tracked_shm)

    client_cls = getattr(mp_mod, "ProcessLookAheadClient")
    sig = inspect.signature(client_cls.__init__)
    kwargs = {}
    for k, v in (
        ("use_mock", True),
        ("config_path", "acestep-v15-turbo"),
        ("backend", "mlx"),
        ("device", "mps"),
        ("init_llm", False),
    ):
        if k in sig.parameters:
            kwargs[k] = v

    client = client_cls(**kwargs)
    try:
        # Verify distinct worker OS PID
        worker_pid = getattr(client, "worker_pid", None)
        if worker_pid is None and getattr(client, "_process", None) is not None:
            worker_pid = client._process.pid
        assert worker_pid is not None and worker_pid != os.getpid(), (
            f"Worker must run in a distinct OS process (got {worker_pid} vs {os.getpid()})"
        )

        # Simulate concurrent main-process TTS/UI work alongside worker generation
        concurrent_work_done = threading.Event()

        def main_process_concurrent_task():
            time.sleep(0.05)
            concurrent_work_done.set()

        t = threading.Thread(target=main_process_concurrent_task)
        t.start()

        track, metrics = client.generate(
            prompt="Midnight cosmic synthwave",
            duration_seconds=1.5,
            genre="synthwave",
            mood="nocturnal",
        )
        t.join(timeout=2.0)
        assert concurrent_work_done.is_set()

        expected_len = int(round(1.5 * SAMPLE_RATE)) * CHANNELS
        assert isinstance(track, Track)
        assert len(track.audio_samples) == expected_len
        assert track.audio_samples.dtype == np.float32
        if track.latent_embeddings is not None:
            assert track.latent_embeddings.ndim == 2
            assert track.latent_embeddings.shape[1] == 64
        assert len(opened_shm_names) >= 1, "Expected SharedMemory transfer from worker to parent"

        # Exercise queue invalidation / prefetch drain if exposed
        if hasattr(client, "submit"):
            client.submit(prompt="Queued track 1", duration_seconds=1.0)
            client.submit(prompt="Queued track 2", duration_seconds=1.0)
            time.sleep(0.2)
        if hasattr(client, "invalidate_queue"):
            client.invalidate_queue()
    finally:
        client.unload()

    # Worker process must exit cleanly
    proc = getattr(client, "_process", None)
    if proc is not None:
        assert not proc.is_alive(), "Worker process stayed alive after unload()"

    # Every opened SHM segment must have been unlinked (zero leaked POSIX SHM segments)
    for shm_name in set(opened_shm_names):
        with pytest.raises(FileNotFoundError):
            s = orig_shm(name=shm_name, create=False)
            s.close()


# ---------------------------------------------------------------------------
# 2. Network streaming sink (WAV, MP3, slow subscriber non-blocking)
# ---------------------------------------------------------------------------


def test_stream_broadcast_hub_wav_and_nonblocking_slow_subscriber():
    """StreamBroadcastHub serves valid 48kHz stereo WAV header + PCM and drops slow subscribers without blocking."""
    buf = AudioBuffer(seconds=4, sample_rate=SAMPLE_RATE, channels=CHANNELS, min_buffer_seconds=0.5)
    hub_cls = getattr(stream_mod, "StreamBroadcastHub")
    hub = hub_cls()
    _attach_hub_to_buffer(hub, buf)

    # Slow subscriber that never drains its queue must NOT block AudioBuffer.read()
    slow_sub_id, slow_q = hub.subscribe()
    assert hub.subscriber_count == 1
    n_frames = int(1.0 * SAMPLE_RATE)
    t = np.arange(n_frames, dtype=np.float32) / SAMPLE_RATE
    sine = np.repeat((0.25 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)[:, None], CHANNELS, axis=1).ravel()
    buf.write(sine)

    t0 = time.perf_counter()
    for _ in range(100):
        buf.read(BLOCK_SIZE * CHANNELS)
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.5, f"Slow subscriber stalled AudioBuffer.read() ({elapsed:.2f}s)"
    assert slow_q.qsize() <= hub.queue_maxsize
    assert hub.dropped_chunks > 0
    hub.unsubscribe(slow_sub_id)
    assert hub.subscriber_count == 0
    assert slow_sub_id not in hub._subscribers

    # Now test live wav_stream_generator output
    wav_gen = hub.wav_stream_generator()
    buf.write(sine)

    stop_reader = threading.Event()

    def feed_reads():
        while not stop_reader.is_set() and buf.available_read() >= BLOCK_SIZE * CHANNELS:
            buf.read(BLOCK_SIZE * CHANNELS)
            time.sleep(0.002)

    reader_thread = threading.Thread(target=feed_reads, daemon=True)
    reader_thread.start()

    try:
        header = next(wav_gen)
        assert len(header) >= 44
        assert header[:4] == b"RIFF"
        assert header[8:12] == b"WAVE"
        assert header[12:16] == b"fmt "
        channels_hdr = struct.unpack_from("<H", header, 22)[0]
        sr_hdr = struct.unpack_from("<I", header, 24)[0]
        bits_hdr = struct.unpack_from("<H", header, 34)[0]
        assert channels_hdr == CHANNELS
        assert sr_hdr == SAMPLE_RATE
        assert bits_hdr == 16

        pcm_chunks = [header[44:]] if len(header) > 44 else []
        for _ in range(6):
            pcm_chunks.append(next(wav_gen))
        pcm_bytes = b"".join(pcm_chunks)
        assert len(pcm_bytes) > 0
        pcm_int16 = np.frombuffer(pcm_bytes, dtype=np.int16)
        assert np.any(pcm_int16 != 0), "Streamed WAV PCM payload was all zeros"
    finally:
        stop_reader.set()
        wav_gen.close()
        reader_thread.join(timeout=2.0)


def test_stream_broadcast_hub_mp3_and_fastapi_stream_endpoint():
    """Verify /stream.wav via FastAPI TestClient and clean ffmpeg termination in mp3_stream_generator."""
    buf = AudioBuffer(seconds=4, sample_rate=SAMPLE_RATE, channels=CHANNELS, min_buffer_seconds=0.5)
    hub = stream_mod.StreamBroadcastHub()
    _attach_hub_to_buffer(hub, buf)

    t1 = Track(
        title="Stream Test",
        audio_samples=np.full(SAMPLE_RATE * CHANNELS * 2, 0.15, dtype=np.float32),
        duration_seconds=2.0,
    )
    scheduler = RadioScheduler(
        buffer=buf,
        music_generator=lambda: t1,
        dj_generator=lambda c, n: DJScript("hi", np.zeros(100, dtype=np.float32), 0.1),
        fusion_obj=FusionEngine(),
        min_buffer_seconds=0.5,
    )
    scheduler.commit_initial_track(t1)

    app = web_server_mod.create_app(scheduler=scheduler, stream_hub=hub)

    # Feed audio once the /stream.wav subscriber connects, then close hub so TestClient completes cleanly.
    stop_feed = threading.Event()

    def feeder():
        chunk = np.full(BLOCK_SIZE * CHANNELS, 0.15, dtype=np.float32)
        deadline = time.perf_counter() + 3.0
        while hub.subscriber_count < 1 and time.perf_counter() < deadline and not stop_feed.is_set():
            time.sleep(0.005)
        for _ in range(20):
            if stop_feed.is_set():
                break
            if buf.available_read() < BLOCK_SIZE * CHANNELS:
                buf.write(chunk, block=False)
            buf.read(BLOCK_SIZE * CHANNELS)
            time.sleep(0.002)
        hub.close()

    t_feed = threading.Thread(target=feeder, daemon=True)
    t_feed.start()

    try:
        with TestClient(app) as client:
            with client.stream("GET", "/stream.wav") as resp:
                assert resp.status_code == 200
                collected = bytes(resp.read())
                assert collected[:4] == b"RIFF"
                assert collected[8:12] == b"WAVE"
                assert len(collected) > 44
                pcm = np.frombuffer(collected[44:], dtype=np.int16)
                assert np.any(pcm != 0)
    finally:
        stop_feed.set()
        hub.close()
        t_feed.join(timeout=2.0)

    # Test MP3 stream generator & zero leaked ffmpeg processes when ffmpeg is installed
    if shutil.which("ffmpeg"):
        hub2 = stream_mod.StreamBroadcastHub()
        _attach_hub_to_buffer(hub2, buf)
        mp3_gen = hub2.mp3_stream_generator()

        stop_mp3_feed = threading.Event()

        def mp3_feeder():
            samples = np.full(BLOCK_SIZE * CHANNELS, 0.2, dtype=np.float32)
            while not stop_mp3_feed.is_set():
                if hasattr(hub2, "on_audio"):
                    hub2.on_audio(samples)
                else:
                    buf.write(samples, block=False)
                    buf.read(BLOCK_SIZE * CHANNELS)
                time.sleep(0.003)

        t_mp3 = threading.Thread(target=mp3_feeder, daemon=True)
        t_mp3.start()
        try:
            mp3_bytes = bytearray()
            for _ in range(4):
                mp3_bytes.extend(next(mp3_gen))
                if len(mp3_bytes) > 0:
                    break
            assert len(mp3_bytes) > 0
        finally:
            stop_mp3_feed.set()
            mp3_gen.close()
            t_mp3.join(timeout=2.0)
            if hasattr(hub2, "close"):
                hub2.close()

        time.sleep(0.1)
        proc = psutil.Process(os.getpid())
        live_ffmpeg = [
            c for c in proc.children(recursive=True)
            if "ffmpeg" in (c.name() or "").lower() and c.status() != psutil.STATUS_ZOMBIE
        ]
        assert not live_ffmpeg, f"Leaked ffmpeg subprocesses after mp3_gen.close(): {live_ffmpeg}"


# ---------------------------------------------------------------------------
# 3. ACE-Step optimizations: Prefix KV-cache & Non-tiled VAE decode
# ---------------------------------------------------------------------------


def test_acestep_prefix_kv_cache_numerical_equivalence_and_fallbacks():
    """Prefix KV cache matches uncached encoder within <1e-4, falls back cleanly, and caches [Instrumental]."""
    torch.manual_seed(0)

    class CausalStubTextEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = torch.nn.Embedding(256, 16)
            self.call_count = 0

        def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache=False, **kwargs):
            self.call_count += 1
            x = self.emb(input_ids)  # [B, S, 16]
            if past_key_values is not None and past_key_values.get_seq_length() > 0:
                k_prev = past_key_values.layers[0].keys  # [B, 1, P, 16]
                v_prev = past_key_values.layers[0].values
                k_new = x.unsqueeze(1)
                k_all = torch.cat([k_prev, k_new], dim=2)
                p_len = k_prev.shape[2]
                # Causal cumulative sum over full history -> suffix output equals uncached full forward
                out_all = torch.cumsum(k_all.squeeze(1), dim=1)
                out = out_all[:, p_len:, :]
                if use_cache:
                    past_key_values.update(k_new, k_new, 0)
                return SimpleNamespace(last_hidden_state=out, past_key_values=past_key_values)

            out = torch.cumsum(x, dim=1)
            cache = past_key_values if past_key_values is not None else (DynamicCache() if use_cache else None)
            if use_cache and cache is not None:
                cache.update(x.unsqueeze(1), x.unsqueeze(1), 0)
            return SimpleNamespace(last_hidden_state=out, past_key_values=cache)

    class StubTokenizer:
        def __call__(self, text, return_tensors=None, **kwargs):
            ids = [ord(c) % 256 for c in text]
            if return_tensors == "pt":
                return SimpleNamespace(input_ids=torch.tensor([ids], dtype=torch.long))
            return SimpleNamespace(input_ids=ids)

        def encode(self, text, add_special_tokens=False):
            return [ord(c) % 256 for c in text]

    encoder = CausalStubTextEncoder()
    tokenizer = StubTokenizer()

    class StubDitHandler:
        def __init__(self):
            self.text_encoder = encoder
            self.text_tokenizer = tokenizer
            self.mlx_vae_chunk_size = 512

        def infer_text_embeddings(self, text_token_idss):
            return self.text_encoder(input_ids=text_token_idss, use_cache=False).last_hidden_state

        def infer_lyric_embeddings(self, lyric_token_ids):
            return self.text_encoder(input_ids=lyric_token_ids, use_cache=False).last_hidden_state

        def _mlx_decode_single(self, latents):
            return np.zeros((1, 2, 48000), dtype=np.float32)

    handler = StubDitHandler()

    # Capture uncached reference BEFORE optimization hook
    default_instr = getattr(
        opt_mod,
        "DEFAULT_DIT_INSTRUCTION",
        "Fill the audio semantic mask based on the given conditions:",
    )
    prefix_str = f"# Instruction\n{default_instr}\n\n# Caption\n"
    full_str_1 = prefix_str + "warm lo-fi analog pads"
    full_str_2 = prefix_str + "bright synthwave pulse"
    ids_1 = tokenizer(full_str_1, return_tensors="pt").input_ids
    ids_2 = tokenizer(full_str_2, return_tensors="pt").input_ids
    batch_2 = torch.cat([ids_1[:, : min(ids_1.shape[1], ids_2.shape[1])], ids_2[:, : min(ids_1.shape[1], ids_2.shape[1])]], dim=0)
    mismatch_ids = tokenizer("Different prefix entirely: ambient rain", return_tensors="pt").input_ids

    with torch.no_grad():
        ref_1 = handler.infer_text_embeddings(ids_1).clone()
        ref_2 = handler.infer_text_embeddings(ids_2).clone()
        ref_batch = handler.infer_text_embeddings(batch_2).clone()
        ref_mismatch = handler.infer_text_embeddings(mismatch_ids).clone()

    _apply_acestep_opts(handler)

    # 1. Exact/numerical equivalence for batch_size == 1 matching prefix
    with torch.no_grad():
        opt_1 = handler.infer_text_embeddings(ids_1)
        opt_2 = handler.infer_text_embeddings(ids_2)
        assert float(torch.max(torch.abs(opt_1 - ref_1))) < 1e-4
        assert float(torch.max(torch.abs(opt_2 - ref_2))) < 1e-4

        # 2. Fallback on batch_size > 1 and prefix mismatch
        opt_batch = handler.infer_text_embeddings(batch_2)
        opt_mismatch = handler.infer_text_embeddings(mismatch_ids)
        assert float(torch.max(torch.abs(opt_batch - ref_batch))) < 1e-4
        assert float(torch.max(torch.abs(opt_mismatch - ref_mismatch))) < 1e-4

        # 3. [Instrumental] lyric shortcut cache avoids repeated encoder work
        inst_ids = tokenizer("[Instrumental]", return_tensors="pt").input_ids
        _ = handler.infer_lyric_embeddings(inst_ids)
        calls_after_first = encoder.call_count
        out_inst_2 = handler.infer_lyric_embeddings(inst_ids)
        assert out_inst_2 is not None
        assert encoder.call_count == calls_after_first, "Repeated [Instrumental] lyric tokens should hit cache"


def test_acestep_nontiled_vae_decode_and_oom_fallback():
    """mlx_vae_chunk_size >= 1536 is applied and RuntimeError/MemoryError falls back to 512 + retries."""

    class StubVaeHandler:
        def __init__(self):
            self.mlx_vae_chunk_size = 512
            self.seen_chunk_sizes: list[int] = []

        def _mlx_decode_single(self, latents, decode_fn=None):
            self.seen_chunk_sizes.append(self.mlx_vae_chunk_size)
            if self.mlx_vae_chunk_size >= 1536:
                raise RuntimeError("Simulated Metal OOM during non-tiled VAE decode")
            return np.full((1, 2, 4800), 0.25, dtype=np.float32)

    handler = StubVaeHandler()
    _apply_acestep_opts(handler)
    assert handler.mlx_vae_chunk_size >= 1536

    result = handler._mlx_decode_single(np.zeros((1, 64, 100), dtype=np.float32))
    assert len(handler.seen_chunk_sizes) == 2
    assert handler.seen_chunk_sizes[0] >= 1536
    assert handler.seen_chunk_sizes[1] == 512
    assert handler.mlx_vae_chunk_size == 512
    assert float(np.mean(result)) == pytest.approx(0.25)


# ---------------------------------------------------------------------------
# 4. radio_station.py CLI flags for R4
# ---------------------------------------------------------------------------


def test_radio_station_r4_cli_flags():
    """radio_station.py parser accepts --mp-look-ahead, --stream, --stream-port, and --acestep-opt flags."""
    parser = radio_station_mod.build_arg_parser()

    defaults = parser.parse_args([])
    assert defaults.stream is True
    assert defaults.acestep_opt is True

    custom = parser.parse_args(
        [
            "--look-ahead",
            "--no-mp-look-ahead",
            "--no-stream",
            "--stream-port",
            "8091",
            "--no-acestep-opt",
        ]
    )
    assert custom.look_ahead is True
    assert custom.mp_look_ahead is False
    assert custom.stream is False
    assert custom.stream_port == 8091
    assert custom.acestep_opt is False

    enabled = parser.parse_args(["--look-ahead", "--mp-look-ahead", "--stream", "--acestep-opt"])
    assert enabled.mp_look_ahead is True
    assert enabled.stream is True
    assert enabled.acestep_opt is True
