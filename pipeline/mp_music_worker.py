"""
mp_music_worker.py
Process-isolated music generator worker using `multiprocessing` (`spawn`) + `SharedMemory`.

Runs ACE-Step (or a deterministic mock generator when `use_mock=True`) in a dedicated
child process with its own MLX GPU context/PID, transferring `audio_samples` (48kHz
stereo float32) and optional `latent_embeddings` (`(T, 64)` float32) over POSIX
`multiprocessing.shared_memory.SharedMemory`.

macOS Python 3.11 resource_tracker safety:
    - The creator unregisters each SHM segment from its local `resource_tracker`
      immediately after writing so process exit never prematurely unlinks or emits
      spurious `KeyError` warnings.
    - The consumer copies out the numpy array, then closes AND unlinks `SharedMemory`
      inside `finally:`.
    - `ProcessLookAheadClient.stop()` / `unload()` drains any unread responses and
      unlinks all remaining SHM segments so zero POSIX SHM segments leak.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
import multiprocessing as mp
from multiprocessing import resource_tracker, shared_memory
import os
from pathlib import Path
import queue
import sys
import threading
import time
import traceback
from typing import Any, Optional
import uuid

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

ACESTEP_REPO = Path.home() / "Projects" / "ACE-Step-1.5"
if str(ACESTEP_REPO) not in sys.path:
    sys.path.insert(0, str(ACESTEP_REPO))

from pipeline.broadcast import CHANNELS, DTYPE, SAMPLE_RATE
from pipeline.music_gen import derive_track_title
from pipeline.scheduler import GenerationMetrics, Track


class InvalidatedGenerationError(RuntimeError):
    """Raised when an in-flight worker request is invalidated by live steering."""

    is_invalidation: bool = True


@dataclass
class GenerationRequest:
    request_id: str
    op: str = "generate"  # "generate" | "decode_latents" | "extract_latents" | "shutdown"
    prompt: str = ""
    duration_seconds: float = 60.0
    kwargs: dict[str, Any] = field(default_factory=dict)
    shm_name: Optional[str] = None
    shm_shape: Optional[tuple[int, ...]] = None
    shm_dtype: str = "float32"
    epoch: int = 0


@dataclass
class GenerationResponse:
    request_id: str
    op: str = "generate"
    ok: bool = True
    worker_pid: int = 0
    epoch: int = 0
    invalidated: bool = False
    audio_shm_name: Optional[str] = None
    audio_shape: Optional[tuple[int, ...]] = None
    audio_dtype: str = "float32"
    latent_shm_name: Optional[str] = None
    latent_shape: Optional[tuple[int, ...]] = None
    latent_dtype: str = "float32"
    track_meta: dict[str, Any] = field(default_factory=dict)
    metrics_dict: dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None


def _unregister_shm_from_tracker(shm_name: str) -> None:
    """Unregister SHM name from current process's resource_tracker (macOS Python 3.11 safe)."""
    for candidate in (shm_name, f"/{shm_name.lstrip('/')}"):
        try:
            resource_tracker.unregister(candidate, "shared_memory")
            return
        except KeyError:
            continue
        except Exception:
            continue


def _write_array_to_shm(arr: np.ndarray) -> tuple[str, tuple[int, ...], str]:
    """Allocate POSIX SharedMemory, copy array into it, unregister from creator tracker, and close handle."""
    contig = np.ascontiguousarray(arr)
    nbytes = max(1, int(contig.nbytes))
    shm = shared_memory.SharedMemory(create=True, size=nbytes)
    try:
        if contig.nbytes > 0:
            dst = np.ndarray(contig.shape, dtype=contig.dtype, buffer=shm.buf)
            dst[:] = contig
        name = shm.name
        _unregister_shm_from_tracker(shm._name if hasattr(shm, "_name") else name)
        return name, tuple(int(d) for d in contig.shape), str(contig.dtype)
    except Exception:
        try:
            shm.close()
        except Exception:
            pass
        try:
            shm.unlink()
        except Exception:
            pass
        raise
    finally:
        try:
            shm.close()
        except Exception:
            pass


def _read_and_unlink_shm(
    shm_name: Optional[str],
    shape: Optional[tuple[int, ...]],
    dtype_str: str = "float32",
) -> Optional[np.ndarray]:
    """Open SHM segment, copy out numpy array, then close and unlink in finally."""
    if not shm_name or shape is None:
        return None
    shm = shared_memory.SharedMemory(name=shm_name, create=False)
    try:
        dt = np.dtype(dtype_str)
        expected_bytes = int(np.prod(shape)) * dt.itemsize if shape else 0
        if expected_bytes == 0:
            return np.zeros(shape, dtype=dt)
        view = np.ndarray(shape, dtype=dt, buffer=shm.buf)
        return view.copy()
    finally:
        try:
            shm.close()
        except Exception:
            pass
        try:
            shm.unlink()
        except FileNotFoundError:
            pass
        except Exception:
            pass


def _unlink_shm_by_name(shm_name: Optional[str]) -> None:
    """Best-effort unlink of an unread SHM segment."""
    if not shm_name:
        return
    try:
        shm = shared_memory.SharedMemory(name=shm_name, create=False)
    except FileNotFoundError:
        return
    except Exception:
        return
    try:
        shm.close()
    except Exception:
        pass
    try:
        shm.unlink()
    except FileNotFoundError:
        pass
    except Exception:
        pass


def _cleanup_response_shm(resp: GenerationResponse) -> None:
    """Unlink any SHM buffers referenced by a discarded GenerationResponse."""
    _unlink_shm_by_name(resp.audio_shm_name)
    _unlink_shm_by_name(resp.latent_shm_name)


class _DeterministicMockWorkerGenerator:
    """Deterministic mock music generator for worker process tests (no weights needed)."""

    def __init__(self) -> None:
        self._initialized = True
        self._counter = 0

    def generate(
        self,
        prompt: str,
        duration_seconds: float = 10.0,
        genre: Optional[str] = None,
        mood: Optional[str] = None,
        lyrics: str = "[Instrumental]",
        instrumental: Optional[bool] = None,
        vocal_language: str = "unknown",
        inference_steps: int = 8,
        title: Optional[str] = None,
        bpm: Optional[int] = None,
        keyscale: Optional[str] = None,
        use_llm: Optional[bool] = None,
        arc_phase: Optional[str] = None,
    ) -> tuple[Track, GenerationMetrics]:
        t0 = time.perf_counter()
        self._counter += 1
        n_frames = max(1, int(round(float(duration_seconds) * SAMPLE_RATE)))
        t = np.linspace(0.0, float(duration_seconds), n_frames, endpoint=False, dtype=DTYPE)
        freq = 220.0 + ((self._counter % 5) * 55.0)
        mono = (0.12 * np.sin(2.0 * np.pi * freq * t)).astype(DTYPE)
        samples = np.repeat(mono[:, None], CHANNELS, axis=1).ravel()
        actual_dur = len(samples) / float(SAMPLE_RATE * CHANNELS)
        n_lat = max(4, int(round(actual_dur * 25)))
        rng = np.random.default_rng(seed=self._counter + 1000)
        latents = rng.standard_normal((n_lat, 64)).astype(np.float32) * 0.1
        resolved_title = (
            title.strip()
            if (title and title.strip())
            else derive_track_title(prompt, genre=genre, mood=mood)
        )
        eff_inst = True if instrumental is None else bool(instrumental)
        gen_time = max(1e-4, time.perf_counter() - t0)
        metrics = GenerationMetrics(
            duration_seconds=actual_dur,
            generation_time_seconds=gen_time,
            rtf=gen_time / max(actual_dur, 1e-6),
            peak_memory_gb=0.05,
            mlx_peak_memory_gb=0.0,
            process_rss_gb=0.05,
            active_backend="mock",
            vae_backend="mock",
            mlx_cliff_detected=False,
        )
        track = Track(
            title=resolved_title,
            audio_samples=samples,
            duration_seconds=actual_dur,
            latent_embeddings=latents,
            lyrics=lyrics,
            mood=mood or "ambient",
            genre=genre,
            bpm=bpm,
            keyscale=keyscale or None,
            prompt=prompt,
            vocal_language=vocal_language,
            instrumental=eff_inst,
            arc_phase=arc_phase,
            metrics=metrics,
        )
        return track, metrics

    def decode_latents(self, latents: np.ndarray) -> np.ndarray:
        arr = np.asarray(latents, dtype=np.float32)
        n_lat = arr.shape[0] if arr.ndim >= 2 else 75
        dur = max(0.2, n_lat / 25.0)
        n_frames = max(1, int(round(dur * SAMPLE_RATE)))
        t = np.linspace(0.0, dur, n_frames, endpoint=False, dtype=DTYPE)
        mono = (0.08 * np.sin(2.0 * np.pi * 330.0 * t)).astype(DTYPE)
        return np.repeat(mono[:, None], CHANNELS, axis=1).ravel()

    def extract_latents_from_audio(
        self,
        audio_samples: np.ndarray,
        edge_seconds: Optional[float] = None,
    ) -> np.ndarray:
        dur = abs(float(edge_seconds)) if edge_seconds else (
            len(audio_samples) / float(SAMPLE_RATE * CHANNELS)
        )
        n_lat = max(4, int(round(dur * 25)))
        return np.zeros((n_lat, 64), dtype=np.float32)

    def unload(self) -> None:
        self._initialized = False


def _music_worker_main(
    init_kwargs: dict[str, Any],
    request_queue: Any,
    response_queue: Any,
) -> None:
    """Entry point for spawned child process running ACE-Step or mock generator."""
    pid = os.getpid()
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    if str(ACESTEP_REPO) not in sys.path:
        sys.path.insert(0, str(ACESTEP_REPO))

    use_mock = bool(init_kwargs.get("use_mock", False))
    generator: Any = None
    try:
        if use_mock:
            generator = _DeterministicMockWorkerGenerator()
        else:
            from pipeline.music_gen import MusicGenerator

            generator = MusicGenerator(
                config_path=init_kwargs.get("config_path", "acestep-v15-turbo"),
                backend=init_kwargs.get("backend", "mlx"),
                device=init_kwargs.get("device", "mps"),
                init_llm=bool(init_kwargs.get("init_llm", False)),
                checkpoint_dir=init_kwargs.get("checkpoint_dir"),
                enable_acestep_opt=bool(init_kwargs.get("enable_acestep_opt", True)),
            )

        response_queue.put(
            GenerationResponse(
                request_id="__ready__",
                op="ready",
                ok=True,
                worker_pid=pid,
                track_meta={"initialized": bool(getattr(generator, "_initialized", False))},
            )
        )
    except Exception as exc:
        response_queue.put(
            GenerationResponse(
                request_id="__ready__",
                op="ready",
                ok=False,
                worker_pid=pid,
                error=f"{exc}\n{traceback.format_exc()}",
            )
        )
        return

    try:
        while True:
            req: Optional[GenerationRequest] = request_queue.get()
            if req is None or req.op == "shutdown":
                break

            if req.op == "generate":
                try:
                    track, metrics = generator.generate(
                        prompt=req.prompt,
                        duration_seconds=req.duration_seconds,
                        **req.kwargs,
                    )
                    audio_shm_name, audio_shape, audio_dtype = _write_array_to_shm(
                        np.asarray(track.audio_samples, dtype=DTYPE)
                    )
                    latent_shm_name = None
                    latent_shape = None
                    latent_dtype = "float32"
                    if track.latent_embeddings is not None:
                        latent_shm_name, latent_shape, latent_dtype = _write_array_to_shm(
                            np.asarray(track.latent_embeddings, dtype=np.float32)
                        )
                    track_meta = {
                        "title": track.title,
                        "duration_seconds": float(track.duration_seconds),
                        "lyrics": track.lyrics,
                        "mood": track.mood,
                        "genre": track.genre,
                        "bpm": track.bpm,
                        "keyscale": track.keyscale,
                        "prompt": track.prompt,
                        "vocal_language": track.vocal_language,
                        "instrumental": bool(track.instrumental),
                        "arc_phase": track.arc_phase,
                        "track_id": track.track_id,
                        "created_at": float(track.created_at),
                        "liked": bool(track.liked),
                    }
                    metrics_dict = asdict(metrics)
                    response_queue.put(
                        GenerationResponse(
                            request_id=req.request_id,
                            op="generate",
                            ok=True,
                            worker_pid=pid,
                            epoch=req.epoch,
                            audio_shm_name=audio_shm_name,
                            audio_shape=audio_shape,
                            audio_dtype=audio_dtype,
                            latent_shm_name=latent_shm_name,
                            latent_shape=latent_shape,
                            latent_dtype=latent_dtype,
                            track_meta=track_meta,
                            metrics_dict=metrics_dict,
                        )
                    )
                except Exception as exc:
                    response_queue.put(
                        GenerationResponse(
                            request_id=req.request_id,
                            op="generate",
                            ok=False,
                            worker_pid=pid,
                            epoch=req.epoch,
                            error=f"{exc}\n{traceback.format_exc()}",
                        )
                    )

            elif req.op == "decode_latents":
                try:
                    latents = _read_and_unlink_shm(
                        req.shm_name,
                        req.shm_shape,
                        req.shm_dtype,
                    )
                    audio = generator.decode_latents(latents)
                    audio_shm_name, audio_shape, audio_dtype = _write_array_to_shm(
                        np.asarray(audio, dtype=DTYPE)
                    )
                    response_queue.put(
                        GenerationResponse(
                            request_id=req.request_id,
                            op="decode_latents",
                            ok=True,
                            worker_pid=pid,
                            epoch=req.epoch,
                            audio_shm_name=audio_shm_name,
                            audio_shape=audio_shape,
                            audio_dtype=audio_dtype,
                        )
                    )
                except Exception as exc:
                    _unlink_shm_by_name(req.shm_name)
                    response_queue.put(
                        GenerationResponse(
                            request_id=req.request_id,
                            op="decode_latents",
                            ok=False,
                            worker_pid=pid,
                            epoch=req.epoch,
                            error=f"{exc}\n{traceback.format_exc()}",
                        )
                    )

            elif req.op == "extract_latents":
                try:
                    audio = _read_and_unlink_shm(
                        req.shm_name,
                        req.shm_shape,
                        req.shm_dtype,
                    )
                    edge_seconds = req.kwargs.get("edge_seconds")
                    latents = generator.extract_latents_from_audio(
                        audio,
                        edge_seconds=edge_seconds,
                    )
                    lat_shm_name, lat_shape, lat_dtype = _write_array_to_shm(
                        np.asarray(latents, dtype=np.float32)
                    )
                    response_queue.put(
                        GenerationResponse(
                            request_id=req.request_id,
                            op="extract_latents",
                            ok=True,
                            worker_pid=pid,
                            epoch=req.epoch,
                            latent_shm_name=lat_shm_name,
                            latent_shape=lat_shape,
                            latent_dtype=lat_dtype,
                        )
                    )
                except Exception as exc:
                    _unlink_shm_by_name(req.shm_name)
                    response_queue.put(
                        GenerationResponse(
                            request_id=req.request_id,
                            op="extract_latents",
                            ok=False,
                            worker_pid=pid,
                            epoch=req.epoch,
                            error=f"{exc}\n{traceback.format_exc()}",
                        )
                    )
    finally:
        if generator is not None and hasattr(generator, "unload"):
            try:
                generator.unload()
            except Exception:
                pass


class ProcessLookAheadClient:
    """
    Client proxy for the process-isolated ACE-Step worker.

    Duck-typed to replace `MusicGenerator` in `radio_station.py` (preventing
    duplicate ACE-Step loading in unified memory) while also providing a bounded
    background prefetch queue (`maxsize=2`) and `invalidate_queue()` for live steering.
    """

    def __init__(
        self,
        config_path: str = "acestep-v15-turbo",
        backend: str = "mlx",
        device: str = "mps",
        init_llm: bool = False,
        checkpoint_dir: Optional[str] = None,
        enable_acestep_opt: bool = True,
        use_mock: bool = False,
        queue_maxsize: int = 2,
        startup_timeout: float = 120.0,
        request_timeout: float = 300.0,
        default_prompt: str = "Ambient electronic with soft pads",
        default_duration: float = 60.0,
    ):
        self.config_path = config_path
        self.backend = backend
        self.device = device
        self.init_llm = init_llm
        self.checkpoint_dir = checkpoint_dir
        self.enable_acestep_opt = enable_acestep_opt
        self.use_mock = use_mock
        self.startup_timeout = float(startup_timeout)
        self.request_timeout = float(request_timeout)
        self.default_prompt = default_prompt
        self.default_duration = float(default_duration)

        self._ctx = mp.get_context("spawn")
        self._request_queue: Any = self._ctx.Queue()
        self._response_queue: Any = self._ctx.Queue()
        self._process: Any = None
        self._reader_thread: Optional[threading.Thread] = None
        self._pending_lock = threading.Lock()
        self._pending: dict[str, tuple[queue.Queue, int]] = {}
        self._epoch = 0
        self._closed = False

        self.worker_pid: Optional[int] = None
        self.last_response_pid: Optional[int] = None
        self._initialized: bool = False

        self._prefetch_queue: queue.Queue[tuple[Track, GenerationMetrics]] = queue.Queue(
            maxsize=max(1, int(queue_maxsize))
        )
        self._prefetch_executor: Optional[ThreadPoolExecutor] = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="ie-mp-prefetch",
        )
        self._prefetch_futures: list[Future] = []
        self._prefetch_lock = threading.Lock()

        self._start_worker()

    def _start_worker(self) -> None:
        init_kwargs = {
            "config_path": self.config_path,
            "backend": self.backend,
            "device": self.device,
            "init_llm": self.init_llm,
            "checkpoint_dir": self.checkpoint_dir,
            "enable_acestep_opt": self.enable_acestep_opt,
            "use_mock": self.use_mock,
        }
        self._process = self._ctx.Process(
            target=_music_worker_main,
            args=(init_kwargs, self._request_queue, self._response_queue),
            daemon=True,
        )
        self._process.start()
        self.worker_pid = self._process.pid

        try:
            ready_resp: GenerationResponse = self._response_queue.get(timeout=self.startup_timeout)
        except queue.Empty as exc:
            self.stop()
            raise TimeoutError(
                f"Music worker failed to initialize within {self.startup_timeout}s"
            ) from exc

        if not ready_resp.ok:
            err = ready_resp.error or "Unknown worker startup error"
            self.stop()
            raise RuntimeError(f"Music worker startup failed: {err}")

        self.worker_pid = ready_resp.worker_pid or self._process.pid
        self._initialized = bool(ready_resp.track_meta.get("initialized", True))

        self._reader_thread = threading.Thread(
            target=self._reader_loop,
            name="ie-mp-response-reader",
            daemon=True,
        )
        self._reader_thread.start()

    def _reader_loop(self) -> None:
        while not self._closed:
            try:
                resp: Optional[GenerationResponse] = self._response_queue.get(timeout=0.2)
            except queue.Empty:
                if self._process is not None and not self._process.is_alive():
                    break
                continue
            except (EOFError, OSError, ValueError):
                break

            if resp is None:
                continue

            with self._pending_lock:
                entry = self._pending.pop(resp.request_id, None)
            if entry is None:
                _cleanup_response_shm(resp)
                continue

            waiter_q, req_epoch = entry
            if req_epoch != self._epoch:
                _cleanup_response_shm(resp)
                waiter_q.put(
                    GenerationResponse(
                        request_id=resp.request_id,
                        op=resp.op,
                        ok=False,
                        worker_pid=resp.worker_pid,
                        epoch=resp.epoch,
                        invalidated=True,
                        error="Request invalidated",
                    )
                )
            else:
                waiter_q.put(resp)

        # Wake any still-waiting callers if reader exits
        with self._pending_lock:
            pending_items = list(self._pending.items())
            self._pending.clear()
        for req_id, (waiter_q, _) in pending_items:
            waiter_q.put(
                GenerationResponse(
                    request_id=req_id,
                    ok=False,
                    error="Music worker process exited",
                )
            )

    def _send_rpc(
        self,
        req: GenerationRequest,
        timeout: Optional[float] = None,
    ) -> GenerationResponse:
        if self._closed or self._process is None or not self._process.is_alive():
            raise RuntimeError("Music worker process is not running")

        waiter_q: queue.Queue[GenerationResponse] = queue.Queue(maxsize=1)
        with self._pending_lock:
            req.epoch = self._epoch
            self._pending[req.request_id] = (waiter_q, req.epoch)

        try:
            self._request_queue.put(req)
            resp = waiter_q.get(timeout=timeout or self.request_timeout)
        except BaseException:
            with self._pending_lock:
                self._pending.pop(req.request_id, None)
            raise

        if not resp.ok:
            _cleanup_response_shm(resp)
            if resp.invalidated or resp.error == "Request invalidated":
                raise InvalidatedGenerationError(resp.error or "Request invalidated")
            raise RuntimeError(resp.error or f"Worker RPC '{req.op}' failed")
        self.last_response_pid = resp.worker_pid
        return resp

    def generate(
        self,
        prompt: str,
        duration_seconds: float = 60.0,
        **kwargs,
    ) -> tuple[Track, GenerationMetrics]:
        """Generate a track in the isolated worker process via SharedMemory."""
        req = GenerationRequest(
            request_id=uuid.uuid4().hex,
            op="generate",
            prompt=prompt,
            duration_seconds=float(duration_seconds),
            kwargs=dict(kwargs),
        )
        resp = self._send_rpc(req)
        audio_samples = None
        latent_embeddings = None
        try:
            audio_samples = _read_and_unlink_shm(
                resp.audio_shm_name,
                resp.audio_shape,
                resp.audio_dtype,
            )
            if resp.latent_shm_name is not None:
                latent_embeddings = _read_and_unlink_shm(
                    resp.latent_shm_name,
                    resp.latent_shape,
                    resp.latent_dtype,
                )
        except BaseException:
            _cleanup_response_shm(resp)
            raise

        if audio_samples is None:
            audio_samples = np.zeros(0, dtype=DTYPE)

        md = resp.metrics_dict or {}
        metrics = GenerationMetrics(
            duration_seconds=float(md.get("duration_seconds", 0.0)),
            generation_time_seconds=float(md.get("generation_time_seconds", 0.0)),
            rtf=float(md.get("rtf", 0.0)),
            peak_memory_gb=float(md.get("peak_memory_gb", 0.0)),
            mlx_peak_memory_gb=float(md.get("mlx_peak_memory_gb", 0.0)),
            process_rss_gb=float(md.get("process_rss_gb", 0.0)),
            active_backend=str(md.get("active_backend", "unknown")),
            vae_backend=str(md.get("vae_backend", "unknown")),
            mlx_cliff_detected=bool(md.get("mlx_cliff_detected", False)),
        )
        tm = resp.track_meta or {}
        track = Track(
            title=str(tm.get("title") or derive_track_title(prompt)),
            audio_samples=audio_samples,
            duration_seconds=float(tm.get("duration_seconds", len(audio_samples) / float(SAMPLE_RATE * CHANNELS))),
            latent_embeddings=latent_embeddings,
            lyrics=tm.get("lyrics"),
            mood=tm.get("mood"),
            genre=tm.get("genre"),
            bpm=tm.get("bpm"),
            keyscale=tm.get("keyscale"),
            prompt=tm.get("prompt", prompt),
            vocal_language=str(tm.get("vocal_language", "unknown")),
            instrumental=bool(tm.get("instrumental", True)),
            arc_phase=tm.get("arc_phase"),
            metrics=metrics,
            track_id=str(tm.get("track_id") or uuid.uuid4().hex[:12]),
            created_at=float(tm.get("created_at", time.time())),
            liked=bool(tm.get("liked", False)),
        )
        return track, metrics

    def decode_latents(self, latents: np.ndarray) -> np.ndarray:
        """Worker-side VAE latent decode RPC over SharedMemory."""
        arr = np.asarray(latents, dtype=np.float32)
        shm_name, shm_shape, shm_dtype = _write_array_to_shm(arr)
        req = GenerationRequest(
            request_id=uuid.uuid4().hex,
            op="decode_latents",
            shm_name=shm_name,
            shm_shape=shm_shape,
            shm_dtype=shm_dtype,
        )
        try:
            resp = self._send_rpc(req)
        except BaseException:
            _unlink_shm_by_name(shm_name)
            raise
        audio = _read_and_unlink_shm(resp.audio_shm_name, resp.audio_shape, resp.audio_dtype)
        return audio if audio is not None else np.zeros(0, dtype=DTYPE)

    def extract_latents_from_audio(
        self,
        audio_samples: np.ndarray,
        edge_seconds: Optional[float] = None,
    ) -> np.ndarray:
        """Worker-side VAE latent encode RPC over SharedMemory."""
        arr = np.asarray(audio_samples, dtype=DTYPE)
        if edge_seconds is not None and edge_seconds != 0:
            edge_samples = int(round(abs(float(edge_seconds)) * SAMPLE_RATE)) * CHANNELS
            if edge_samples > 0 and len(arr) > edge_samples:
                arr = arr[-edge_samples:] if edge_seconds < 0 else arr[:edge_samples]
        shm_name, shm_shape, shm_dtype = _write_array_to_shm(arr)
        req = GenerationRequest(
            request_id=uuid.uuid4().hex,
            op="extract_latents",
            shm_name=shm_name,
            shm_shape=shm_shape,
            shm_dtype=shm_dtype,
            kwargs={"edge_seconds": edge_seconds},
        )
        try:
            resp = self._send_rpc(req)
        except BaseException:
            _unlink_shm_by_name(shm_name)
            raise
        latents = _read_and_unlink_shm(resp.latent_shm_name, resp.latent_shape, resp.latent_dtype)
        return latents if latents is not None else np.zeros((4, 64), dtype=np.float32)

    def prefetch(
        self,
        prompt: Optional[str] = None,
        duration_seconds: Optional[float] = None,
        **kwargs,
    ) -> Optional[Future]:
        """Submit a background generation task into the bounded prefetch queue (maxsize=2)."""
        if self._closed or self._prefetch_executor is None:
            return None
        target_prompt = prompt if prompt is not None else self.default_prompt
        target_dur = float(duration_seconds if duration_seconds is not None else self.default_duration)

        with self._prefetch_lock:
            submit_epoch = self._epoch

            def _task() -> Optional[tuple[Track, GenerationMetrics]]:
                if self._closed or submit_epoch != self._epoch:
                    return None
                track, metrics = self.generate(target_prompt, duration_seconds=target_dur, **kwargs)
                if self._closed or submit_epoch != self._epoch:
                    return None
                while not self._closed and submit_epoch == self._epoch:
                    try:
                        self._prefetch_queue.put((track, metrics), timeout=0.25)
                        return track, metrics
                    except queue.Full:
                        continue
                return None

            fut = self._prefetch_executor.submit(_task)
            self._prefetch_futures = [f for f in self._prefetch_futures if not f.done()]
            self._prefetch_futures.append(fut)
            return fut

    def get_prefetched(self, timeout: Optional[float] = None) -> Optional[tuple[Track, GenerationMetrics]]:
        """Pop a prefetched `(Track, GenerationMetrics)` if available."""
        try:
            if timeout is None:
                return self._prefetch_queue.get_nowait()
            return self._prefetch_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def prefetch_qsize(self) -> int:
        return self._prefetch_queue.qsize()

    def invalidate_queue(self) -> int:
        """Flush buffered prefetched tracks and invalidate in-flight prefetch requests."""
        with self._prefetch_lock:
            self._epoch += 1
            cur_epoch = self._epoch
            for fut in self._prefetch_futures:
                fut.cancel()
            self._prefetch_futures.clear()
        with self._pending_lock:
            stale_ids = [
                req_id for req_id, (_, req_epoch) in self._pending.items() if req_epoch != cur_epoch
            ]
            for req_id in stale_ids:
                waiter_q, req_epoch = self._pending.pop(req_id)
                try:
                    waiter_q.put_nowait(
                        GenerationResponse(
                            request_id=req_id,
                            ok=False,
                            epoch=req_epoch,
                            invalidated=True,
                            error="Request invalidated",
                        )
                    )
                except queue.Full:
                    pass
        discarded = 0
        while True:
            try:
                self._prefetch_queue.get_nowait()
                discarded += 1
            except queue.Empty:
                break
        return discarded

    def __call__(
        self,
        prompt: Optional[str] = None,
        duration_seconds: Optional[float] = None,
        **kwargs,
    ) -> Track:
        """Drop-in callable returning a `Track` (consuming prefetch queue first if ready)."""
        prefetched = self.get_prefetched(timeout=None)
        if prefetched is not None:
            return prefetched[0]
        target_prompt = prompt if prompt is not None else self.default_prompt
        target_dur = float(duration_seconds if duration_seconds is not None else self.default_duration)
        track, _ = self.generate(target_prompt, duration_seconds=target_dur, **kwargs)
        return track

    def _drain_response_queue(self) -> int:
        drained = 0
        while True:
            try:
                resp = self._response_queue.get_nowait()
            except (queue.Empty, EOFError, OSError, ValueError):
                break
            if isinstance(resp, GenerationResponse):
                _cleanup_response_shm(resp)
                drained += 1
        return drained

    def stop(self, timeout: float = 5.0) -> None:
        """Shut down worker process, join threads, and unlink any unread SharedMemory."""
        if self._closed:
            return
        self._closed = True
        self.invalidate_queue()

        if self._prefetch_executor is not None:
            try:
                self._prefetch_executor.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass
            self._prefetch_executor = None

        if self._process is not None and self._process.is_alive():
            try:
                self._request_queue.put_nowait(
                    GenerationRequest(request_id="__shutdown__", op="shutdown")
                )
            except Exception:
                pass
            self._process.join(timeout=timeout)
            if self._process.is_alive():
                self._process.terminate()
                self._process.join(timeout=2.0)
            if self._process.is_alive():
                self._process.kill()
                self._process.join(timeout=1.0)

        if self._reader_thread is not None and self._reader_thread.is_alive():
            self._reader_thread.join(timeout=2.0)

        self._drain_response_queue()

        for q in (self._request_queue, self._response_queue):
            try:
                q.close()
            except Exception:
                pass
            try:
                q.join_thread()
            except Exception:
                pass

        self._initialized = False

    def unload(self) -> None:
        """Alias for `stop()` matching `MusicGenerator.unload()`."""
        self.stop()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
