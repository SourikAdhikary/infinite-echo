"""
stream_sink.py
Non-blocking network audio streaming sink (WAV & MP3 over HTTP) for Infinite Echo.

Registers as a read tap on `AudioBuffer.read()` with zero overhead when zero
listeners are connected (`if not self._subscribers: return`). Bounded per-client
queues drop oldest chunks on slow consumers so network jitter never stalls
`BroadcastStream` or `SimulatedBroadcastStream`.
"""

from __future__ import annotations

from pathlib import Path
import os
import queue
import select
import shutil
import struct
import subprocess
import sys
import threading
import time
from typing import Any, AsyncIterator, Iterator, Optional
import uuid

try:
    from fastapi import HTTPException, Request
    from fastapi.responses import StreamingResponse
except Exception:  # pragma: no cover
    HTTPException = Exception  # type: ignore[misc,assignment]
    Request = Any  # type: ignore[misc,assignment]
    StreamingResponse = Any  # type: ignore[misc,assignment]

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipeline.broadcast import CHANNELS, DTYPE, SAMPLE_RATE


def wav_header(
    sample_rate: int = SAMPLE_RATE,
    channels: int = CHANNELS,
    bits_per_sample: int = 16,
) -> bytes:
    """Build a 44-byte streaming RIFF/WAV header with 0xFFFFFFFF indeterminate sizes."""
    byte_rate = int(sample_rate) * int(channels) * (int(bits_per_sample) // 8)
    block_align = int(channels) * (int(bits_per_sample) // 8)
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        0xFFFFFFFF,
        b"WAVE",
        b"fmt ",
        16,  # PCM fmt chunk size
        1,   # AudioFormat = 1 (PCM)
        int(channels),
        int(sample_rate),
        byte_rate,
        block_align,
        int(bits_per_sample),
        b"data",
        0xFFFFFFFF,
    )


def float32_to_s16le(samples: np.ndarray) -> bytes:
    """Convert interleaved float32 samples in [-1.0, 1.0] to little-endian s16le PCM bytes."""
    arr = np.asarray(samples, dtype=DTYPE).ravel()
    if len(arr) == 0:
        return b""
    clipped = np.clip(arr, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype("<i2", copy=False)
    return pcm16.tobytes()


class StreamBroadcastHub:
    """
    Fan-out hub attached as a non-blocking read tap on `AudioBuffer`.

    Each connected HTTP client gets its own bounded `queue.Queue(maxsize=64)`.
    Slow clients drop their oldest unread chunk instead of blocking `AudioBuffer`.
    """

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        channels: int = CHANNELS,
        queue_maxsize: int = 64,
        station_name: str = "Infinite Echo",
    ):
        self.sample_rate = int(sample_rate)
        self.channels = int(channels)
        self.queue_maxsize = max(2, int(queue_maxsize))
        self.station_name = station_name

        self._lock = threading.Lock()
        self._subscribers: dict[str, queue.Queue[Optional[np.ndarray]]] = {}
        self._closed = False
        self.dropped_chunks = 0
        self._attached_buffer: Any = None

    @property
    def subscriber_count(self) -> int:
        with self._lock:
            return len(self._subscribers)

    @property
    def mp3_available(self) -> bool:
        return shutil.which("ffmpeg") is not None

    def attach_to_buffer(self, audio_buffer: Any) -> None:
        """Register `push_samples` as a read tap on `audio_buffer`."""
        if audio_buffer is None:
            return
        if hasattr(audio_buffer, "add_tap"):
            audio_buffer.add_tap(self.push_samples)
            self._attached_buffer = audio_buffer

    def detach_from_buffer(self, audio_buffer: Any = None) -> None:
        buf = audio_buffer or self._attached_buffer
        if buf is not None and hasattr(buf, "remove_tap"):
            try:
                buf.remove_tap(self.push_samples)
            except Exception:
                pass
        if buf is self._attached_buffer:
            self._attached_buffer = None

    def subscribe(self) -> tuple[str, queue.Queue[Optional[np.ndarray]]]:
        """Register a new listener queue."""
        sub_id = uuid.uuid4().hex[:12]
        q: queue.Queue[Optional[np.ndarray]] = queue.Queue(maxsize=self.queue_maxsize)
        with self._lock:
            if self._closed:
                q.put_nowait(None)
            else:
                self._subscribers[sub_id] = q
        return sub_id, q

    def unsubscribe(self, sub_id: str) -> None:
        """Remove a listener queue."""
        with self._lock:
            self._subscribers.pop(sub_id, None)

    def push_samples(self, samples: np.ndarray) -> None:
        """
        Non-blocking AudioBuffer read tap callback.

        Fast path returns immediately with zero allocations when no clients are connected.
        """
        with self._lock:
            if not self._subscribers:
                return
            subs = list(self._subscribers.values())

        chunk = np.asarray(samples, dtype=DTYPE).ravel()
        if len(chunk) == 0:
            return

        for q in subs:
            try:
                q.put_nowait(chunk)
            except queue.Full:
                try:
                    q.get_nowait()
                    self.dropped_chunks += 1
                except queue.Empty:
                    pass
                try:
                    q.put_nowait(chunk)
                except queue.Full:
                    self.dropped_chunks += 1

    def close(self) -> None:
        """Signal all active stream generators to terminate cleanly."""
        with self._lock:
            self._closed = True
            subs = list(self._subscribers.values())
            self._subscribers.clear()

        for q in subs:
            while True:
                try:
                    q.put_nowait(None)
                    break
                except queue.Full:
                    try:
                        q.get_nowait()
                    except queue.Empty:
                        break
        self.detach_from_buffer()

    def wav_stream_generator(self, chunk_timeout: float = 0.5) -> Iterator[bytes]:
        """Yield a 44-byte streaming WAV header followed by live s16le PCM chunks."""
        sub_id, q = self.subscribe()
        try:
            yield wav_header(self.sample_rate, self.channels, bits_per_sample=16)
            while True:
                if self._closed:
                    break
                try:
                    chunk = q.get(timeout=chunk_timeout)
                except queue.Empty:
                    continue
                if chunk is None:
                    break
                pcm_bytes = float32_to_s16le(chunk)
                if pcm_bytes:
                    yield pcm_bytes
        finally:
            self.unsubscribe(sub_id)

    def _open_mp3_session(
        self,
        bitrate: str = "192k",
        chunk_timeout: float = 0.1,
        read_size: int = 4096,
    ) -> "_Mp3StreamSession":
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is None:
            raise RuntimeError("ffmpeg binary not found; MP3 streaming unavailable")
        return _Mp3StreamSession(
            hub=self,
            ffmpeg_bin=ffmpeg_bin,
            bitrate=bitrate,
            chunk_timeout=chunk_timeout,
            read_size=read_size,
        )

    def mp3_stream_generator(
        self,
        bitrate: str = "192k",
        chunk_timeout: float = 0.2,
        read_size: int = 4096,
    ) -> Iterator[bytes]:
        """
        Stream live MP3 audio encoded via `ffmpeg`, cleaning up the subprocess and
        feeder thread unconditionally on client disconnect or generator close.
        """
        session = self._open_mp3_session(
            bitrate=bitrate,
            chunk_timeout=chunk_timeout,
            read_size=read_size,
        )
        try:
            while not self._closed and not session.closed:
                data = session.read_chunk(timeout=chunk_timeout)
                if data is None:
                    break
                if data:
                    yield data
        finally:
            session.close()

    async def wav_async_stream(
        self,
        request: Any = None,
        chunk_timeout: float = 0.1,
    ) -> AsyncIterator[bytes]:
        """Async WAV stream wrapper ensuring immediate unsubscribe on HTTP disconnect/cancel."""
        import anyio

        sub_id, q = self.subscribe()

        def _poll_chunk() -> Optional[bytes]:
            try:
                chunk = q.get(timeout=chunk_timeout)
            except queue.Empty:
                return b""
            if chunk is None:
                return None
            return float32_to_s16le(chunk)

        try:
            yield wav_header(self.sample_rate, self.channels, bits_per_sample=16)
            while not self._closed:
                if request is not None and await request.is_disconnected():
                    break
                data = await anyio.to_thread.run_sync(_poll_chunk)
                if data is None:
                    break
                if data:
                    yield data
        finally:
            self.unsubscribe(sub_id)

    async def mp3_async_stream(
        self,
        request: Any = None,
        bitrate: str = "192k",
        chunk_timeout: float = 0.1,
        read_size: int = 4096,
    ) -> AsyncIterator[bytes]:
        """Async MP3 stream wrapper ensuring immediate ffmpeg reaping on HTTP disconnect/cancel."""
        import anyio

        session = self._open_mp3_session(
            bitrate=bitrate,
            chunk_timeout=chunk_timeout,
            read_size=read_size,
        )
        try:
            while not self._closed and not session.closed:
                if request is not None and await request.is_disconnected():
                    break
                data = await anyio.to_thread.run_sync(session.read_chunk, chunk_timeout)
                if data is None:
                    break
                if data:
                    yield data
        finally:
            session.close()

    def mount_routes(self, app: Any) -> None:
        """Mount `/stream.wav` and `/stream.mp3` onto a FastAPI application."""

        @app.get("/stream.wav")
        async def stream_wav(request: Request):
            return StreamingResponse(
                self.wav_async_stream(request=request),
                media_type="audio/wav",
                headers={
                    "Cache-Control": "no-store",
                    "icy-name": self.station_name,
                    "icy-genre": "AI Radio",
                    "Accept-Ranges": "none",
                },
            )

        @app.get("/stream.mp3")
        async def stream_mp3(request: Request):
            if not self.mp3_available:
                raise HTTPException(status_code=503, detail="MP3 streaming unavailable (ffmpeg missing)")
            return StreamingResponse(
                self.mp3_async_stream(request=request),
                media_type="audio/mpeg",
                headers={
                    "Cache-Control": "no-store",
                    "icy-name": self.station_name,
                    "icy-genre": "AI Radio",
                    "Accept-Ranges": "none",
                },
            )


class _Mp3StreamSession:
    """Thread-safe lifecycle owner for a single client's ffmpeg transcode subprocess."""

    def __init__(
        self,
        hub: StreamBroadcastHub,
        ffmpeg_bin: str,
        bitrate: str = "192k",
        chunk_timeout: float = 0.1,
        read_size: int = 4096,
    ):
        self.hub = hub
        self.read_size = max(256, int(read_size))
        self.sub_id, self.queue = hub.subscribe()
        self.stop_event = threading.Event()
        self._close_lock = threading.Lock()
        self.closed = False
        self.proc: Optional[subprocess.Popen] = None
        self.feeder_thread: Optional[threading.Thread] = None

        try:
            self.proc = subprocess.Popen(
                [
                    ffmpeg_bin,
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "s16le",
                    "-ar",
                    str(hub.sample_rate),
                    "-ac",
                    str(hub.channels),
                    "-i",
                    "pipe:0",
                    "-f",
                    "mp3",
                    "-b:a",
                    str(bitrate),
                    "-flush_packets",
                    "1",
                    "pipe:1",
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )

            def _feeder() -> None:
                try:
                    stdin_pipe = self.proc.stdin if self.proc is not None else None
                    if stdin_pipe is None:
                        return
                    while not self.stop_event.is_set() and not self.hub._closed:
                        try:
                            chunk = self.queue.get(timeout=chunk_timeout)
                        except queue.Empty:
                            if self.proc.poll() is not None:
                                break
                            continue
                        if chunk is None:
                            break
                        pcm_bytes = float32_to_s16le(chunk)
                        if not pcm_bytes:
                            continue
                        try:
                            stdin_pipe.write(pcm_bytes)
                            stdin_pipe.flush()
                        except (BrokenPipeError, OSError, ValueError):
                            break
                finally:
                    if self.proc is not None and self.proc.stdin is not None:
                        try:
                            self.proc.stdin.close()
                        except Exception:
                            pass

            self.feeder_thread = threading.Thread(
                target=_feeder,
                name=f"ie-mp3-feeder-{self.sub_id[:6]}",
                daemon=True,
            )
            self.feeder_thread.start()
        except Exception:
            self.close()
            raise

    def read_chunk(self, timeout: float = 0.1) -> Optional[bytes]:
        """Read available MP3 bytes without blocking indefinitely; returns None on EOF/close."""
        if self.closed or self.proc is None or self.proc.stdout is None:
            return None
        try:
            fd = self.proc.stdout.fileno()
        except (ValueError, OSError):
            return None

        try:
            ready, _, _ = select.select([fd], [], [], max(0.01, float(timeout)))
        except (ValueError, OSError):
            return None
        if not ready:
            if self.proc.poll() is not None:
                return None
            return b""
        try:
            data = os.read(fd, self.read_size)
        except OSError:
            return None
        if not data:
            return None
        return data

    def close(self) -> None:
        with self._close_lock:
            if self.closed:
                return
            self.closed = True

        self.stop_event.set()
        self.hub.unsubscribe(self.sub_id)
        try:
            self.queue.put_nowait(None)
        except queue.Full:
            try:
                self.queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self.queue.put_nowait(None)
            except queue.Full:
                pass

        if self.proc is not None:
            if self.proc.stdin is not None:
                try:
                    self.proc.stdin.close()
                except Exception:
                    pass
            if self.proc.stdout is not None:
                try:
                    self.proc.stdout.close()
                except Exception:
                    pass
            if self.proc.poll() is None:
                try:
                    self.proc.terminate()
                    self.proc.wait(timeout=1.5)
                except subprocess.TimeoutExpired:
                    try:
                        self.proc.kill()
                        self.proc.wait(timeout=1.5)
                    except Exception:
                        pass
                except Exception:
                    pass
            else:
                try:
                    self.proc.wait(timeout=1.0)
                except Exception:
                    pass

        if self.feeder_thread is not None and self.feeder_thread.is_alive():
            self.feeder_thread.join(timeout=1.5)


class StreamServerRunner:
    """Optional standalone HTTP streaming server when `--no-web --stream --stream-port <port>` is used."""

    def __init__(
        self,
        stream_hub: StreamBroadcastHub,
        host: str = "127.0.0.1",
        port: int = 8081,
    ):
        from fastapi import FastAPI
        import uvicorn

        self.stream_hub = stream_hub
        self.host = host
        self.port = int(port)

        app = FastAPI(title="Infinite Echo Audio Stream", version="2.0.0")
        self.stream_hub.mount_routes(app)

        @app.get("/health")
        async def health():
            return {
                "status": "ok",
                "subscribers": self.stream_hub.subscriber_count,
                "mp3_available": self.stream_hub.mp3_available,
            }

        self.app = app
        self._config = uvicorn.Config(
            app=self.app,
            host=self.host,
            port=self.port,
            log_level="warning",
            access_log=False,
        )
        self._server = uvicorn.Server(self._config)
        self._thread: Optional[threading.Thread] = None

    def start(self, wait_timeout: float = 5.0) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._server.should_exit = False
        self._thread = threading.Thread(
            target=self._server.run,
            name="infinite-echo-stream",
            daemon=True,
        )
        self._thread.start()

        deadline = time.perf_counter() + wait_timeout
        while time.perf_counter() < deadline:
            if getattr(self._server, "started", False) or not self._thread.is_alive():
                break
            time.sleep(0.05)

    def stop(self, timeout: float = 3.0) -> None:
        self._server.should_exit = True
        self.stream_hub.close()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)
        self._thread = None
