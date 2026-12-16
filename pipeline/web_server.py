"""
web_server.py
FastAPI + WebSocket local control panel and live steering server for Infinite Echo.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
import sys
import threading
import time
from typing import Any, Optional

from fastapi import Body, FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
import numpy as np
from pydantic import BaseModel
import uvicorn

sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline.broadcast import CHANNELS, DTYPE
from pipeline.scheduler import RadioScheduler, Track
from pipeline.track_exporter import save_track

STATIC_DIR = Path(__file__).parent / "static"
INDEX_HTML_PATH = STATIC_DIR / "index.html"


class SteerRequest(BaseModel):
    text: str = ""


class LikeRequest(BaseModel):
    track_id: Optional[str] = None
    liked: Optional[bool] = None


class SaveRequest(BaseModel):
    track_id: Optional[str] = None
    format: str = "mp3"


def serialize_track(track: Optional[Track]) -> Optional[dict[str, Any]]:
    if track is None:
        return None
    return {
        "track_id": track.track_id,
        "title": track.title,
        "lyrics": track.lyrics or "",
        "mood": track.mood,
        "genre": track.genre,
        "bpm": track.bpm,
        "keyscale": track.keyscale,
        "liked": bool(track.liked),
        "arc_phase": track.arc_phase,
        "duration_seconds": round(float(track.duration_seconds or 0.0), 2),
        "instrumental": bool(track.instrumental),
        "vocal_language": getattr(track, "vocal_language", "unknown"),
    }


def compute_waveform_bins(buffer: Any, bins: int = 64) -> list[float]:
    """Compute a 64-bin normalized RMS/peak waveform envelope from read-head audio."""
    if bins <= 0:
        return []
    peek_fn = getattr(buffer, "peek_waveform_samples", None)
    if not callable(peek_fn):
        return [0.0] * bins

    samples = np.asarray(peek_fn(4096), dtype=DTYPE).ravel()
    if len(samples) == 0:
        return [0.0] * bins

    channels = int(getattr(buffer, "channels", CHANNELS) or CHANNELS)
    rem = len(samples) % channels
    if rem != 0:
        samples = samples[: len(samples) - rem]
    if len(samples) == 0:
        return [0.0] * bins

    if channels > 1:
        mono = samples.reshape(-1, channels).mean(axis=1)
    else:
        mono = samples

    chunks = np.array_split(mono, bins)
    raw_vals: list[float] = []
    for chunk in chunks:
        if len(chunk) == 0:
            raw_vals.append(0.0)
            continue
        rms = float(np.sqrt(np.mean(np.square(chunk))))
        peak = float(np.max(np.abs(chunk)))
        raw_vals.append(0.7 * rms + 0.3 * peak)

    max_val = max(raw_vals) if raw_vals else 0.0
    if max_val <= 1e-6:
        return [0.0] * bins

    return [round(min(1.0, max(0.0, v / max_val)), 4) for v in raw_vals]


def _get_steering_queue(scheduler: RadioScheduler, director: Optional[Any]) -> list[str]:
    if hasattr(scheduler, "get_steering_queue"):
        items = scheduler.get_steering_queue()
        if director is not None and director is not getattr(scheduler, "director", None):
            extra_sq = getattr(director, "steering_queue", None)
            if extra_sq:
                lock = getattr(director, "_lock", None)
                if lock is not None:
                    with lock:
                        extra = [str(x) for x in extra_sq]
                else:
                    extra = [str(x) for x in extra_sq]
                for item in extra:
                    if item not in items:
                        items.append(item)
        return items

    items = []
    if director is not None and hasattr(director, "steering_queue"):
        lock = getattr(director, "_lock", None)
        if lock is not None:
            with lock:
                items = [str(x) for x in director.steering_queue]
        else:
            items = [str(x) for x in director.steering_queue]
    pending = getattr(scheduler, "_pending_shoutout", None)
    if pending and pending not in items:
        items.insert(0, pending)
    return items


def build_status_payload(scheduler: RadioScheduler, director: Optional[Any] = None) -> dict[str, Any]:
    """Build full JSON status snapshot aligned to AudioBuffer read playhead."""
    eff_director = director if director is not None else getattr(scheduler, "director", None)
    now_playing, up_next = scheduler.get_now_playing_and_up_next()
    health = scheduler.buffer.health()
    sr = max(1, int(scheduler.buffer.sample_rate))
    ch = max(1, int(scheduler.buffer.channels))
    capacity_seconds = float(scheduler.buffer.capacity) / float(sr * ch)

    metrics = (
        scheduler.get_metrics_summary()
        if hasattr(scheduler, "get_metrics_summary")
        else {
            "live_rtf": 0.0,
            "avg_rtf": 0.0,
            "peak_memory_gb": 0.0,
            "mlx_peak_memory_gb": 0.0,
            "process_rss_gb": 0.0,
            "active_backend": "unknown",
            "vae_backend": "unknown",
            "mlx_cliff_detected": False,
            "track_count": int(scheduler.track_count),
        }
    )

    last_dj = scheduler.last_dj_script.text if scheduler.last_dj_script else None

    return {
        "type": "status",
        "state": scheduler.state.value,
        "now_playing": serialize_track(now_playing),
        "up_next": serialize_track(up_next),
        "last_dj_script": last_dj,
        "buffer": {
            "fill_seconds": round(float(health.fill_seconds), 3),
            "fill_percent": round(float(health.fill_percent), 2),
            "capacity_seconds": round(capacity_seconds, 2),
            "min_buffer_seconds": round(float(scheduler.buffer.min_buffer_seconds), 2),
            "total_underruns": int(health.total_underruns),
            "is_healthy": bool(health.is_healthy),
        },
        "waveform": compute_waveform_bins(scheduler.buffer, bins=64),
        "metrics": metrics,
        "steering_queue": _get_steering_queue(scheduler, eff_director),
    }


def _apply_steer(scheduler: RadioScheduler, director: Optional[Any], text: str) -> list[str]:
    cleaned = (text or "").strip()
    if not cleaned:
        raise ValueError("Steering text must not be blank")
    eff_director = director if director is not None else getattr(scheduler, "director", None)
    if eff_director is not None and callable(getattr(eff_director, "submit_listener_request", None)):
        eff_director.submit_listener_request(cleaned)
    scheduler.request_shoutout(cleaned)
    return _get_steering_queue(scheduler, eff_director)


def _apply_like(
    scheduler: RadioScheduler,
    track_id: Optional[str] = None,
    liked: Optional[bool] = None,
) -> tuple[Track, int]:
    """Toggle or set liked flag; returns (track, 0) or raises HTTPException."""
    if track_id is not None:
        track = scheduler.find_track(track_id)
        if track is None:
            raise HTTPException(status_code=404, detail=f"Track '{track_id}' not found")
    else:
        track = scheduler.get_now_playing()
        if track is None:
            raise HTTPException(status_code=409, detail="No active track to like")

    track.liked = (not track.liked) if liked is None else bool(liked)
    if hasattr(scheduler, "notify_status_change"):
        scheduler.notify_status_change()
    return track, 200


def _apply_save(
    scheduler: RadioScheduler,
    saved_dir: Path,
    track_id: Optional[str] = None,
    fmt: str = "mp3",
) -> tuple[Track, Path, str]:
    normalized_fmt = (fmt or "mp3").strip().lower()
    if normalized_fmt not in {"mp3", "wav"}:
        raise HTTPException(status_code=400, detail=f"Unsupported format '{fmt}'; use 'mp3' or 'wav'")

    if track_id is not None:
        track = scheduler.find_track(track_id)
        if track is None:
            raise HTTPException(status_code=404, detail=f"Track '{track_id}' not found")
    else:
        track = scheduler.get_now_playing()
        if track is None:
            raise HTTPException(status_code=409, detail="No active track to save")

    try:
        out_path = save_track(track, saved_dir, fmt=normalized_fmt)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return track, out_path, normalized_fmt


def create_app(
    scheduler: RadioScheduler,
    director: Optional[Any] = None,
    saved_dir: Path = Path("outputs/saved"),
    stream_hub: Optional[Any] = None,
) -> FastAPI:
    """Create the FastAPI + WebSocket control panel application."""
    app = FastAPI(title="Infinite Echo Control Panel", version="2.0.0")
    eff_director = director if director is not None else getattr(scheduler, "director", None)
    resolved_saved_dir = Path(saved_dir)

    app.state.scheduler = scheduler
    app.state.director = eff_director
    app.state.saved_dir = resolved_saved_dir
    app.state.stream_hub = stream_hub

    @app.get("/", response_class=HTMLResponse)
    async def get_index():
        if INDEX_HTML_PATH.exists():
            return FileResponse(str(INDEX_HTML_PATH), media_type="text/html")
        return HTMLResponse("<h1>Infinite Echo</h1><p>index.html missing</p>", status_code=200)

    @app.get("/api/status")
    async def get_status():
        return build_status_payload(scheduler, eff_director)

    @app.post("/api/steer")
    async def post_steer(req: SteerRequest):
        try:
            queue_items = _apply_steer(scheduler, eff_director, req.text)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "status": "queued",
            "text": req.text.strip(),
            "steering_queue": queue_items,
        }

    @app.post("/api/skip")
    async def post_skip():
        scheduler.request_skip()
        return {"status": "skipped", "state": scheduler.state.value}

    @app.post("/api/like")
    async def post_like(req: Optional[LikeRequest] = Body(default=None)):
        track_id = req.track_id if req is not None else None
        liked = req.liked if req is not None else None
        track, _ = _apply_like(scheduler, track_id=track_id, liked=liked)
        return {
            "track_id": track.track_id,
            "title": track.title,
            "liked": bool(track.liked),
        }

    @app.post("/api/save")
    async def post_save(req: Optional[SaveRequest] = Body(default=None)):
        track_id = req.track_id if req is not None else None
        fmt = req.format if req is not None else "mp3"
        track, out_path, normalized_fmt = _apply_save(
            scheduler,
            resolved_saved_dir,
            track_id=track_id,
            fmt=fmt,
        )
        return {
            "path": str(out_path),
            "format": normalized_fmt,
            "track_id": track.track_id,
            "title": track.title,
        }

    @app.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket):
        await websocket.accept()
        loop = asyncio.get_running_loop()
        wake_event = asyncio.Event()

        def _on_status_change() -> None:
            try:
                loop.call_soon_threadsafe(wake_event.set)
            except RuntimeError:
                pass

        has_listener_api = hasattr(scheduler, "add_status_listener") and hasattr(
            scheduler, "remove_status_listener"
        )
        if has_listener_api:
            scheduler.add_status_listener(_on_status_change)

        async def _sender() -> None:
            # Push initial snapshot immediately upon connect
            await websocket.send_json(build_status_payload(scheduler, eff_director))
            while True:
                wake_event.clear()
                try:
                    await asyncio.wait_for(wake_event.wait(), timeout=0.5)
                except asyncio.TimeoutError:
                    pass
                await websocket.send_json(build_status_payload(scheduler, eff_director))

        async def _receiver() -> None:
            while True:
                msg = await websocket.receive_json()
                if not isinstance(msg, dict):
                    await websocket.send_json(
                        {"type": "action_result", "ok": False, "error": "Invalid JSON message"}
                    )
                    continue

                action = str(msg.get("type") or "").strip().lower()
                if action == "steer":
                    try:
                        queue_items = _apply_steer(scheduler, eff_director, str(msg.get("text") or ""))
                        await websocket.send_json(
                            {
                                "type": "action_result",
                                "action": "steer",
                                "ok": True,
                                "steering_queue": queue_items,
                            }
                        )
                    except ValueError as exc:
                        await websocket.send_json(
                            {
                                "type": "action_result",
                                "action": "steer",
                                "ok": False,
                                "error": str(exc),
                            }
                        )
                elif action == "skip":
                    scheduler.request_skip()
                    await websocket.send_json(
                        {
                            "type": "action_result",
                            "action": "skip",
                            "ok": True,
                            "state": scheduler.state.value,
                        }
                    )
                elif action == "like":
                    try:
                        track, _ = _apply_like(
                            scheduler,
                            track_id=msg.get("track_id"),
                            liked=msg.get("liked"),
                        )
                        await websocket.send_json(
                            {
                                "type": "action_result",
                                "action": "like",
                                "ok": True,
                                "track_id": track.track_id,
                                "liked": bool(track.liked),
                            }
                        )
                    except HTTPException as exc:
                        await websocket.send_json(
                            {
                                "type": "action_result",
                                "action": "like",
                                "ok": False,
                                "status_code": exc.status_code,
                                "error": exc.detail,
                            }
                        )
                elif action == "save":
                    try:
                        track, out_path, normalized_fmt = _apply_save(
                            scheduler,
                            resolved_saved_dir,
                            track_id=msg.get("track_id"),
                            fmt=str(msg.get("format") or "mp3"),
                        )
                        await websocket.send_json(
                            {
                                "type": "action_result",
                                "action": "save",
                                "ok": True,
                                "path": str(out_path),
                                "format": normalized_fmt,
                                "track_id": track.track_id,
                            }
                        )
                    except HTTPException as exc:
                        await websocket.send_json(
                            {
                                "type": "action_result",
                                "action": "save",
                                "ok": False,
                                "status_code": exc.status_code,
                                "error": exc.detail,
                            }
                        )
                else:
                    await websocket.send_json(
                        {
                            "type": "action_result",
                            "action": action,
                            "ok": False,
                            "error": f"Unknown action '{action}'",
                        }
                    )
                wake_event.set()

        sender_task = asyncio.create_task(_sender())
        receiver_task = asyncio.create_task(_receiver())
        try:
            done, pending = await asyncio.wait(
                {sender_task, receiver_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in pending:
                task.cancel()
            for task in done:
                exc = task.exception()
                if exc is not None and not isinstance(exc, (WebSocketDisconnect, asyncio.CancelledError)):
                    raise exc
        except WebSocketDisconnect:
            pass
        finally:
            for task in (sender_task, receiver_task):
                if not task.done():
                    task.cancel()
            if has_listener_api:
                scheduler.remove_status_listener(_on_status_change)

    # Extension hook for R4 StreamBroadcastHub (/stream.wav, /stream.mp3)
    if stream_hub is not None:
        mount_fn = getattr(stream_hub, "mount_routes", None)
        if callable(mount_fn):
            mount_fn(app)
        else:
            if callable(getattr(stream_hub, "wav_async_stream", None)) or callable(
                getattr(stream_hub, "wav_stream_generator", None)
            ):
                @app.get("/stream.wav")
                async def stream_wav(request: Request):
                    body = (
                        stream_hub.wav_async_stream(request=request)
                        if callable(getattr(stream_hub, "wav_async_stream", None))
                        else stream_hub.wav_stream_generator()
                    )
                    return StreamingResponse(
                        body,
                        media_type="audio/wav",
                        headers={
                            "Cache-Control": "no-store",
                            "icy-name": "Infinite Echo",
                            "icy-genre": "AI Radio",
                            "Accept-Ranges": "none",
                        },
                    )

            if callable(getattr(stream_hub, "mp3_async_stream", None)) or callable(
                getattr(stream_hub, "mp3_stream_generator", None)
            ):
                @app.get("/stream.mp3")
                async def stream_mp3(request: Request):
                    if hasattr(stream_hub, "mp3_available") and not stream_hub.mp3_available:
                        raise HTTPException(status_code=503, detail="MP3 streaming unavailable")
                    body = (
                        stream_hub.mp3_async_stream(request=request)
                        if callable(getattr(stream_hub, "mp3_async_stream", None))
                        else stream_hub.mp3_stream_generator()
                    )
                    return StreamingResponse(
                        body,
                        media_type="audio/mpeg",
                        headers={
                            "Cache-Control": "no-store",
                            "icy-name": "Infinite Echo",
                            "icy-genre": "AI Radio",
                            "Accept-Ranges": "none",
                        },
                    )

    return app


class WebServerRunner:
    """Runs FastAPI/Uvicorn in a background daemon thread with clean shutdown."""

    def __init__(
        self,
        app: FastAPI,
        host: str = "127.0.0.1",
        port: int = 8080,
    ):
        self.app = app
        self.host = host
        self.port = int(port)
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
            name="infinite-echo-web",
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
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)
        self._thread = None
