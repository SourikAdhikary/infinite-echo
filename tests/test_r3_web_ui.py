"""Black-box acceptance & regression tests for Milestone 3 (R3: Local Web UI & Live Steering).

Covers SPEC.md §5.2, §6 M3, §7, and §8.3 using FastAPI TestClient and mutagen:
1. `GET /` serves Web UI HTML control panel.
2. `GET /api/status` exposes Now Playing (title, lyrics, mood/genre tags, bpm,
   keyscale, arc_phase), Up Next, 64-bin waveform, buffer health gauge, live RTF,
   and active MLX backend badge.
3. `WS /ws` streams live JSON status updates and handles WebSocket actions (`steer`, `like`).
4. `POST /api/steer` alters upcoming StationDirector programming and triggers an on-air
   DJ shout-out via `scheduler.request_shoutout(...)`.
5. `POST /api/skip` invokes `scheduler.request_skip()` cleanly and advances playhead.
6. `POST /api/like` toggles/updates `liked` state and returns `404`/`409` on unknown/missing track.
7. `POST /api/save` exports sanitized `wav` and `mp3` files to disk verified via `mutagen`
   (`TIT2`, `TPE1`, `USLT` lyrics tags), plus `404`/`409` error handling.
8. `radio_station.py` CLI flags (`--web`, `--no-web`, `--web-host`, `--web-port`, `--saved-dir`).
"""

from __future__ import annotations

import inspect
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from mutagen.id3 import ID3
from mutagen.wave import WAVE

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pipeline.radio_station as radio_station_mod
import pipeline.web_server as web_server_mod
from pipeline.broadcast import AudioBuffer, CHANNELS, SAMPLE_RATE
from pipeline.fusion_engine import FusionEngine
from pipeline.scheduler import DJScript, GenerationMetrics, RadioScheduler, Track
from pipeline.station_director import StationDirector


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_track(
    title: str = "Velvet Horizon",
    duration_seconds: float = 4.0,
    mood: str = "nocturnal",
    genre: str = "synthwave",
    bpm: int = 112,
    keyscale: str = "A minor",
    arc_phase: str = "Peak",
    lyrics: str = "[Verse 1]\nNeon rain on glass tonight\n[Chorus]\nEchoes carry us to dawn",
    active_backend: str = "mlx",
    rtf: float = 0.42,
) -> Track:
    n_frames = int(round(duration_seconds * SAMPLE_RATE))
    t = np.linspace(0.0, duration_seconds, n_frames, endpoint=False, dtype=np.float32)
    mono = (0.2 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    samples = np.repeat(mono[:, None], CHANNELS, axis=1).ravel()
    metrics = GenerationMetrics(
        duration_seconds=duration_seconds,
        generation_time_seconds=duration_seconds * rtf,
        rtf=rtf,
        peak_memory_gb=4.2,
        mlx_peak_memory_gb=3.8,
        process_rss_gb=4.2,
        active_backend=active_backend,
        vae_backend="mlx",
        mlx_cliff_detected=False,
    )
    return Track(
        title=title,
        audio_samples=samples,
        duration_seconds=duration_seconds,
        lyrics=lyrics,
        mood=mood,
        genre=genre,
        bpm=bpm,
        keyscale=keyscale,
        prompt="Warm analog synthwave",
        vocal_language="en",
        instrumental=False,
        arc_phase=arc_phase,
        metrics=metrics,
    )


def _build_station_fixture(tmp_path: Path, prefill: bool = True):
    buf = AudioBuffer(seconds=30, sample_rate=SAMPLE_RATE, channels=CHANNELS, min_buffer_seconds=2.0)
    director = StationDirector(
        base_prompt="Atmospheric synthwave with warm analog pads",
        genre="synthwave",
        mood="nocturnal",
        song_mode="lyrical",
    )

    t1 = _make_track(title="Midnight Signal", duration_seconds=4.0, bpm=110, keyscale="C major")
    t2 = _make_track(title="Solar Afterglow", duration_seconds=4.0, bpm=116, keyscale="G major")
    tracks = [t1, t2]
    idx = 0

    def music_gen() -> Track:
        nonlocal idx
        tr = tracks[min(idx, len(tracks) - 1)]
        idx += 1
        return tr

    def dj_gen(cur, nxt, **kwargs) -> DJScript:
        return DJScript(
            text="Live on Infinite Echo!",
            audio_samples=np.zeros(SAMPLE_RATE * CHANNELS // 2, dtype=np.float32),
            duration_seconds=0.5,
        )

    scheduler = RadioScheduler(
        buffer=buf,
        music_generator=music_gen,
        dj_generator=dj_gen,
        fusion_obj=FusionEngine(),
        transition_mode="crossfade",
        fusion_duration=0.5,
        interstitial_interval_tracks=1,
        min_buffer_seconds=2.0,
        director=director,
    )

    if prefill:
        scheduler.commit_initial_track(t1)
        scheduler.next_track = t2
        scheduler.last_dj_script = DJScript(
            text="You just heard Midnight Signal. Up next: Solar Afterglow.",
            audio_samples=np.zeros(100, dtype=np.float32),
            duration_seconds=1.5,
        )
        # Drain a small slice so waveform tap / buffer activity is exercised if attached later.
        buf.read(512 * CHANNELS)

    app = _create_web_app(scheduler=scheduler, director=director, saved_dir=tmp_path)
    return app, scheduler, director, buf, t1, t2


def _create_web_app(scheduler: RadioScheduler, director: StationDirector, saved_dir: Path):
    for fn_name in ("create_app", "create_web_app", "build_app", "make_app"):
        fn = getattr(web_server_mod, fn_name, None)
        if callable(fn):
            sig = inspect.signature(fn)
            kwargs = {}
            for k, v in (
                ("scheduler", scheduler),
                ("director", director),
                ("station_director", director),
                ("saved_dir", saved_dir),
            ):
                if k in sig.parameters:
                    kwargs[k] = v
            return fn(**kwargs)

    for cls_name in ("RadioWebServer", "WebServer", "WebControlPanel"):
        cls = getattr(web_server_mod, cls_name, None)
        if cls is not None:
            sig = inspect.signature(cls.__init__)
            kwargs = {}
            for k, v in (
                ("scheduler", scheduler),
                ("director", director),
                ("station_director", director),
                ("saved_dir", saved_dir),
            ):
                if k in sig.parameters:
                    kwargs[k] = v
            inst = cls(**kwargs)
            return getattr(inst, "app", inst)

    raise AttributeError("pipeline.web_server has no recognized FastAPI app factory or server class")


# ---------------------------------------------------------------------------
# 1 & 2. GET / and GET /api/status
# ---------------------------------------------------------------------------


def test_web_ui_html_and_status_snapshot(tmp_path: Path):
    """GET / returns HTML control panel and GET /api/status returns full broadcast snapshot."""
    app, scheduler, director, buf, t1, _ = _build_station_fixture(tmp_path, prefill=True)

    with TestClient(app) as client:
        # Read a block after app creation in case app attaches a buffer tap.
        buf.read(512 * CHANNELS)

        root = client.get("/")
        assert root.status_code == 200
        assert "text/html" in root.headers.get("content-type", "")
        html_low = root.text.lower()
        assert "infinite echo" in html_low
        for token in ("skip", "like", "save", "steer"):
            assert token in html_low, f"Expected control '{token}' in index.html"

        res = client.get("/api/status")
        assert res.status_code == 200
        data = res.json()

        assert "now_playing" in data and data["now_playing"] is not None
        np_info = data["now_playing"]
        assert np_info["title"] == t1.title
        assert np_info["lyrics"] == t1.lyrics
        assert np_info["mood"] == t1.mood
        assert np_info["genre"] == t1.genre
        assert np_info["bpm"] == t1.bpm
        assert np_info["keyscale"] == t1.keyscale
        assert np_info["arc_phase"] == t1.arc_phase

        assert "up_next" in data
        assert "buffer" in data
        for key in ("fill_seconds", "fill_percent", "capacity_seconds", "min_buffer_seconds", "total_underruns", "is_healthy"):
            assert key in data["buffer"], f"Missing buffer.{key}"

        assert "waveform" in data and isinstance(data["waveform"], list)
        assert len(data["waveform"]) == 64

        assert "metrics" in data
        for key in (
            "live_rtf",
            "avg_rtf",
            "peak_memory_gb",
            "mlx_peak_memory_gb",
            "process_rss_gb",
            "active_backend",
            "vae_backend",
            "mlx_cliff_detected",
            "track_count",
        ):
            assert key in data["metrics"], f"Missing metrics.{key}"
        assert data["metrics"]["active_backend"] == "mlx"
        assert data["metrics"]["live_rtf"] == pytest.approx(0.42, abs=1e-3)
        assert "steering_queue" in data


# ---------------------------------------------------------------------------
# 3. WS /ws live status streaming & action handling
# ---------------------------------------------------------------------------


def test_websocket_streams_status_and_handles_actions(tmp_path: Path):
    """WS /ws pushes live JSON status and processes steer/like actions."""
    app, scheduler, director, _, t1, _ = _build_station_fixture(tmp_path, prefill=True)

    with TestClient(app) as client:
        with client.websocket_connect("/ws") as ws:
            initial = ws.receive_json()
            assert initial["now_playing"]["title"] == t1.title
            assert len(initial["waveform"]) == 64

            ws.send_json({"type": "like"})
            # Drain frames until updated liked=True arrives (or immediate push).
            liked_seen = False
            for _ in range(5):
                msg = ws.receive_json()
                if msg.get("now_playing", {}).get("liked") is True:
                    liked_seen = True
                    break
            assert liked_seen or t1.liked is True

            ws.send_json({"type": "steer", "text": "warm jazzy lo-fi saxophone"})
            steer_seen = False
            for _ in range(5):
                msg = ws.receive_json()
                if "warm jazzy lo-fi saxophone" in msg.get("steering_queue", []):
                    steer_seen = True
                    break
            assert steer_seen or "warm jazzy lo-fi saxophone" in list(director.steering_queue)


# ---------------------------------------------------------------------------
# 4. POST /api/steer
# ---------------------------------------------------------------------------


def test_post_steer_updates_director_and_triggers_shoutout(tmp_path: Path):
    """POST /api/steer queues director vibe shift, flushes look-ahead, and schedules DJ shout-out."""
    app, scheduler, director, _, _, _ = _build_station_fixture(tmp_path, prefill=True)
    # Seed unmixed look-ahead queue to verify steering flushes stale queued tracks.
    scheduler._gen_queue.put(_make_track("Stale Queued Track"))

    with TestClient(app) as client:
        res = client.post("/api/steer", json={"text": "energetic Tokyo city pop with slap bass"})
        assert res.status_code == 200
        body = res.json()
        assert "energetic Tokyo city pop with slap bass" in body.get("steering_queue", [])

        assert scheduler._pending_shoutout == "energetic Tokyo city pop with slap bass"
        assert scheduler._gen_queue.empty(), "Steering must flush unmixed look-ahead tracks"

        next_plan = director.next_plan()
        assert next_plan.steering_note == "energetic Tokyo city pop with slap bass"
        assert "city pop" in next_plan.prompt.lower()


# ---------------------------------------------------------------------------
# 5. POST /api/skip
# ---------------------------------------------------------------------------


def test_post_skip_invokes_request_skip_and_advances_playhead(tmp_path: Path):
    """POST /api/skip cleanly truncates unread audio and advances scheduler to next track."""
    app, scheduler, _, buf, t1, t2 = _build_station_fixture(tmp_path, prefill=True)

    with TestClient(app) as client:
        res = client.post("/api/skip")
        assert res.status_code == 200
        assert scheduler._skip_requested.is_set()
        # Unread buffer should be trimmed down to at most the ~50ms fade tail.
        assert buf.available_read() <= int(0.1 * SAMPLE_RATE) * CHANNELS

        # Mix Track 2 and confirm playhead advances cleanly from Track 1 to Track 2.
        assert scheduler.mix_and_commit_next_track(t2) is True
        # Drain past the 50ms fade tail into Track 2 body.
        buf.read(int(0.2 * SAMPLE_RATE) * CHANNELS)
        status = client.get("/api/status").json()
        assert status["now_playing"]["title"] == t2.title
        assert scheduler.last_track.title == t1.title


# ---------------------------------------------------------------------------
# 6. POST /api/like
# ---------------------------------------------------------------------------


def test_post_like_updates_state_and_handles_missing_or_unknown_track(tmp_path: Path):
    """POST /api/like updates liked state and returns 404/409 for unknown/missing tracks."""
    # Active track case
    app, _, _, _, t1, _ = _build_station_fixture(tmp_path, prefill=True)
    with TestClient(app) as client:
        res = client.post("/api/like", json={})
        assert res.status_code == 200
        assert t1.liked is True
        assert res.json().get("liked") is True

        unknown = client.post("/api/like", json={"track_id": "nonexistent_id"})
        assert unknown.status_code == 404

    # No active track case -> 409 (or 404)
    empty_app, _, _, _, _, _ = _build_station_fixture(tmp_path / "empty", prefill=False)
    with TestClient(empty_app) as empty_client:
        missing = empty_client.post("/api/like", json={})
        assert missing.status_code in (404, 409)


# ---------------------------------------------------------------------------
# 7. POST /api/save (WAV + MP3 export with mutagen ID3/USLT verification)
# ---------------------------------------------------------------------------


def test_post_save_exports_wav_and_mp3_with_mutagen_tags_and_sanitized_paths(tmp_path: Path):
    """POST /api/save writes sanitized WAV & MP3 files with TIT2, TPE1, and USLT lyrics verified by mutagen."""
    saved_dir = tmp_path / "saved"
    app, scheduler, director, _, t1, _ = _build_station_fixture(saved_dir, prefill=True)
    t1.title = "../../Weird: Title / Mix?"

    with TestClient(app) as client:
        # Export WAV
        wav_res = client.post("/api/save", json={"format": "wav"})
        assert wav_res.status_code == 200, wav_res.text
        wav_payload = wav_res.json()
        wav_path = Path(wav_payload["path"]).resolve()
        assert wav_path.exists()
        assert wav_path.suffix.lower() == ".wav"
        assert wav_path.parent == saved_dir.resolve(), "Filename sanitization failed to keep file inside saved_dir"

        wav_tags = WAVE(str(wav_path)).tags
        assert wav_tags is not None
        assert str(wav_tags["TIT2"]) == t1.title
        assert str(wav_tags["TPE1"]) == "Infinite Echo AI"
        wav_uslt = [frame for key, frame in wav_tags.items() if key.startswith("USLT")]
        assert wav_uslt and t1.lyrics.strip() in wav_uslt[0].text

        # Export MP3
        mp3_res = client.post("/api/save", json={"format": "mp3"})
        assert mp3_res.status_code == 200, mp3_res.text
        mp3_payload = mp3_res.json()
        mp3_path = Path(mp3_payload["path"]).resolve()
        assert mp3_path.exists()
        assert mp3_path.suffix.lower() == ".mp3"
        assert mp3_path.parent == saved_dir.resolve()

        id3 = ID3(str(mp3_path))
        assert str(id3["TIT2"]) == t1.title
        assert str(id3["TPE1"]) == "Infinite Echo AI"
        mp3_uslt = id3.getall("USLT")
        assert mp3_uslt and t1.lyrics.strip() in mp3_uslt[0].text

        # Unknown track_id -> 404
        not_found = client.post("/api/save", json={"track_id": "missing_track", "format": "wav"})
        assert not_found.status_code == 404

    # Empty now_playing -> 409
    empty_app, _, _, _, _, _ = _build_station_fixture(tmp_path / "empty_save", prefill=False)
    with TestClient(empty_app) as empty_client:
        no_track = empty_client.post("/api/save", json={"format": "wav"})
        assert no_track.status_code == 409


# ---------------------------------------------------------------------------
# 8. CLI flags in radio_station.py
# ---------------------------------------------------------------------------


def test_radio_station_web_cli_flags():
    """radio_station.py parser accepts --web, --no-web, --web-host, --web-port, --saved-dir."""
    parser = radio_station_mod.build_arg_parser()

    defaults = parser.parse_args([])
    assert defaults.web is True
    assert defaults.web_host == "127.0.0.1"
    assert defaults.web_port == 8080
    assert defaults.saved_dir == "outputs/saved"

    custom = parser.parse_args(
        [
            "--no-web",
            "--web-host",
            "0.0.0.0",
            "--web-port",
            "9090",
            "--saved-dir",
            "/tmp/ie_saved",
        ]
    )
    assert custom.web is False
    assert custom.web_host == "0.0.0.0"
    assert custom.web_port == 9090
    assert custom.saved_dir == "/tmp/ie_saved"
