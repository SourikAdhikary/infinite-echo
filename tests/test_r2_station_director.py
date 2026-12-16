"""Black-box acceptance & regression tests for Milestone 2 (R2: Station Director & Lyrical Vocals).

Covers SPEC.md §5.1, §6 M2, §7, and §8.2 without model downloads or multi-GB weight loads:
1. StationDirector multi-track progression (arc phases, distinct titles, BPM/keyscale
   continuity, varied prompts, instrumental/lyrical/mixed rotation, listener steering).
2. Rich DJ context (`build_dj_context`) and consumption by `DJInterstitial`.
3. Async DJ script pre-generation off the critical path via `prepare_script` +
   `precomputed_script` and `RadioScheduler` integration.
4. `tests/test_vocals_base_model.py` import safety (no top-level side effects), proper
   handler initialization API usage, and graceful handling of missing `acestep-v15-base`.
5. `PLANNER_MODE_LYRICAL_DEFAULT` contract in `pipeline/music_gen.py` and
   `radio_station.py` CLI resolution (`--music-use-llm` / `--no-music-llm` overrides,
   `--song-mode mixed`).
"""

from __future__ import annotations

import importlib
import inspect
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pipeline.music_gen as music_gen_mod
import pipeline.radio_station as radio_station_mod
from pipeline.broadcast import AudioBuffer, CHANNELS, SAMPLE_RATE
from pipeline.dj_interstitial import DJEmotion, DJInterstitial
from pipeline.fusion_engine import FusionEngine
from pipeline.music_gen import MusicGenerator
from pipeline.scheduler import DJScript, RadioScheduler, Track
from pipeline.station_director import StationDirector, TrackPlan


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_director(**kwargs) -> StationDirector:
    sig = inspect.signature(StationDirector.__init__)
    accepted = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return StationDirector(**accepted)


def _next_plan(director: StationDirector):
    for method_name in ("plan_next_track", "next_track", "plan_track", "generate_plan"):
        fn = getattr(director, method_name, None)
        if callable(fn):
            return fn()
    raise AttributeError("StationDirector has no track planning method")


def _make_dummy_track(title: str = "Dummy Track", duration_seconds: float = 3.0, mood: str = "calm") -> Track:
    n = int(round(duration_seconds * SAMPLE_RATE)) * CHANNELS
    return Track(
        title=title,
        audio_samples=np.full(n, 0.1, dtype=np.float32),
        duration_seconds=duration_seconds,
        mood=mood,
    )


# ---------------------------------------------------------------------------
# 1. StationDirector multi-track progression, rotation & listener steering
# ---------------------------------------------------------------------------


def test_station_director_multi_track_arc_titles_bpm_key_and_prompts():
    """Verify 6-track progression has distinct titles, arc progression, BPM/key continuity, and varied prompts."""
    base_prompt = "Atmospheric ambient synthwave with warm analog pads and deep sub bass"
    director = _make_director(
        base_prompt=base_prompt,
        prompt=base_prompt,
        genre="synthwave",
        mood="calm",
        song_mode="instrumental",
        rotation="instrumental",
    )

    plans: list[TrackPlan] = [_next_plan(director) for _ in range(6)]

    # Distinct non-repeating titles, never prompt[:50].
    titles = [p.title for p in plans]
    assert all(isinstance(t, str) and t.strip() for t in titles)
    assert len(set(titles)) == len(plans), f"Duplicate titles in progression: {titles}"
    assert all(t != base_prompt[:50] and t != p.prompt[:50] for t, p in zip(titles, plans))

    # Show arc progression across phases.
    arc_phases = [p.arc_phase for p in plans]
    expected_phases = ["Warmup", "Lift", "Peak", "Afterglow", "Late Night"]
    assert arc_phases[0] == "Warmup"
    assert len(set(arc_phases)) >= 4, f"Expected multi-phase arc progression, got {arc_phases}"
    for phase in arc_phases:
        assert phase in expected_phases, f"Unexpected arc phase: {phase}"

    # Smooth BPM continuity within reasonable genre bounds and non-empty keyscale.
    for i, p in enumerate(plans):
        assert isinstance(p.bpm, int) and 60 <= p.bpm <= 160, f"Out-of-bounds BPM: {p.bpm}"
        assert isinstance(p.keyscale, str) and len(p.keyscale.strip()) > 0, "keyscale must be non-empty"
        if i > 0:
            assert abs(p.bpm - plans[i - 1].bpm) <= 15, (
                f"Abrupt BPM jump from {plans[i - 1].bpm} to {p.bpm}"
            )

    # Prompts must evolve across tracks rather than repeating one static string.
    prompts = [p.prompt for p in plans]
    assert len(set(prompts)) >= 4, f"Prompts did not vary sufficiently: {prompts}"


def test_station_director_rotation_modes_and_listener_steering():
    """Verify instrumental, lyrical, and mixed rotations plus listener steering."""
    # Instrumental mode
    inst_dir = _make_director(base_prompt="Soft lo-fi beats", song_mode="instrumental", rotation="instrumental")
    inst_plans = [_next_plan(inst_dir) for _ in range(4)]
    assert all(p.instrumental is True for p in inst_plans)

    # Lyrical mode
    lyr_dir = _make_director(base_prompt="Dreamy indie synthpop", song_mode="lyrical", rotation="lyrical")
    lyr_plans = [_next_plan(lyr_dir) for _ in range(4)]
    assert all(p.instrumental is False for p in lyr_plans)
    assert all(p.lyrics and "[Verse" in p.lyrics for p in lyr_plans)

    # Mixed mode rotates between vocal and instrumental tracks
    mix_dir = _make_director(base_prompt="Midnight electronic", song_mode="mixed", rotation="mixed")
    mix_plans = [_next_plan(mix_dir) for _ in range(6)]
    inst_flags = [p.instrumental for p in mix_plans]
    assert True in inst_flags and False in inst_flags, (
        f"Mixed rotation must include both vocal and instrumental tracks, got {inst_flags}"
    )

    # Listener steering adjusts upcoming track prompt/mood/steering_note
    mix_dir.submit_listener_request("upbeat Tokyo city pop with bright saxophone")
    steered = _next_plan(mix_dir)
    combined = f"{steered.prompt} {steered.mood} {steered.steering_note or ''}".lower()
    assert steered.steering_note, "Expected steering_note to be populated on steered track"
    assert any(tok in combined for tok in ("city pop", "saxophone", "tokyo", "upbeat")), (
        f"Steering cue not reflected in planned track: {steered}"
    )


# ---------------------------------------------------------------------------
# 2. Rich DJ context (`build_dj_context`) & DJInterstitial integration
# ---------------------------------------------------------------------------


def test_build_dj_context_fields_and_dj_interstitial_usage(monkeypatch):
    """build_dj_context() exposes full show context and DJInterstitial consumes it cleanly."""
    director = _make_director(
        base_prompt="Warm melodic house",
        genre="house",
        mood="warm",
        song_mode="mixed",
        rotation="mixed",
    )
    first_plan = _next_plan(director)
    second_plan = _next_plan(director)
    current_track = Track(
        title=first_plan.title,
        audio_samples=np.zeros(1000, dtype=np.float32),
        duration_seconds=30.0,
        mood=first_plan.mood,
        genre=first_plan.genre,
        bpm=first_plan.bpm,
        keyscale=first_plan.keyscale,
        arc_phase=first_plan.arc_phase,
    )

    ctx = director.build_dj_context(
        current_track,
        second_plan,
        listener_context="sunset rooftop chill",
    )
    required_keys = {
        "time_of_day",
        "arc_phase",
        "vibe_shift",
        "recent_titles",
        "upcoming_title",
        "upcoming_mood",
        "upcoming_bpm",
        "upcoming_key",
        "listener_context",
    }
    assert required_keys.issubset(ctx.keys()), f"Missing keys: {required_keys - set(ctx.keys())}"
    assert ctx["upcoming_title"] == second_plan.title
    assert ctx["upcoming_mood"] == second_plan.mood
    assert ctx["upcoming_bpm"] == second_plan.bpm
    assert ctx["upcoming_key"] == second_plan.keyscale
    assert ctx["arc_phase"] == second_plan.arc_phase
    assert ctx["listener_context"] == "sunset rooftop chill"
    assert isinstance(ctx["recent_titles"], list)

    monkeypatch.setattr(DJInterstitial, "_load_tts", lambda self: setattr(self, "_tts_model", None))
    dj = DJInterstitial(mode="resident", script_mode="template")
    script = dj.generate(
        current_track,
        None,
        listener_context="sunset rooftop chill",
        director_context=ctx,
    )
    assert "sunset rooftop chill" in script.text.lower()
    assert second_plan.title[:20].lower() in script.text.lower() or "special" in script.text.lower()


# ---------------------------------------------------------------------------
# 3. Async DJ script pre-generation off the critical path
# ---------------------------------------------------------------------------


def test_async_dj_script_pregeneration_off_critical_path(monkeypatch):
    """Slow prepare_script runs off-path while playback/music proceeds and is consumed via precomputed_script."""
    monkeypatch.setattr(DJInterstitial, "_load_tts", lambda self: setattr(self, "_tts_model", None))
    dj = DJInterstitial(mode="resident", script_mode="template")

    prepare_thread_ids: list[int] = []
    prepare_calls = 0

    def slow_prepare_script(current_track, next_track, listener_context=None, director_context=None):
        nonlocal prepare_calls
        prepare_calls += 1
        prepare_thread_ids.append(threading.get_ident())
        time.sleep(0.15)
        nxt_title = next_track.title if next_track else "Next Track"
        return (f"Precomputed intro for {nxt_title}", DJEmotion(0.5, 0.5, "neutral"))

    monkeypatch.setattr(dj, "prepare_script", slow_prepare_script)

    # First verify DJInterstitial.generate() skips prepare_script when precomputed_script is provided.
    t1 = _make_dummy_track("First Horizon", duration_seconds=2.0)
    t2 = _make_dummy_track("Second Pulse", duration_seconds=2.0)
    pre_tuple = ("Precomputed direct intro", DJEmotion(0.4, 0.6, "energetic"))
    t0 = time.perf_counter()
    direct_script = dj.generate(t1, t2, precomputed_script=pre_tuple)
    elapsed_direct = time.perf_counter() - t0
    assert prepare_calls == 0
    assert elapsed_direct < 0.1
    assert direct_script.text == "Precomputed direct intro"

    # Now exercise concurrent off-path pre-generation overlapping with scheduler work.
    director = _make_director(base_prompt="Melodic electronic", song_mode="instrumental")
    buf = AudioBuffer(seconds=30, min_buffer_seconds=1.0)
    fusion = FusionEngine()

    generated_tracks: list[Track] = []
    consumed_precomputed: list[bool] = []
    main_tid = threading.get_ident()

    def music_gen() -> Track:
        plan = _next_plan(director)
        tr = _make_dummy_track(plan.title, duration_seconds=3.0, mood=plan.mood)
        tr.bpm = plan.bpm
        tr.keyscale = plan.keyscale
        tr.arc_phase = plan.arc_phase
        generated_tracks.append(tr)
        return tr

    def dj_gen(current, nxt, listener_context=None, director_context=None, precomputed_script=None):
        consumed_precomputed.append(precomputed_script is not None)
        return dj.generate(
            current,
            nxt,
            listener_context=listener_context,
            director_context=director_context,
            precomputed_script=precomputed_script,
        )

    sched_sig = inspect.signature(RadioScheduler.__init__)
    sched_kwargs = {
        "buffer": buf,
        "music_generator": music_gen,
        "dj_generator": dj_gen,
        "fusion_obj": fusion,
        "transition_mode": "crossfade",
        "fusion_duration": 0.5,
        "interstitial_interval_tracks": 1,
        "min_buffer_seconds": 1.0,
    }
    if "dj_obj" in sched_sig.parameters:
        sched_kwargs["dj_obj"] = dj
    if "director" in sched_sig.parameters:
        sched_kwargs["director"] = director
    elif "station_director" in sched_sig.parameters:
        sched_kwargs["station_director"] = director
    if "async_dj_pregen" in sched_sig.parameters:
        sched_kwargs["async_dj_pregen"] = True

    scheduler = RadioScheduler(**sched_kwargs)

    # If RadioScheduler manages async pregen internally, verify it completes 2+ tracks cleanly.
    # Also verify ThreadPoolExecutor overlap pattern if scheduler uses external precompute.
    scheduler.start(threaded=True, look_ahead=False)
    try:
        deadline = time.perf_counter() + 10.0
        while time.perf_counter() < deadline:
            if scheduler.track_count >= 2 and scheduler.current_track is not None and len(consumed_precomputed) >= 1:
                break
            time.sleep(0.02)
        assert len(consumed_precomputed) >= 1, "Scheduler never invoked DJ generator"
    finally:
        scheduler.stop()

    # When scheduler supports dj_obj async pre-generation, verify precomputed_script was used off-thread.
    if "dj_obj" in sched_sig.parameters or "director" in sched_sig.parameters or "station_director" in sched_sig.parameters:
        assert any(consumed_precomputed), "Expected scheduler to supply precomputed_script from async executor"
        assert any(tid != main_tid for tid in prepare_thread_ids), (
            "Expected prepare_script to run in background worker thread"
        )
    else:
        with ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(dj.prepare_script, t1, t2)
            # Simulate foreground work running concurrently
            time.sleep(0.16)
            res = fut.result(timeout=1.0)
            s = dj.generate(t1, t2, precomputed_script=res)
            assert "Second Pulse" in s.text


# ---------------------------------------------------------------------------
# 4. tests/test_vocals_base_model.py import safety & missing base weights
# ---------------------------------------------------------------------------


def test_vocals_base_model_import_safe_and_handles_missing_base_weights(monkeypatch):
    """tests/test_vocals_base_model.py has zero import side effects and handles missing base weights cleanly."""
    # Clean import must not instantiate ACE-Step or execute generation.
    if "tests.test_vocals_base_model" in sys.modules:
        del sys.modules["tests.test_vocals_base_model"]
    mod = importlib.import_module("tests.test_vocals_base_model")
    assert hasattr(mod, "main")

    # Verify source calls proper handler init & result.audios (not result.results).
    src = Path(mod.__file__).read_text(encoding="utf-8")
    assert "initialize_service" in src
    assert "result.audios" in src
    assert "result.results" not in src

    # Simulate missing acestep-v15-base checkpoint and confirm main() exits gracefully without crashing.
    class FakeDit:
        def get_available_acestep_v15_models(self):
            return ["acestep-v15-turbo"]

        def initialize_service(self, **kwargs):
            raise AssertionError("Should not initialize missing base model without weights")

    class FakeLlm:
        def initialize(self, **kwargs):
            return "ok", True

    monkeypatch.setattr(mod, "AceStepHandler", FakeDit, raising=False)
    monkeypatch.setattr(mod, "LLMHandler", FakeLlm, raising=False)
    monkeypatch.setattr(sys, "argv", ["test_vocals_base_model.py", "--config", "acestep-v15-base"])

    # Should return cleanly (None or 0) or raise SystemExit(0) without an unhandled crash.
    try:
        ret = mod.main()
        assert ret in (None, 0)
    except SystemExit as exc:
        assert exc.code in (0, None)


# ---------------------------------------------------------------------------
# 5. PLANNER_MODE_LYRICAL_DEFAULT & radio_station CLI resolution
# ---------------------------------------------------------------------------


def test_planner_mode_lyrical_default_and_cli_resolution(monkeypatch):
    """Verify PLANNER_MODE_LYRICAL_DEFAULT exists and CLI --music-use-llm / --no-music-llm overrides it."""
    assert hasattr(music_gen_mod, "PLANNER_MODE_LYRICAL_DEFAULT")
    default_val = music_gen_mod.PLANNER_MODE_LYRICAL_DEFAULT
    assert isinstance(default_val, bool)

    # Check CLI parser accepts --song-mode mixed, --director/--no-director, and --music-use-llm default=None.
    parser = radio_station_mod.build_arg_parser() if hasattr(radio_station_mod, "build_arg_parser") else None
    if parser is not None:
        args_default = parser.parse_args(["--song-mode", "lyrical", "--mock-music"])
        assert args_default.music_use_llm is None
        args_mixed = parser.parse_args(["--song-mode", "mixed", "--no-director", "--director-rotation", "mixed"])
        assert args_mixed.song_mode == "mixed"
        assert args_mixed.director is False

    # Verify resolution via build_station (without loading real ACE-Step or Kokoro weights).
    captured_init_llm: list[bool] = []

    class FakeMusicGen:
        def __init__(self, **kwargs):
            captured_init_llm.append(bool(kwargs.get("init_llm")))
            self._initialized = False

        def generate(self, **kwargs):
            return _make_dummy_track(), None

        def decode_latents(self, latents):
            return np.zeros(SAMPLE_RATE * CHANNELS, dtype=np.float32)

        def extract_latents_from_audio(self, audio, **kwargs):
            return np.zeros((16, 64), dtype=np.float32)

        def unload(self):
            pass

    monkeypatch.setattr(radio_station_mod, "MusicGenerator", FakeMusicGen)
    monkeypatch.setattr(DJInterstitial, "_load_tts", lambda self: setattr(self, "_tts_model", None))
    monkeypatch.setattr(DJInterstitial, "_load_llm", lambda self: None)

    def _make_args(**overrides):
        base = dict(
            music_config="acestep-v15-turbo",
            music_backend="mlx",
            music_device="mps",
            music_use_llm=None,
            music_checkpoint_dir=None,
            mock_music=False,
            track_duration=10.0,
            music_prompt="Ambient electronic",
            song_mode="lyrical",
            music_lyrics=None,
            vocal_language="en",
            lyric_theme=None,
            music_steps=8,
            genre="synthpop",
            mood="calm",
            dj_model="mlx-community/Qwen3-4B-4bit",
            dj_backend="mlx",
            dj_mode="resident",
            tts_backend="mlx",
            dj_script_mode="template",
            dj_every_n_tracks=1,
            fusion_duration=2.0,
            transition_mode="crossfade",
            buffer_seconds=30,
            min_buffer_seconds=5.0,
            audio_backend="simulated",
            look_ahead=False,
            director=True,
            director_rotation="auto",
        )
        base.update(overrides)
        return SimpleNamespace(**base)

    # 1) lyrical + music_use_llm=None -> uses PLANNER_MODE_LYRICAL_DEFAULT
    radio_station_mod.build_station(_make_args(song_mode="lyrical", music_use_llm=None))
    # 2) lyrical + explicit True -> True
    radio_station_mod.build_station(_make_args(song_mode="lyrical", music_use_llm=True))
    # 3) lyrical + explicit False -> False
    radio_station_mod.build_station(_make_args(song_mode="lyrical", music_use_llm=False))
    # 4) instrumental + music_use_llm=None -> False
    radio_station_mod.build_station(_make_args(song_mode="instrumental", music_use_llm=None))

    assert captured_init_llm == [default_val, True, False, False]
