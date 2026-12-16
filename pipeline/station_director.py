"""
station_director.py
Dynamic show programming and narrative arc direction for Infinite Echo.

Responsibilities:
    - Progress tracks across a coherent show arc:
      Warmup -> Lift -> Peak -> Afterglow -> Late Night
    - Generate distinct, evocative song titles (never prompt[:50]) with history deduplication
    - Maintain smooth BPM continuity (+-4-8 BPM clamped to genre bounds)
    - Step harmonically through a circle-of-fifths key progression
    - Evolve generation prompts per arc phase and live listener steering requests
    - Rotate instrumental vs lyrical tracks (auto | lyrical | instrumental | mixed)
    - Build rich DJ context payloads for asynchronous script generation
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime
import hashlib
import re
import sys
import threading
from pathlib import Path
from typing import Any, Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline.lyrics import resolve_lyrics


ARC_PHASES: tuple[str, ...] = ("Warmup", "Lift", "Peak", "Afterglow", "Late Night")

CIRCLE_OF_FIFTHS: tuple[str, ...] = (
    "C major",
    "G major",
    "E minor",
    "A minor",
    "D minor",
    "F major",
    "Bb major",
    "G minor",
    "D major",
    "B minor",
    "E major",
    "C# minor",
    "A major",
    "F# minor",
    "Eb major",
    "C minor",
)

GENRE_BPM_BOUNDS: dict[str, tuple[int, int]] = {
    "ambient": (68, 102),
    "lo-fi": (72, 98),
    "lofi": (72, 98),
    "chill": (76, 108),
    "chillwave": (78, 112),
    "downtempo": (74, 108),
    "synthwave": (88, 126),
    "synthpop": (94, 130),
    "electronic": (90, 130),
    "house": (116, 132),
    "techno": (120, 136),
    "pop": (90, 128),
    "jazz": (70, 120),
    "rock": (95, 134),
}
DEFAULT_BPM_BOUNDS: tuple[int, int] = (70, 130)

_PHASE_PROFILES: dict[str, dict[str, Any]] = {
    "Warmup": {
        "moods": ("warm", "calm", "atmospheric", "dreamy"),
        "bpm_step": 4,
        "textures": (
            "warm analog pads, soft pulse, gentle stereo shimmer",
            "airy Rhodes chords, subtle brushed percussion, open space",
            "glowing tape synth layers, unhurried groove, soft sub warmth",
        ),
        "adjectives": ("Amber", "Velvet", "Quiet", "Gentle", "Misty", "Solar", "Soft", "Golden"),
        "nouns": ("Dawn", "Harbor", "Horizon", "Meadow", "Breeze", "Lantern", "Glade", "Wake"),
    },
    "Lift": {
        "moods": ("uplifting", "bright", "hopeful", "grooving"),
        "bpm_step": 6,
        "textures": (
            "rising arpeggiated synths, crisp snare pocket, forward motion",
            "buoyant bassline, shimmering chord stabs, expanding energy",
            "kinetic percussion, bright melodic leads, sunlit atmosphere",
        ),
        "adjectives": ("Rising", "Radiant", "Silver", "Lucid", "Electric", "Vivid", "Clear", "Soaring"),
        "nouns": ("Current", "Signal", "Ascent", "Prism", "Skyline", "Cascade", "Trajectory", "Flight"),
    },
    "Peak": {
        "moods": ("energetic", "euphoric", "driving", "electric"),
        "bpm_step": 6,
        "textures": (
            "driving four-on-the-floor pulse, wide anthemic chorus, punchy bass",
            "high-energy synth hooks, crisp transient snap, lush stereo climax",
            "propulsive rhythm section, soaring lead melody, vibrant dynamics",
        ),
        "adjectives": ("Neon", "Blazing", "Kinetic", "Supernova", "Apex", "Cobalt", "Wild", "Pulse"),
        "nouns": ("Mirage", "Voltage", "Crest", "Beacon", "Comet", "Overdrive", "Rapture", "Zenith"),
    },
    "Afterglow": {
        "moods": ("reflective", "lush", "nostalgic", "warm"),
        "bpm_step": -6,
        "textures": (
            "lush reverberant chords, mellow bass glide, warm tape saturation",
            "dreamy washed guitars, laid-back groove, bittersweet harmonics",
            "golden-hour synth swells, relaxed tempo, spacious echo tails",
        ),
        "adjectives": ("Faded", "Distant", "Crimson", "Hazy", "Glass", "Drifting", "Tender", "Mellow"),
        "nouns": ("Afterglow", "Echo", "Reverie", "Memory", "Shoreline", "Tide", "Twilight", "Ember"),
    },
    "Late Night": {
        "moods": ("nocturnal", "hypnotic", "introspective", "ambient"),
        "bpm_step": -5,
        "textures": (
            "deep nocturnal sub-bass, sparse crystalline keys, midnight reverb",
            "hypnotic minimalist pulse, rainy atmospheric haze, intimate tone",
            "velvet late-night pads, whispered harmonic motion, dark glow",
        ),
        "adjectives": ("Midnight", "Hollow", "Shadow", "Obsidian", "Nocturne", "Lunar", "Deep", "Silent"),
        "nouns": ("Orbit", "Static", "Sanctuary", "Drift", "Corridor", "Starlight", "Dream", "Vesper"),
    },
}

_EXTRA_ADJECTIVES: tuple[str, ...] = (
    "Northern", "Crystal", "Floating", "Satin", "Violet", "Indigo", "Astral", "Solstice",
    "Boreal", "Paper", "Liquid", "Magnetic", "Still", "Restless", "Infinite", "Twilight",
)
_EXTRA_NOUNS: tuple[str, ...] = (
    "Compass", "Frequency", "Wave", "Passage", "Station", "Arc", "Window", "Garden",
    "Silhouette", "Canyon", "Mirror", "Cloud", "Vortex", "Circuit", "Tribute", "Voyage",
)

_STEERING_MOOD_HINTS: tuple[tuple[tuple[str, ...], str, int], ...] = (
    (("upbeat", "dance", "party", "fast", "energetic", "club", "hype", "high energy"), "energetic", 7),
    (("chill", "calm", "relax", "sleep", "slow", "ambient", "meditative", "peaceful"), "calm", -6),
    (("sad", "melancholy", "rain", "rainy", "blue", "nostalgic", "lonely"), "melancholy", -4),
    (("dreamy", "space", "cosmic", "float", "ethereal", "shoegaze"), "dreamy", -4),
    (("dark", "cyber", "industrial", "night", "nocturnal", "neon"), "nocturnal", 4),
    (("warm", "sunny", "happy", "bright", "uplifting", "summer"), "uplifting", 5),
)


@dataclass
class TrackPlan:
    """Complete musical direction for a single upcoming track."""

    track_index: int
    title: str
    prompt: str
    genre: str
    mood: str
    bpm: int
    keyscale: str
    instrumental: bool
    lyrics: str
    vocal_language: str
    arc_phase: str
    steering_note: Optional[str] = None


class StationDirector:
    """
    Plans a coherent, evolving radio broadcast rather than repeating one static prompt.
    """

    def __init__(
        self,
        base_prompt: str = "Ambient electronic with soft pads",
        genre: str = "ambient",
        mood: str = "calm",
        song_mode: str = "instrumental",
        director_rotation: str = "auto",
        rotation: Optional[str] = None,
        vocal_language: str = "en",
        provided_lyrics: Optional[str] = None,
        lyric_theme: Optional[str] = None,
        tracks_per_phase: int = 1,
        initial_bpm: Optional[int] = None,
        initial_key_idx: int = 0,
    ):
        self.base_prompt = base_prompt
        self.genre = genre or "ambient"
        self.base_mood = mood or "calm"
        self.song_mode = song_mode if song_mode in {"instrumental", "lyrical", "mixed"} else "instrumental"
        resolved_rotation = rotation if rotation is not None else director_rotation
        self.director_rotation = (
            resolved_rotation
            if resolved_rotation in {"auto", "lyrical", "instrumental", "mixed"}
            else "auto"
        )
        self.vocal_language = vocal_language or "en"
        self.provided_lyrics = provided_lyrics
        self.lyric_theme = lyric_theme
        self.tracks_per_phase = max(1, int(tracks_per_phase))

        bpm_min, bpm_max = self._get_bpm_bounds(self.genre)
        if initial_bpm is not None:
            self.current_bpm = max(bpm_min, min(bpm_max, int(initial_bpm)))
        else:
            self.current_bpm = int(round(bpm_min + (bpm_max - bpm_min) * 0.35))
        self.current_key_idx = int(initial_key_idx) % len(CIRCLE_OF_FIFTHS)

        self.history: list[dict[str, Any]] = []
        self.steering_queue: deque[str] = deque()

        self._lock = threading.RLock()
        self._track_index = 0
        self._used_titles: set[str] = set()
        self._last_planned: Optional[TrackPlan] = None
        self._last_mood: str = self.base_mood

    @staticmethod
    def _get_bpm_bounds(genre: str) -> tuple[int, int]:
        key = (genre or "").strip().lower()
        if key in GENRE_BPM_BOUNDS:
            return GENRE_BPM_BOUNDS[key]
        for known, bounds in GENRE_BPM_BOUNDS.items():
            if known in key:
                return bounds
        return DEFAULT_BPM_BOUNDS

    @staticmethod
    def _time_of_day(now: Optional[datetime] = None) -> str:
        hour = (now or datetime.now()).hour
        if 5 <= hour < 12:
            return "morning"
        if 12 <= hour < 17:
            return "afternoon"
        if 17 <= hour < 21:
            return "evening"
        return "late night"

    def _arc_phase_for_index(self, track_index: int) -> str:
        phase_idx = ((max(1, track_index) - 1) // self.tracks_per_phase) % len(ARC_PHASES)
        return ARC_PHASES[phase_idx]

    def _effective_rotation_mode(self) -> str:
        if self.director_rotation == "auto":
            return self.song_mode
        return self.director_rotation

    def _decide_instrumental(self, track_index: int, steering_note: Optional[str]) -> bool:
        if steering_note:
            low = steering_note.lower()
            if any(tok in low for tok in ("instrumental only", "no vocals", "without vocals")):
                return True
            if any(tok in low for tok in ("with vocals", "singing", "lyrical", "with lyrics")):
                return False

        mode = self._effective_rotation_mode()
        if mode == "instrumental":
            return True
        if mode == "lyrical":
            return False
        # mixed: 2 lyrical : 1 instrumental rotation
        return (track_index % 3) == 0

    def _next_bpm(self, track_index: int, phase: str, steering_note: Optional[str]) -> int:
        bpm_min, bpm_max = self._get_bpm_bounds(self.genre)
        if track_index == 1 and not steering_note:
            self.current_bpm = max(bpm_min, min(bpm_max, self.current_bpm))
            return self.current_bpm

        step = int(_PHASE_PROFILES[phase]["bpm_step"])
        if steering_note:
            low = steering_note.lower()
            for keywords, _, bias in _STEERING_MOOD_HINTS:
                if any(kw in low for kw in keywords):
                    step = bias
                    break

        # Keep step magnitude within smooth +-4..8 BPM
        if step >= 0:
            step = max(4, min(8, step))
        else:
            step = -max(4, min(8, abs(step)))

        candidate = self.current_bpm + step
        if candidate > bpm_max:
            candidate = max(bpm_min, self.current_bpm - abs(step)) if self.current_bpm >= bpm_max else bpm_max
        elif candidate < bpm_min:
            candidate = min(bpm_max, self.current_bpm + abs(step)) if self.current_bpm <= bpm_min else bpm_min

        self.current_bpm = int(max(bpm_min, min(bpm_max, candidate)))
        return self.current_bpm

    def _next_key(self, track_index: int) -> str:
        if track_index == 1:
            return CIRCLE_OF_FIFTHS[self.current_key_idx]
        self.current_key_idx = (self.current_key_idx + 1) % len(CIRCLE_OF_FIFTHS)
        return CIRCLE_OF_FIFTHS[self.current_key_idx]

    def _pick_mood(self, track_index: int, phase: str, steering_note: Optional[str]) -> str:
        if steering_note:
            low = steering_note.lower()
            for keywords, hinted_mood, _ in _STEERING_MOOD_HINTS:
                if any(kw in low for kw in keywords):
                    return hinted_mood

        if track_index == 1 and self.base_mood:
            return self.base_mood

        moods = _PHASE_PROFILES[phase]["moods"]
        cycle = (track_index - 1) // len(ARC_PHASES)
        return str(moods[cycle % len(moods)])

    def _generate_unique_title(
        self,
        track_index: int,
        phase: str,
        mood: str,
        prompt: str,
        steering_note: Optional[str],
    ) -> str:
        profile = _PHASE_PROFILES[phase]
        adjs = tuple(profile["adjectives"]) + _EXTRA_ADJECTIVES
        nouns = tuple(profile["nouns"]) + _EXTRA_NOUNS

        seed_src = f"{track_index}|{phase}|{mood}|{self.genre}|{steering_note or ''}|{self.base_prompt}"
        digest = hashlib.sha256(seed_src.encode("utf-8")).digest()
        start_a = int.from_bytes(digest[:2], "big") % len(adjs)
        start_n = int.from_bytes(digest[2:4], "big") % len(nouns)

        total_pairs = len(adjs) * len(nouns)
        for offset in range(total_pairs):
            a_idx = (start_a + offset) % len(adjs)
            n_idx = (start_n + (offset // len(adjs)) + offset) % len(nouns)
            candidate = f"{adjs[a_idx]} {nouns[n_idx]}"
            if candidate in self._used_titles:
                continue
            if prompt and candidate == prompt[:50]:
                continue
            self._used_titles.add(candidate)
            return candidate

        # Fallback if all pairs are somehow exhausted in very long sessions
        idx = len(self._used_titles) + 1
        candidate = f"{adjs[start_a]} {nouns[start_n]} {idx}"
        self._used_titles.add(candidate)
        return candidate

    def _build_prompt(
        self,
        track_index: int,
        phase: str,
        mood: str,
        bpm: int,
        keyscale: str,
        instrumental: bool,
        steering_note: Optional[str],
    ) -> str:
        textures = _PHASE_PROFILES[phase]["textures"]
        texture = textures[(track_index - 1) % len(textures)]
        vocal_hint = (
            "purely instrumental arrangement, no vocals"
            if instrumental
            else f"clear expressive lead vocals in {self.vocal_language}"
        )
        parts = [
            self.base_prompt.strip().rstrip("."),
            f"{phase.lower()} {self.genre} vibe, {mood} mood",
            texture,
            vocal_hint,
            f"{bpm} BPM in {keyscale}",
        ]
        if steering_note:
            cleaned = re.sub(r"\s+", " ", steering_note).strip()
            parts.append(f"featuring listener request: {cleaned}")
        return ", ".join(p for p in parts if p)

    def submit_listener_request(self, text: str) -> Optional[str]:
        """Enqueue a live listener vibe-shift / steering request."""
        cleaned = (text or "").strip()
        if not cleaned:
            return None
        with self._lock:
            self.steering_queue.append(cleaned)
        return cleaned

    def next_plan(self) -> TrackPlan:
        """Produce the next TrackPlan in the evolving show arc."""
        with self._lock:
            self._track_index += 1
            idx = self._track_index
            steering_note = self.steering_queue.popleft() if self.steering_queue else None

            phase = self._arc_phase_for_index(idx)
            mood = self._pick_mood(idx, phase, steering_note)
            bpm = self._next_bpm(idx, phase, steering_note)
            keyscale = self._next_key(idx)
            instrumental = self._decide_instrumental(idx, steering_note)
            prompt = self._build_prompt(
                track_index=idx,
                phase=phase,
                mood=mood,
                bpm=bpm,
                keyscale=keyscale,
                instrumental=instrumental,
                steering_note=steering_note,
            )
            title = self._generate_unique_title(idx, phase, mood, prompt, steering_note)

            lyric_plan = resolve_lyrics(
                song_mode="instrumental" if instrumental else "lyrical",
                provided_lyrics=self.provided_lyrics,
                prompt=prompt,
                genre=self.genre,
                mood=mood,
                vocal_language=self.vocal_language,
                track_index=idx,
                lyric_theme=steering_note or self.lyric_theme,
                arc_phase=phase,
                steering_note=steering_note,
            )

            plan = TrackPlan(
                track_index=idx,
                title=title,
                prompt=prompt,
                genre=self.genre,
                mood=mood,
                bpm=bpm,
                keyscale=keyscale,
                instrumental=lyric_plan.instrumental,
                lyrics=lyric_plan.lyrics,
                vocal_language=lyric_plan.vocal_language,
                arc_phase=phase,
                steering_note=steering_note,
            )
            self._last_planned = plan
            self._last_mood = mood
            return plan

    def plan_next_track(self) -> TrackPlan:
        """Alias for next_plan() returning the next TrackPlan in the show arc."""
        return self.next_plan()

    def plan_track(self) -> TrackPlan:
        """Alias for next_plan() returning the next TrackPlan in the show arc."""
        return self.next_plan()

    def record_played(self, plan_or_track: TrackPlan | dict[str, Any] | Any) -> None:
        """Record a played/committed track into bounded station history."""
        if plan_or_track is None:
            return
        if isinstance(plan_or_track, dict):
            entry = dict(plan_or_track)
        else:
            entry = {
                "track_index": getattr(plan_or_track, "track_index", len(self.history) + 1),
                "title": getattr(plan_or_track, "title", "Untitled"),
                "mood": getattr(plan_or_track, "mood", None),
                "genre": getattr(plan_or_track, "genre", self.genre),
                "bpm": getattr(plan_or_track, "bpm", None),
                "keyscale": getattr(plan_or_track, "keyscale", None),
                "arc_phase": getattr(plan_or_track, "arc_phase", None),
                "instrumental": getattr(plan_or_track, "instrumental", True),
                "steering_note": getattr(plan_or_track, "steering_note", None),
            }

        with self._lock:
            title = entry.get("title")
            if title:
                self._used_titles.add(str(title))
            if self.history and self.history[-1].get("title") == title and self.history[-1].get("track_index") == entry.get("track_index"):
                return
            self.history.append(entry)
            if len(self.history) > 500:
                self.history = self.history[-500:]

    def peek_next_context(self) -> dict[str, Any]:
        """Inspect upcoming arc/steering context without mutating director state."""
        with self._lock:
            next_idx = self._track_index + 1
            next_phase = self._arc_phase_for_index(next_idx)
            pending_steer = self.steering_queue[0] if self.steering_queue else None
            upcoming_mood = self._pick_mood(next_idx, next_phase, pending_steer)
            return {
                "time_of_day": self._time_of_day(),
                "next_track_index": next_idx,
                "arc_phase": next_phase,
                "upcoming_mood": upcoming_mood,
                "pending_steering": list(self.steering_queue),
                "recent_titles": [h.get("title") for h in self.history[-5:] if h.get("title")],
                "last_planned_title": self._last_planned.title if self._last_planned else None,
            }

    def build_dj_context(
        self,
        current_track: Optional[Any],
        next_plan: Optional[Any],
        listener_context: Optional[str] = None,
    ) -> dict[str, Any]:
        """Build rich context dict for DJInterstitial script generation."""
        with self._lock:
            def _get(obj: Any, attr: str, default: Any = None) -> Any:
                if obj is None:
                    return default
                if isinstance(obj, dict):
                    return obj.get(attr, default)
                return getattr(obj, attr, default)

            cur_title = _get(current_track, "title")
            cur_mood = _get(current_track, "mood") or (
                self.history[-1].get("mood") if self.history else self.base_mood
            )

            upcoming_title = _get(next_plan, "title")
            upcoming_mood = _get(next_plan, "mood")
            upcoming_bpm = _get(next_plan, "bpm")
            upcoming_key = _get(next_plan, "keyscale")
            arc_phase = _get(next_plan, "arc_phase") or self._arc_phase_for_index(max(1, self._track_index))
            plan_steer = _get(next_plan, "steering_note")

            recent_titles = [h.get("title") for h in self.history[-5:] if h.get("title")]
            if cur_title and cur_title not in recent_titles:
                recent_titles = (recent_titles + [cur_title])[-5:]

            if cur_mood and upcoming_mood and str(cur_mood).lower() != str(upcoming_mood).lower():
                vibe_shift = f"{cur_mood} -> {upcoming_mood} ({arc_phase})"
            elif upcoming_mood:
                vibe_shift = f"{upcoming_mood} ({arc_phase})"
            else:
                vibe_shift = arc_phase

            effective_listener = (listener_context or plan_steer or "").strip() or None

            return {
                "time_of_day": self._time_of_day(),
                "arc_phase": arc_phase,
                "vibe_shift": vibe_shift,
                "recent_titles": recent_titles,
                "upcoming_title": upcoming_title,
                "upcoming_mood": upcoming_mood,
                "upcoming_bpm": upcoming_bpm,
                "upcoming_key": upcoming_key,
                "listener_context": effective_listener,
            }
