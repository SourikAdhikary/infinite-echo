"""
Lightweight lyric planning for Infinite Echo.

This module intentionally avoids model calls. It gives lyrical mode a usable
local fallback, while leaving room for a stronger station director later.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass


INSTRUMENTAL_MARKERS = {"", "[instrumental]", "[inst]", "instrumental"}


@dataclass(frozen=True)
class LyricsPlan:
    """Resolved lyric intent for one generated track."""

    lyrics: str
    instrumental: bool
    vocal_language: str
    source: str


def is_instrumental_lyrics(lyrics: str | None) -> bool:
    """Return True when lyrics explicitly request instrumental output."""
    return (lyrics or "").strip().lower() in INSTRUMENTAL_MARKERS


def resolve_lyrics(
    *,
    song_mode: str,
    provided_lyrics: str | None,
    prompt: str,
    genre: str,
    mood: str,
    vocal_language: str,
    track_index: int,
    lyric_theme: str | None = None,
    arc_phase: str | None = None,
    steering_note: str | None = None,
) -> LyricsPlan:
    """Resolve CLI/user lyric options into ACE-Step-ready fields."""
    if song_mode == "instrumental":
        return LyricsPlan(
            lyrics="[Instrumental]",
            instrumental=True,
            vocal_language="unknown",
            source="instrumental",
        )

    if provided_lyrics and not is_instrumental_lyrics(provided_lyrics):
        return LyricsPlan(
            lyrics=provided_lyrics.strip(),
            instrumental=False,
            vocal_language=vocal_language or "en",
            source="manual",
        )

    return LyricsPlan(
        lyrics=generate_template_lyrics(
            prompt=prompt,
            genre=genre,
            mood=mood,
            track_index=track_index,
            theme=lyric_theme,
            arc_phase=arc_phase,
            steering_note=steering_note,
        ),
        instrumental=False,
        vocal_language=vocal_language or "en",
        source="template",
    )


def generate_template_lyrics(
    *,
    prompt: str,
    genre: str,
    mood: str,
    track_index: int,
    theme: str | None = None,
    arc_phase: str | None = None,
    steering_note: str | None = None,
) -> str:
    """
    Generate compact pop-style lyrics with structure tags.

    ACE-Step responds better to clear lyric sections than one loose paragraph.
    The lines are deliberately simple because the goal is singability, not
    literary density.
    """
    seed_parts = [prompt, genre, mood, theme or "", str(track_index)]
    if arc_phase:
        seed_parts.append(arc_phase)
    if steering_note:
        seed_parts.append(steering_note)
    seed_text = "|".join(seed_parts)
    seed = int(hashlib.sha256(seed_text.encode("utf-8")).hexdigest()[:8], 16)

    images = [
        ("city lights", "afterglow", "midnight"),
        ("open skies", "undertow", "horizon"),
        ("silver rain", "radio waves", "morning"),
        ("empty streets", "neon air", "distance"),
        ("soft machines", "static dreams", "starlight"),
        ("amber glass", "evening tide", "daybreak"),
        ("quiet roofs", "copper wires", "twilight"),
        ("velvet clouds", "harbor bells", "moonlight"),
    ]
    verbs = [
        ("keep on moving", "find our way"),
        ("fall together", "rise again"),
        ("drift in silence", "come alive"),
        ("hold the feeling", "let it stay"),
        ("chase the echo", "turn the page"),
        ("follow signals", "glow tonight"),
    ]

    image = images[seed % len(images)]
    verb = verbs[(seed // len(images)) % len(verbs)]
    theme_text = (steering_note or theme or mood or genre or "tonight").strip()

    bridge_lines: list[str] = []
    if arc_phase or steering_note:
        cue = (steering_note or arc_phase or "").strip()
        bridge_lines = [
            "",
            "[Bridge]",
            f"Carry {cue.lower()} across the open air",
            f"Every frequency says we are still right here",
        ]

    return "\n".join(
        [
            "[Verse 1]",
            f"We walk through {image[0]} with {theme_text} on our mind",
            "Every little shadow leaves a signal behind",
            f"In the {image[1]} we are learning to stay",
            f"Let the {genre or 'music'} carry what we cannot say",
            "",
            "[Chorus]",
            f"We {verb[0]} through the {image[2]}",
            f"We {verb[1]} where the echoes play",
            "If the night keeps calling our name",
            "We will turn the dark into flame",
            "",
            "[Verse 2]",
            "Something in the rhythm makes the moment feel new",
            "Every quiet heartbeat finds a path back to you",
            f"With a {mood or 'restless'} light and a sky turning blue",
            "We are more than the silence we knew",
            *bridge_lines,
            "",
            "[Chorus]",
            f"We {verb[0]} through the {image[2]}",
            f"We {verb[1]} where the echoes play",
            "If the night keeps calling our name",
            "We will turn the dark into flame",
        ]
    )
