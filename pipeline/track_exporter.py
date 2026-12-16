"""
track_exporter.py
Export generated tracks to 48kHz stereo WAV or 192kbps MP3 with ID3 metadata & lyrics.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Optional

import numpy as np
import soundfile as sf
from mutagen.id3 import ID3, ID3NoHeaderError, TALB, TBPM, TCON, TIT2, TKEY, TPE1, USLT
from mutagen.wave import WAVE

sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline.broadcast import CHANNELS, DTYPE, SAMPLE_RATE
from pipeline.scheduler import Track

_ISO_639_2_MAP: dict[str, str] = {
    "en": "eng",
    "eng": "eng",
    "zh": "zho",
    "ja": "jpn",
    "ko": "kor",
    "es": "spa",
    "fr": "fra",
    "de": "deu",
    "it": "ita",
    "pt": "por",
    "ru": "rus",
    "unknown": "eng",
}


def sanitize_track_filename(title: Optional[str], track_id: Optional[str], fmt: str) -> str:
    """Build a safe filesystem filename from track title, track_id, and format."""
    raw_title = (title or "track").strip()
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_title).strip("._")
    if not slug:
        slug = "track"
    slug = slug[:80].strip("._") or "track"

    safe_id = re.sub(r"[^A-Za-z0-9_-]+", "", (track_id or "").strip()) or "0000"
    return f"{slug}_{safe_id}.{fmt}"


def _resolve_uslt_lang(vocal_language: Optional[str]) -> str:
    code = (vocal_language or "eng").strip().lower()
    if code in _ISO_639_2_MAP:
        return _ISO_639_2_MAP[code]
    if len(code) == 3 and code.isalpha():
        return code
    return "eng"


def _format_genre_mood(track: Track) -> str:
    genre = (track.genre or "").strip()
    mood = (track.mood or "").strip()
    if genre and mood:
        return f"{genre} / {mood}"
    return genre or mood or "AI Radio"


def _populate_id3_tags(tags: ID3, track: Track) -> None:
    tags.add(TIT2(encoding=3, text=track.title or "Untitled"))
    tags.add(TPE1(encoding=3, text="Infinite Echo AI"))
    tags.add(TALB(encoding=3, text=f"Infinite Echo ({track.arc_phase or 'Live'})"))
    tags.add(TCON(encoding=3, text=_format_genre_mood(track)))
    if track.bpm is not None and int(track.bpm) > 0:
        tags.add(TBPM(encoding=3, text=str(int(track.bpm))))
    if track.keyscale:
        tags.add(TKEY(encoding=3, text=str(track.keyscale)))
    if track.lyrics is not None and str(track.lyrics).strip():
        tags.add(
            USLT(
                encoding=3,
                lang=_resolve_uslt_lang(getattr(track, "vocal_language", None)),
                desc="Lyrics",
                text=str(track.lyrics),
            )
        )


def _prepare_stereo_pcm_array(audio_samples: Optional[np.ndarray]) -> np.ndarray:
    if audio_samples is None:
        return np.zeros((1, CHANNELS), dtype=DTYPE)
    arr = np.asarray(audio_samples, dtype=DTYPE).ravel()
    rem = len(arr) % CHANNELS
    if rem != 0:
        arr = arr[: len(arr) - rem]
    if len(arr) == 0:
        return np.zeros((1, CHANNELS), dtype=DTYPE)
    clipped = np.clip(arr, -1.0, 1.0).astype(DTYPE)
    return clipped.reshape(-1, CHANNELS)


def _tag_wav(path: Path, track: Track) -> None:
    wave_file = WAVE(str(path))
    if wave_file.tags is None:
        wave_file.add_tags()
    assert wave_file.tags is not None
    _populate_id3_tags(wave_file.tags, track)
    wave_file.save()


def _tag_mp3(path: Path, track: Track) -> None:
    try:
        tags = ID3(str(path))
    except ID3NoHeaderError:
        tags = ID3()
    _populate_id3_tags(tags, track)
    tags.save(str(path))


def save_track(track: Track, output_dir: Path, fmt: str = "mp3") -> Path:
    """
    Export a Track to 48kHz stereo WAV or 192kbps MP3 with ID3 tags & lyrics.
    """
    if track is None:
        raise ValueError("Cannot save None track")

    normalized_fmt = (fmt or "mp3").strip().lower()
    if normalized_fmt not in {"mp3", "wav"}:
        raise ValueError(f"Unsupported export format '{fmt}'; expected 'mp3' or 'wav'")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved_dir = out_dir.resolve()

    filename = sanitize_track_filename(track.title, getattr(track, "track_id", None), normalized_fmt)
    target_path = (resolved_dir / filename).resolve()
    if target_path.parent != resolved_dir:
        raise ValueError("Unsafe export path detected")

    stereo_audio = _prepare_stereo_pcm_array(track.audio_samples)

    if normalized_fmt == "wav":
        sf.write(str(target_path), stereo_audio, SAMPLE_RATE, subtype="PCM_16", format="WAV")
        _tag_wav(target_path, track)
        return target_path

    # MP3 export: write temporary 48kHz PCM_16 WAV then encode via ffmpeg (or lame fallback)
    tmp_wav_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            suffix=".wav",
            prefix="ie_export_",
            dir=str(resolved_dir),
            delete=False,
        ) as tmp:
            tmp_wav_path = Path(tmp.name)

        sf.write(str(tmp_wav_path), stereo_audio, SAMPLE_RATE, subtype="PCM_16", format="WAV")

        ffmpeg_bin = shutil.which("ffmpeg")
        lame_bin = shutil.which("lame")
        if ffmpeg_bin:
            cmd = [
                ffmpeg_bin,
                "-y",
                "-i",
                str(tmp_wav_path),
                "-codec:a",
                "libmp3lame",
                "-b:a",
                "192k",
                str(target_path),
            ]
        elif lame_bin:
            cmd = [
                lame_bin,
                "-b",
                "192",
                str(tmp_wav_path),
                str(target_path),
            ]
        else:
            raise RuntimeError("Neither ffmpeg nor lame binary is installed for MP3 export")

        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"MP3 encoding failed (code={proc.returncode}): {proc.stderr.strip()}"
            )

        _tag_mp3(target_path, track)
        return target_path
    finally:
        if tmp_wav_path is not None and tmp_wav_path.exists():
            try:
                os.unlink(tmp_wav_path)
            except OSError:
                pass
