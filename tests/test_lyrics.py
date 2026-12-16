from pipeline.lyrics import generate_template_lyrics, is_instrumental_lyrics, resolve_lyrics


def test_instrumental_mode_forces_instrumental_marker():
    plan = resolve_lyrics(
        song_mode="instrumental",
        provided_lyrics="real lyrics should be ignored",
        prompt="dream pop",
        genre="pop",
        mood="bright",
        vocal_language="en",
        track_index=1,
    )

    assert plan.instrumental is True
    assert plan.lyrics == "[Instrumental]"
    assert plan.vocal_language == "unknown"


def test_lyrical_mode_uses_manual_lyrics():
    lyrics = "[Verse 1]\nThe room is full of light"
    plan = resolve_lyrics(
        song_mode="lyrical",
        provided_lyrics=lyrics,
        prompt="dream pop",
        genre="pop",
        mood="bright",
        vocal_language="en",
        track_index=1,
    )

    assert plan.instrumental is False
    assert plan.lyrics == lyrics
    assert plan.source == "manual"


def test_lyrical_mode_generates_structured_fallback():
    plan = resolve_lyrics(
        song_mode="lyrical",
        provided_lyrics=None,
        prompt="late night synthpop",
        genre="synthpop",
        mood="melancholy",
        vocal_language="en",
        track_index=3,
        lyric_theme="after hours",
    )

    assert plan.instrumental is False
    assert plan.source == "template"
    assert "[Verse 1]" in plan.lyrics
    assert "[Chorus]" in plan.lyrics
    assert "after hours" in plan.lyrics


def test_template_lyrics_are_stable_for_same_inputs():
    first = generate_template_lyrics(
        prompt="late night synthpop",
        genre="synthpop",
        mood="melancholy",
        track_index=3,
        theme="after hours",
    )
    second = generate_template_lyrics(
        prompt="late night synthpop",
        genre="synthpop",
        mood="melancholy",
        track_index=3,
        theme="after hours",
    )

    assert first == second


def test_instrumental_markers():
    assert is_instrumental_lyrics("[Instrumental]")
    assert is_instrumental_lyrics("[inst]")
    assert not is_instrumental_lyrics("[Verse]\nhello")
