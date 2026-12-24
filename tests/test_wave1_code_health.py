"""Targeted unit tests for Wave 1 Code Health refactors (B1, B4, B5)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from vibewhl.assembly.session import Session
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.export import (
    ExportFormat,
    ExportMetadata,
    export_buffer,
    read_audio_metadata,
)
from vibewhl.core.midi_io import import_midi
from vibewhl.core.pattern import Pattern
from vibewhl.core.playlist import AudioClip, Playlist
from vibewhl.core.timeline import CCEvent, NoteEvent, PitchBendEvent, Timeline


def _tone(duration_s: float = 4.0) -> AudioBuffer:
    n = round(duration_s * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    sig = (0.25 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    return AudioBuffer(np.vstack([sig, sig]))


# ------------------------------------------------------------------ B1: Reversed AudioClip slicing


@pytest.mark.parametrize(
    "mode",
    ["beat_warp_markers", "follow_tempo", "warp_markers", "tempo_sync"],
)
def test_b1_reversed_audio_clip_slicing_across_warp_modes(mode: str) -> None:
    tl = Timeline(bpm=120.0)  # 0.5 s/beat -> 8 beats = 4.0 s
    buf = _tone(4.0)

    kwargs: dict[str, object] = {
        "source": buf,
        "start_beat": 0.0,
        "reverse": True,
    }
    if mode == "beat_warp_markers":
        kwargs["beat_warp_markers"] = [
            (0.0, 0.0),
            (4.0, 8.0),
        ]
    elif mode == "follow_tempo":
        kwargs["follow_tempo"] = True
        kwargs["source_bpm"] = 120.0
    elif mode == "warp_markers":
        kwargs["warp_markers"] = [
            (0.0, 0.0),
            (4.0, 4.0),
        ]
    elif mode == "tempo_sync":
        kwargs["tempo_sync"] = True
        kwargs["source_bpm"] = 120.0

    pl = Playlist()
    pl.add_clip("audio", AudioClip(**kwargs))  # type: ignore[arg-type]

    # Slice the middle half [2.0, 6.0] beats -> length 4 beats (2.0 s)
    sliced = pl.slice_range(2.0, 6.0, timeline=tl)
    clips = sliced.clips_for("audio")
    assert len(clips) == 1
    clip = clips[0]
    assert isinstance(clip, AudioClip)
    assert clip.start_beat == pytest.approx(0.0)
    if mode == "beat_warp_markers":
        assert clip.reverse is True
        assert clip.beat_warp_markers is not None
        assert clip.beat_warp_markers[0][1] == pytest.approx(0.0)
        assert clip.beat_warp_markers[-1][1] == pytest.approx(4.0)
    elif mode == "warp_markers":
        # warp_markers slices bake the warped+reversed audio into a 2.0 s AudioBuffer
        assert clip.reverse is False
        assert clip.warp_markers is None
        assert isinstance(clip.source, AudioBuffer)
        assert clip.source.duration_seconds == pytest.approx(2.0, abs=0.05)
    else:
        assert clip.reverse is True
        assert clip.trim_start_sec == pytest.approx(1.0, abs=1e-4)
        assert clip.trim_end_sec == pytest.approx(3.0, abs=1e-4)


# ------------------------------------------------------------------ B4: MIDI export clipping & cache isolation


def test_b4_midi_export_controller_clipping_key_markers_and_cache_isolation(
    tmp_path: Path,
) -> None:
    sess = Session(bpm=120.0, bars=2.0, title="b4_midi")  # total_beats = 8.0
    sess.playlist.add_key_marker(0.0, "C", "major")
    sess.playlist.add_key_marker(4.0, "G", "major")
    # Key markers at/after total_beats must be skipped
    sess.playlist.add_key_marker(8.0, "D", "minor")
    sess.playlist.add_key_marker(12.0, "F", "major")

    notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=100)]
    cc_events = [
        CCEvent(controller=1, value=64, beat=2.0),
        CCEvent(controller=1, value=127, beat=10.0),  # beyond total_beats=8.0
    ]
    pb_events = [
        PitchBendEvent(semitones=1.0, beat=3.0),
        PitchBendEvent(semitones=2.0, beat=9.5),  # beyond total_beats=8.0
    ]
    pat = Pattern(notes=notes, cc_events=cc_events, pitch_bends=pb_events)
    sess.add_track("synth", pattern=pat)
    track = sess.tracks["synth"]

    # Verify cache isolation between clip_controllers=False and True
    _, cc_unclipped, pb_unclipped = sess._resolve_track_midi_events(
        track, sess.timeline, clip_controllers=False
    )
    _, cc_clipped, pb_clipped = sess._resolve_track_midi_events(
        track, sess.timeline, clip_controllers=True
    )
    assert len(cc_unclipped) == 2
    assert len(pb_unclipped) == 2
    assert len(cc_clipped) == 1
    assert len(pb_clipped) == 1
    assert cc_clipped[0].beat == pytest.approx(2.0)
    assert pb_clipped[0].beat == pytest.approx(3.0)

    # Verify MIDI export skips out-of-range controllers and key markers >= total_beats
    mid_path = tmp_path / "b4.mid"
    sess.export_midi(mid_path)
    parsed = import_midi(mid_path)
    assert len(parsed.key_signatures) == 2
    cc_flat = [e for evs in parsed.cc_events.values() for e in evs]
    pb_flat = [e for evs in parsed.pitch_bends.values() for e in evs]
    assert len(cc_flat) == 1
    assert len(pb_flat) == 1
    assert all(e.beat < 8.0 for e in cc_flat)
    assert all(e.beat < 8.0 for e in pb_flat)


# ------------------------------------------------------------------ B5: Tag reading fallbacks & no read_bytes()


def test_b5_read_audio_metadata_extensionless_aifc_vorbis_and_no_read_bytes(
    tmp_path: Path,
) -> None:
    buf = _tone(0.25)
    meta = ExportMetadata(title="B5 Title", artist="B5 Artist", album="B5 Album")

    # 1. Extensionless FLAC file detected via magic bytes + unmapped custom Vorbis comment
    flac_path = tmp_path / "track.flac"
    export_buffer(buf, flac_path, format=ExportFormat.FLAC, metadata=meta)
    import mutagen.flac

    mf = mutagen.flac.FLAC(str(flac_path))
    mf["custom_tag"] = ["custom_val"]
    mf.save()

    extensionless = tmp_path / "track_no_ext"
    extensionless.write_bytes(flac_path.read_bytes())

    # 2. .aifc alias for AIFF
    aiff_path = tmp_path / "track.aiff"
    export_buffer(buf, aiff_path, format=ExportFormat.AIFF, metadata=meta)
    aifc_path = tmp_path / "track.aifc"
    aifc_path.write_bytes(aiff_path.read_bytes())

    with patch.object(
        Path,
        "read_bytes",
        side_effect=AssertionError("read_bytes must not be called"),
    ):
        flac_tags = read_audio_metadata(extensionless)
        aifc_tags = read_audio_metadata(aifc_path)

    assert flac_tags["title"] == "B5 Title"
    assert flac_tags["artist"] == "B5 Artist"
    assert flac_tags["custom_tag"] == "custom_val"
    assert "metadata_block_picture" not in flac_tags
    assert aifc_tags["title"] == "B5 Title"
    assert aifc_tags["artist"] == "B5 Artist"
