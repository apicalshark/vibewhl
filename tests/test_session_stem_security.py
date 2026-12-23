"""Regression tests for track stem filename sanitization and path containment."""

from __future__ import annotations

from pathlib import Path

import mido
import pytest

from vibewhl.core.buffer import AudioBuffer
from vibewhl.core.midi_io import import_midi
from vibewhl.core.session import (
    Session,
    _resolve_contained_stem_path,
    _safe_stem_filename_map,
)


def test_midi_track_name_traversal_confined_to_stems_dir(tmp_path: Path) -> None:
    """MIDI track_name with ../ traversal must never write outside out_dir."""
    run_dir = tmp_path / "run"
    out_dir = run_dir / "nested" / "out"
    midi_path = run_dir / "malicious.mid"
    run_dir.mkdir(parents=True)

    mid = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    track.append(mido.MetaMessage("track_name", name="../../../outside_marker", time=0))
    track.append(mido.Message("note_on", note=60, velocity=100, time=0))
    track.append(mido.Message("note_off", note=60, velocity=0, time=240))
    mid.tracks.append(track)
    mid.save(midi_path)

    midi_data = import_midi(midi_path)
    session = Session(bpm=120.0, bars=0.25)
    for track_name in midi_data.tracks:
        session.add_track(track_name, AudioBuffer.silence(session.total_samples))

    bundle = session.render(out_dir)

    assert not (run_dir / "outside_marker.wav").exists()
    assert not list(run_dir.glob("*.wav"))
    assert "../../../outside_marker" in bundle.stems
    expected_name = f"stem-{b'../../../outside_marker'.hex()}.wav"
    assert sorted(p.name for p in bundle.stems_dir.iterdir()) == [expected_name]


def test_track_stem_filenames_prevent_escape_and_collisions(tmp_path: Path) -> None:
    """Absolute paths, slashes, dot names, empty names, and collisions stay inside stems_dir."""
    out_dir = tmp_path / "render_out"
    abs_target = str(tmp_path / "abs_escape")
    hex_ab = b"a/b".hex()

    track_names = [
        "../../../escape",
        abs_target,
        "a/b",
        r"dir\leaf",
        f"stem-{hex_ab}",
        "Lead",
        "lead",
        ".",
        "..",
        "",
        "tone",
        "bass_01",
        "synth-pad",
    ]

    session = Session(bpm=120.0, bars=0.25)
    for name in track_names:
        session.add_track(name, AudioBuffer.silence(session.total_samples))

    bundle = session.render(out_dir)

    # No files leaked outside out_dir
    assert not (tmp_path / "abs_escape.wav").exists()
    assert not (tmp_path / "escape.wav").exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["render_out"]

    # In-memory RenderBundle.stems keys remain exact original track names
    assert set(bundle.stems.keys()) == set(track_names)

    # Every track produced a distinct WAV directly inside out_dir / "stems"
    stem_files = list(bundle.stems_dir.rglob("*"))
    assert all(p.is_file() and p.parent == bundle.stems_dir for p in stem_files)
    stem_names = {p.name for p in stem_files}
    assert len(stem_names) == len(track_names)

    # Normal track names keep readable <name>.wav filenames
    assert "tone.wav" in stem_names
    assert "bass_01.wav" in stem_names
    assert "synth-pad.wav" in stem_names

    # Case-insensitive collisions and literal stem- prefix are hex-encoded distinctly
    assert "Lead.wav" not in stem_names
    assert "lead.wav" not in stem_names
    assert f"stem-{b'Lead'.hex()}.wav" in stem_names
    assert f"stem-{b'lead'.hex()}.wav" in stem_names
    assert f"stem-{hex_ab}.wav" in stem_names
    assert f"stem-{f'stem-{hex_ab}'.encode().hex()}.wav" in stem_names


def test_resolve_contained_stem_path_rejects_escapes(tmp_path: Path) -> None:
    """Containment helper rejects traversal, absolute paths, and base directory itself."""
    base = tmp_path / "stems"
    base.mkdir()

    ok = _resolve_contained_stem_path(base, "kick.wav")
    assert ok == (base / "kick.wav").resolve()

    for bad in ("../escape.wav", str(tmp_path / "escape.wav"), ".", ".."):
        with pytest.raises(ValueError, match="escapes staging directory"):
            _resolve_contained_stem_path(base, bad)

    with pytest.raises(ValueError, match="Invalid stem fallback_prefix"):
        _safe_stem_filename_map(["kick"], "../bad-")
