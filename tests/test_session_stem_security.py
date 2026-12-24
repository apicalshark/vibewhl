"""Regression tests for track stem filename sanitization and path containment."""

from __future__ import annotations

from pathlib import Path

import mido
import pytest

from vibewhl.assembly.session import (
    Session,
    _resolve_contained_stem_path,
    _safe_stem_filename_map,
)
from vibewhl.core.buffer import AudioBuffer
from vibewhl.core.midi_io import import_midi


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


def test_session_clone_preserves_monitor_state() -> None:
    """Session.clone() preserves control-room, reference track, and mute overrides."""
    ref_buf = AudioBuffer.silence(1024)
    session = Session(bpm=120.0)
    session.set_control_room(dim_db=-12.0, mono=True, enabled=True)
    session.set_reference(ref_buf, name="ref_a")
    session._mute_overrides = {"lead": True}

    cloned = session.clone()
    assert cloned._control_room is not session._control_room
    assert cloned._control_room is not None
    assert cloned._control_room.enabled is True
    assert cloned._control_room.dim_db == pytest.approx(-12.0)
    assert cloned._control_room.mono is True
    assert cloned._reference_name == "ref_a"
    assert cloned._reference_audio is not None
    assert cloned._reference_audio is not session._reference_audio
    assert cloned._reference_audio.num_samples == ref_buf.num_samples
    assert cloned._mute_overrides == {"lead": True}
    assert cloned._mute_overrides is not session._mute_overrides


def test_dawproject_archive_rejects_symlink_entries(tmp_path: Path) -> None:
    """Consolidated archive security rejects ZIP symlink members in .dawproject files."""
    import stat
    import zipfile

    from vibewhl.assembly.dawproject import import_dawproject

    archive = tmp_path / "symlink.dawproject"
    with zipfile.ZipFile(archive, "w") as zf:
        info = zipfile.ZipInfo("project.xml")
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(info, "/etc/passwd")

    with pytest.raises(ValueError, match="(?i)symlink"):
        import_dawproject(archive)


def test_drum_transient_analysis_defaults_to_48khz_and_replace_drums_resamples() -> (
    None
):
    """DrumTransientAnalysis defaults to 48 kHz and replace_drums resamples mismatched sample rates."""
    import numpy as np

    from vibewhl.assembly.drum_replace import _to_stereo_array, replace_drums
    from vibewhl.core.buffer import SAMPLE_RATE
    from vibewhl.core.stems import DrumTransientAnalysis

    analysis = DrumTransientAnalysis()
    assert analysis.sample_rate == SAMPLE_RATE == 48000

    # Build a 48 kHz drum loop with a clear kick transient
    n_48k = SAMPLE_RATE
    drum_data = np.zeros((2, n_48k), dtype=np.float32)
    t_hit = np.arange(4800, dtype=np.float32) / float(SAMPLE_RATE)
    hit_wave = (
        0.9 * np.sin(2.0 * np.pi * 65.0 * t_hit) * np.exp(-t_hit * 25.0)
    ).astype(np.float32)
    drum_data[:, 4800:9600] = hit_wave
    drum_buf = AudioBuffer(drum_data, SAMPLE_RATE)

    from types import SimpleNamespace

    # Replacement sample at 44.1 kHz (0.5 s -> 22050 samples -> resampled to 24000 at 48 kHz)
    n_44k = 22050
    t_44k = np.arange(n_44k, dtype=np.float32) / 44100.0
    kick_44k = SimpleNamespace(
        data=np.vstack(
            [0.8 * np.sin(2.0 * np.pi * 80.0 * t_44k) * np.exp(-t_44k * 20.0)] * 2
        ).astype(np.float32),
        sample_rate=44100,
    )
    resampled = _to_stereo_array(kick_44k, SAMPLE_RATE)
    assert resampled.shape == (2, 24000)

    result = replace_drums(
        drum_buf,
        {"kick": kick_44k, "snare": kick_44k, "hat": kick_44k, "perc": kick_44k},
        dry_wet=0.5,
    )
    assert result.audio.sample_rate == SAMPLE_RATE
    assert result.audio.num_samples == SAMPLE_RATE
    assert np.isfinite(result.audio.data).all()
