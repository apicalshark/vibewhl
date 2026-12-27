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
    """Session.clone() preserves control-room, reference track, mute overrides, cue mixes, and listen config."""
    from vibewhl.assembly import SendRoute
    from vibewhl.fx import FXChain

    ref_buf = AudioBuffer.silence(1024)
    session = Session(bpm=120.0, bars=0.25)
    session.add_track("lead", AudioBuffer.silence(session.total_samples))
    session.set_control_room(dim_db=-12.0, mono=True, enabled=True)
    session.set_reference(ref_buf, name="ref_a")
    session._mute_overrides = {"lead": True}
    session.add_cue_mix(
        "drums_cue",
        sends=[SendRoute(target="lead", gain_db=-3.0)],
        fx=FXChain().gain(-1.5),
        fader_db=-2.0,
    )
    session.set_listen("lead", mode="pfl", dim_others_db=-9.0)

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

    # Wave 1 Task 9: _cue_mixes and _listen_config deep-copied & functional
    assert set(cloned._cue_mixes.keys()) == {"drums_cue"}
    assert cloned._cue_mixes is not session._cue_mixes
    assert cloned._cue_mixes["drums_cue"] is not session._cue_mixes["drums_cue"]
    assert cloned._cue_mixes["drums_cue"].fader_db == pytest.approx(-2.0)
    assert cloned._listen_config is not session._listen_config
    assert cloned._listen_config.target == "lead"
    assert cloned._listen_config.mode == "pfl"
    assert cloned._listen_config.dim_others_db == pytest.approx(-9.0)

    # Mutating clone does not leak back to original
    cloned._cue_mixes["drums_cue"].fader_db = -12.0
    cloned._listen_config.mode = "afl"
    assert session._cue_mixes["drums_cue"].fader_db == pytest.approx(-2.0)
    assert session._listen_config.mode == "pfl"

    # render_cue() and listen() execute on the clone
    cue_buf = cloned.render_cue("drums_cue")
    assert cue_buf.num_samples >= cloned.total_samples
    listen_buf = cloned.listen("lead")
    assert listen_buf.num_samples >= cloned.total_samples

    # Unconfigured session clone preserves defaults
    bare = Session(bpm=120.0, bars=0.25)
    bare_clone = bare.clone()
    assert bare_clone._cue_mixes == {}
    assert bare_clone._listen_config is None


def test_dawproject_sidecar_enforces_bars_and_sample_length_limits(
    tmp_path: Path,
) -> None:
    """Wave 1 Task 4: .dawproject sidecar bars cannot bypass _MAX_SESSION_BARS or max_audio_seconds."""
    import json
    import zipfile

    from vibewhl.assembly.dawproject import (
        _VIBEWHL_SIDECAR_PATH,
        _parse_vibewhl_sidecar,
        export_dawproject,
        import_dawproject,
    )
    from vibewhl.core.errors import ParameterValidationError

    base_sess = Session(bpm=120.0, bars=1.0, title="SidecarLimit")
    base_sess.add_track("tone", AudioBuffer.silence(base_sess.total_samples))
    valid_path = tmp_path / "valid.dawproject"
    export_dawproject(base_sess, valid_path, include_vibewhl_sidecar=True)

    # Helper to rewrite sidecar JSON in a copy of valid.dawproject
    def _rewrite_sidecar(dest: Path, *, bars: float, bpm: float | None = None) -> None:
        with (
            zipfile.ZipFile(valid_path, "r") as zin,
            zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as zout,
        ):
            for item in zin.infolist():
                raw = zin.read(item.filename)
                if item.filename == _VIBEWHL_SIDECAR_PATH:
                    data = json.loads(raw.decode("utf-8"))
                    data.setdefault("session", {})["bars"] = bars
                    raw = json.dumps(data).encode("utf-8")
                elif item.filename == "project.xml" and bpm is not None:
                    text = raw.decode("utf-8").replace(
                        'value="120.0"', f'value="{bpm}"'
                    )
                    raw = text.encode("utf-8")
                zout.writestr(item, raw)

    # 1. Absurd bars > _MAX_SESSION_BARS rejected by _parse_vibewhl_sidecar and dropped safely on import
    huge_bars_path = tmp_path / "huge_bars.dawproject"
    _rewrite_sidecar(huge_bars_path, bars=1e9)
    with zipfile.ZipFile(huge_bars_path, "r") as zf:
        raw_huge = zf.read(_VIBEWHL_SIDECAR_PATH)
    with pytest.raises(ParameterValidationError, match="bars"):
        _parse_vibewhl_sidecar(raw_huge)
    restored_huge, rep_huge = import_dawproject(huge_bars_path)
    assert restored_huge.bars == pytest.approx(1.0)
    assert any(d.category == "sidecar" for d in rep_huge.dropped)

    # 2. Low-BPM bars <= _MAX_SESSION_BARS that still exceed effective_max_samples rejected
    low_bpm_path = tmp_path / "low_bpm.dawproject"
    _rewrite_sidecar(low_bpm_path, bars=16000.0, bpm=20.0)
    with pytest.raises(ParameterValidationError, match="maximum allowed limit"):
        import_dawproject(low_bpm_path)

    # 3. Valid sidecar bars=4.0 restores cleanly
    ok_path = tmp_path / "ok_bars.dawproject"
    _rewrite_sidecar(ok_path, bars=4.0)
    restored, _ = import_dawproject(ok_path)
    assert restored.bars == pytest.approx(4.0)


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
