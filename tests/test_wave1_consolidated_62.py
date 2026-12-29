"""Comprehensive regression tests for Wave 1 (9 tasks) of the consolidated 62-task plan."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from typer.testing import CliRunner

from vibewhl.assembly.dawproject import export_dawproject, import_dawproject
from vibewhl.assembly.otio import export_otio, import_otio
from vibewhl.assembly.rpp import export_rpp, import_rpp
from vibewhl.assembly.session import Session
from vibewhl.cli import app
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.errors import (
    LookupValidationError,
    ParameterValidationError,
    TypeValidationError,
    VibewhlError,
)
from vibewhl.core.pattern import Pattern
from vibewhl.core.playlist import AudioClip, PatternClip, clip_summary
from vibewhl.core.score_io import (
    ScoreData,
    format_abc,
    format_lilypond,
    format_musescore,
    format_musicxml,
)
from vibewhl.core.timeline import Timeline
from vibewhl.instruments import Synth
from vibewhl.theory import Key
from vibewhl.theory.events import NoteEvent
from vibewhl.theory.groove import GROOVE_PRESETS, GrooveTemplate, apply_groove
from vibewhl.theory.meter import MeterChange, MeterMap

pytestmark = pytest.mark.runtime


def _sine_buf(
    freq: float = 440.0, dur_sec: float = 0.5, amp: float = 0.5
) -> AudioBuffer:
    n = round(dur_sec * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float32) / float(SAMPLE_RATE)
    wave = (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    return AudioBuffer(np.stack([wave, wave], axis=0))


# ---------------------------------------------------------------------------
# Task 1: FolderTrack controls & lifecycle mutations
# ---------------------------------------------------------------------------


def test_folder_mute_solo_and_summing_sync_and_lifecycle(tmp_path: Path) -> None:
    s = Session(bpm=120.0, bars=1.0, title="FolderLifecycle")
    s.add_track("Kick", audio=_sine_buf(110.0, 0.5, 0.4))
    s.add_track("Snare", audio=_sine_buf(220.0, 0.5, 0.4))
    s.add_track("Pad", audio=_sine_buf(330.0, 0.5, 0.4))

    # Organizational folder mute suppresses its member tracks in mixdown
    org = s.add_folder("DrumsOrg", kind="organizational", children=["Kick", "Snare"])
    assert s.validate().ok
    org.muted = True
    mix_muted = s.render(tmp_path / "muted", bypass_mastering=True).mix
    org.muted = False
    mix_unmuted = s.render(tmp_path / "unmuted", bypass_mastering=True).mix
    assert mix_muted.rms_dbfs() < mix_unmuted.rms_dbfs() - 1.0

    # Organizational folder solo isolates its member tracks
    org.solo = True
    mix_solo = s.render(tmp_path / "solo", bypass_mastering=True).mix
    # Pad alone vs Kick+Snare soloed should differ from full mix
    assert mix_solo.rms_dbfs() < mix_unmuted.rms_dbfs() - 0.5
    org.solo = False

    # Summing folder post-creation mutation syncs with backing bus
    sum_f = s.add_folder("DrumsSum", kind="summing", children=["Kick", "Snare"])
    assert sum_f.bus is not None
    sum_f.gain_db = -6.0
    sum_f.pan = 0.25
    sum_f.muted = True
    s.sync_folder_bus("DrumsSum")
    backing = s.buses[sum_f.bus]
    assert backing.fader_db == pytest.approx(-6.0)
    assert backing.pan == pytest.approx(0.25)
    assert backing.mute is True
    sum_f.muted = False
    s.sync_folder_bus()
    assert backing.mute is False

    # Rename folder cascades to tracks and subfolders
    sub = s.add_folder("PercSub", kind="organizational", parent="DrumsSum")
    s.rename_folder("DrumsSum", "DrumsBusFolder")
    assert "DrumsBusFolder" in s.folders
    assert "DrumsSum" not in s.folders
    assert s.tracks["Kick"].folder == "DrumsBusFolder"
    assert sub.parent == "DrumsBusFolder"
    assert s.validate().ok

    # Detach track from summing folder resets bus to master
    s.assign_to_folder("Kick", None)
    assert s.tracks["Kick"].folder is None
    assert s.tracks["Kick"].bus == "master"
    assert s.validate().ok

    # Re-assign Kick into nested org folder under summing folder, then remove summing folder
    s.assign_to_folder("Kick", "PercSub")
    assert s.tracks["Kick"].bus == sum_f.bus
    s.remove_folder("DrumsBusFolder", remove_bus=False)
    assert s.tracks["Kick"].bus == "master"
    assert s.tracks["Snare"].bus == "master"
    assert s.validate().ok


# ---------------------------------------------------------------------------
# Task 2: Groove Pool inspect, validation, cascade & DAWproject round-trip
# ---------------------------------------------------------------------------


def test_groove_pool_inspect_validation_cascade_and_dawproject(tmp_path: Path) -> None:
    s = Session(bpm=120.0, bars=2.0, title="GrooveRoundTrip")
    # Built-in preset has timing_offsets_beats=None; Session.inspect() must not crash
    s.add_groove("mpc_swing", GROOVE_PRESETS["mpc_swing"])
    insp = s.inspect()
    assert "mpc_swing" in insp["grooves"]
    assert insp["grooves"]["mpc_swing"]["steps"] == 16

    # AudioClip summary includes phase_invert and groove fields
    ac = AudioClip(
        source=_sine_buf(440.0, 0.5),
        start_beat=0.0,
        phase_invert=True,
        groove="mpc_swing",
        groove_timing_amount=0.8,
        groove_velocity_amount=0.6,
        groove_quantize_amount=0.5,
    )
    ac_sum = clip_summary(ac)
    assert ac_sum["phase_invert"] is True
    assert ac_sum["groove"] == "mpc_swing"
    assert ac_sum["groove_timing_amount"] == pytest.approx(0.8)
    assert ac_sum["groove_velocity_amount"] == pytest.approx(0.6)
    assert ac_sum["groove_quantize_amount"] == pytest.approx(0.5)

    # Structured VibewhlError on invalid groove inputs
    with pytest.raises(TypeValidationError):
        GrooveTemplate.from_dict("not_a_dict")  # type: ignore[arg-type]
    with pytest.raises(ParameterValidationError):
        GrooveTemplate.from_dict({"name": ""})
    with pytest.raises(LookupValidationError):
        apply_groove([], "nonexistent_preset")
    with pytest.raises(TypeValidationError):
        apply_groove([], 12345)  # type: ignore[arg-type]
    with pytest.raises(TypeValidationError):
        PatternClip(pattern=[], start_beat=0.0, groove=123)  # type: ignore[arg-type]
    with pytest.raises(VibewhlError):
        s.add_groove("bad", 123)  # type: ignore[arg-type]

    # PatternClip groove fields round-trip in DAWproject sidecar
    pat = Pattern(
        notes=[NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=100)],
        length_beats=4.0,
        name="LeadPat",
    )
    pclip = PatternClip(
        pattern=pat,
        start_beat=0.0,
        groove="mpc_swing",
        groove_amount=0.75,
        groove_quantize=0.25,
    )
    s.add_track("Lead", instrument=Synth("epiano"), groove="mpc_swing")
    attached_pclip = s.add_clip("Lead", pclip)
    assert isinstance(attached_pclip, PatternClip)

    dp_path = tmp_path / "groove_rt.dawproject"
    export_dawproject(s, dp_path, include_vibewhl_sidecar=True)
    s_imp, _rep = import_dawproject(dp_path)
    imp_clips = [
        c for c in s_imp.playlist.clips_by_track["Lead"] if isinstance(c, PatternClip)
    ]
    assert imp_clips
    assert imp_clips[0].groove == "mpc_swing"
    assert imp_clips[0].groove_amount == pytest.approx(0.75)
    assert imp_clips[0].groove_quantize == pytest.approx(0.25)

    # remove_groove cascades to track.groove and clip.groove
    s.remove_groove("mpc_swing")
    assert s.tracks["Lead"].groove is None
    assert attached_pclip.groove is None
    assert s.validate().ok


# ---------------------------------------------------------------------------
# Task 3: Cache audio groove track extraction per render pass
# ---------------------------------------------------------------------------


def test_audio_groove_track_extraction_cached_per_render_pass(tmp_path: Path) -> None:
    s = Session(bpm=120.0, bars=1.0, title="GrooveCache")
    # Create an audio groove master track with clear transients
    n = int(2.0 * SAMPLE_RATE)
    buf_arr = np.zeros((2, n), dtype=np.float32)
    for beat_i in range(4):
        idx = int(beat_i * 0.5 * SAMPLE_RATE)
        buf_arr[:, idx : idx + 200] = 0.8
    s.add_track("MasterDrums", audio=AudioBuffer(buf_arr))
    s.set_groove_track("MasterDrums")

    pat = Pattern(
        notes=[NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=100)],
        length_beats=2.0,
    )
    for i in range(3):
        s.add_track(
            f"Follower_{i}",
            instrument=Synth("epiano"),
            pattern=pat,
            groove_sync=True,
        )

    import vibewhl.core.transcription as tr_mod

    with patch.object(
        tr_mod,
        "extract_groove_from_audio",
        wraps=tr_mod.extract_groove_from_audio,
    ) as spy:
        s.render(tmp_path / "groove_cache", bypass_mastering=True)
        assert spy.call_count == 1


# ---------------------------------------------------------------------------
# Task 4: Audio clip groove velocity shaping quality & grid alignment
# ---------------------------------------------------------------------------


def test_audio_clip_groove_velocity_shaping_smooth_headroom_and_alignment() -> None:
    # Step table with sharp alternation [1.8, 0.4, 1.8, 0.4]
    tpl = GrooveTemplate(
        name="step_test",
        grid_beats=0.25,
        steps_per_cycle=4,
        velocity_scales=(1.8, 0.4, 1.8, 0.4),
    )
    # Hot constant DC-like sine at 0.95 amplitude: headroom guard must prevent clipping > 1.0
    hot_buf = _sine_buf(440.0, dur_sec=0.5, amp=0.95)
    tl_var = Timeline(
        bpm=120.0, beats_per_bar=4, tempo_points=[(0.0, 120.0), (1.0, 180.0)]
    )
    clip = AudioClip(
        source=hot_buf,
        start_beat=0.25,  # Starts on step 1 (0.4), NOT step 0 (1.8)!
        groove=tpl,
        groove_timing_amount=0.0,
        groove_velocity_amount=1.0,
        groove_quantize_amount=0.0,
        fade_in_ms=0.0,
        fade_out_ms=0.0,
        declick=False,
    )
    rendered = clip.render_segment(tl_var)
    peak = float(np.max(np.abs(rendered.data)))
    assert peak <= 1.0 + 1e-5, f"Headroom guard failed: peak={peak}"

    # Verify start_beat alignment: clip at start_beat=0.25 starts on step 1 (quiet)
    # whereas clip at start_beat=0.0 starts on step 0 (loud)
    quiet_buf = AudioBuffer(np.full((2, int(0.5 * SAMPLE_RATE)), 0.2, dtype=np.float32))
    tl_const = Timeline(bpm=120.0, beats_per_bar=4)
    c0 = AudioClip(
        source=quiet_buf,
        start_beat=0.0,
        groove=tpl,
        groove_timing_amount=0.0,
        groove_velocity_amount=1.0,
        groove_quantize_amount=0.0,
        fade_in_ms=0.0,
        fade_out_ms=0.0,
        declick=False,
    ).render_segment(tl_const)
    c1 = AudioClip(
        source=quiet_buf,
        start_beat=0.25,
        groove=tpl,
        groove_timing_amount=0.0,
        groove_velocity_amount=1.0,
        groove_quantize_amount=0.0,
        fade_in_ms=0.0,
        fade_out_ms=0.0,
        declick=False,
    ).render_segment(tl_const)
    assert float(np.mean(c0.data[0, :1000])) > float(np.mean(c1.data[0, :1000])) * 2.0

    # Verify smoothing: no single-sample jump > 0.02 in constant-input shaped envelope
    max_diff = float(np.max(np.abs(np.diff(c0.data[0]))))
    assert max_diff < 0.02, f"Unsmoothed click detected: max_diff={max_diff}"


# ---------------------------------------------------------------------------
# Task 6: Score interchange lossless reporting & metadata
# ---------------------------------------------------------------------------


def test_score_exporters_report_dropped_metadata_and_note_fields() -> None:
    expr_note = NoteEvent(
        pitch=60,
        start_beat=0.0,
        duration_beats=1.0,
        velocity=110,
        pan=0.5,
        slide=True,
        articulation="staccato",
    )
    score = ScoreData(
        parts={"Violin": [expr_note]},
        bpm=120.0,
        beats_per_bar=4,
        tempo_points=[(0.0, 120.0), (2.0, 140.0)],
        key_signatures=[(0.0, Key("C", "major")), (4.0, Key("G", "major"))],
        meter_map=MeterMap(
            changes=[
                MeterChange(bar=0, numerator=4, denominator=4),
                MeterChange(bar=1, numerator=3, denominator=4),
            ]
        ),
        repeats=[{"start_beat": 0.0, "end_beat": 4.0, "times": 2}],
        chord_symbols=[(0.0, "Cmaj7")],
        lyrics=[{"part": "Violin", "beat": 0.0, "text": "La"}],
        part_transpositions={
            "Violin": {"chromatic": -2, "diatonic": -1, "octave_change": 1}
        },
    )

    for fn in (format_musicxml, format_abc, format_lilypond, format_musescore):
        _text, rep = fn(score)
        assert rep.is_lossless is False
        dropped_items = {issue.item for issue in rep.dropped}
        assert "repeats" in dropped_items
        assert "chord_symbols" in dropped_items
        assert "pan" in dropped_items
        assert "slide" in dropped_items
        assert "NoteEvent.articulation" in dropped_items


# ---------------------------------------------------------------------------
# Task 7: REAPER (export_rpp) organizational folders & dropped field audits
# ---------------------------------------------------------------------------


def test_rpp_export_organizational_folders_and_field_drops(tmp_path: Path) -> None:
    s = Session(bpm=120.0, bars=2.0, title="RppFidelity")
    s.add_groove("mpc_swing", GROOVE_PRESETS["mpc_swing"])
    pat = Pattern(
        notes=[
            NoteEvent(
                pitch=60,
                start_beat=0.0,
                duration_beats=1.0,
                velocity=100,
                slide=True,
                articulation="staccato",
            )
        ],
        length_beats=4.0,
    )
    s.add_track(
        "Lead",
        instrument=Synth("epiano"),
        pattern=pat,
        groove="mpc_swing",
        overlap_mode="sum",
    )
    s.add_folder("SynthOrg", kind="organizational", children=["Lead"])

    rpp_path = tmp_path / "fidelity.rpp"
    rep = export_rpp(s, rpp_path)
    assert rep.is_lossless is False
    rpp_text = rpp_path.read_text(encoding="utf-8")
    assert 'NAME "SynthOrg"' in rpp_text
    assert "ISBUS 1 1" in rpp_text
    dropped_items = {i.item for i in rep.dropped}
    assert "session:grooves" in dropped_items
    assert "track:Lead.groove" in dropped_items
    assert "track:Lead.overlap_mode" in dropped_items
    assert any(item.endswith(".notes") for item in dropped_items)

    # Round-trip import sees the folder
    imp_s, _imp_rep = import_rpp(rpp_path)
    assert "SynthOrg" in imp_s.folders


# ---------------------------------------------------------------------------
# Tasks 8 & 9: OTIO deduplication, schema validation & CLI hardening
# ---------------------------------------------------------------------------


def test_otio_schema_validation_and_cli_hardening(tmp_path: Path) -> None:
    # 1. import_otio rejects non-Timeline OTIO_SCHEMA with structured VibewhlError
    bad_otio = tmp_path / "bad.otio"
    bad_otio.write_text(
        json.dumps({"OTIO_SCHEMA": "Clip.2", "name": "not_a_timeline"}),
        encoding="utf-8",
    )
    with pytest.raises(ParameterValidationError, match="OTIO_SCHEMA"):
        import_otio(bad_otio)

    # 2. export-otio --json isolates user print() stdout and includes report.is_lossless
    noisy_script = tmp_path / "noisy.py"
    noisy_script.write_text(
        "from vibewhl.assembly import Session\n"
        "def build_session():\n"
        "    print('USER_STDOUT_NOISE')\n"
        "    return Session(bpm=120.0, bars=1.0, title='Noisy')\n",
        encoding="utf-8",
    )
    out_otio = tmp_path / "out.otio"
    runner = CliRunner()
    res = runner.invoke(
        app, ["export-otio", str(noisy_script), str(out_otio), "--json"]
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert "is_lossless" in data["report"]
    assert out_otio.exists()

    # 3. export-otio --dry-run validates broken scripts (must fail, not succeed)
    broken_script = tmp_path / "broken.py"
    broken_script.write_text("raise RuntimeError('broken script')\n", encoding="utf-8")
    res_broken = runner.invoke(
        app,
        [
            "export-otio",
            str(broken_script),
            str(tmp_path / "x.otio"),
            "--dry-run",
            "--json",
        ],
    )
    assert res_broken.exit_code != 0

    # 4. import-otio supports -o/--output, --scaffold, --dry-run, -f/--force, report.is_lossless
    inspect_out = tmp_path / "otio_inspect.json"
    scaffold_dir = tmp_path / "otio_scaffold"
    res_imp = runner.invoke(
        app,
        [
            "import-otio",
            str(out_otio),
            "-o",
            str(inspect_out),
            "--scaffold",
            str(scaffold_dir),
            "--json",
        ],
    )
    assert res_imp.exit_code == 0, res_imp.output
    imp_data = json.loads(res_imp.stdout)
    assert "is_lossless" in imp_data["report"]
    assert inspect_out.exists()
    assert (scaffold_dir / "song.py").exists()

    # Verify export_otio round-trips cleanly
    s = Session(bpm=120.0, bars=1.0, title="OtioCheck")
    otio2 = tmp_path / "check.otio"
    export_otio(s, otio2)
    s2, rep2 = import_otio(otio2)
    assert s2.bpm == pytest.approx(120.0)
    assert rep2.is_lossless is True
