"""Tests for Rank 1 tasks #45 (automation transforms/clips), #40 (channel delay/offset), and #47 (dawproject interchange & mute automation)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from vibewhl.assembly import (
    ModulationRoute,
    SendRoute,
    Session,
    export_dawproject,
    import_dawproject,
)
from vibewhl.core import (
    SAMPLE_RATE,
    AudioBuffer,
    AudioClip,
    AutomationClip,
    AutomationLane,
    AutomationPoint,
    NoteEvent,
    Pattern,
    PatternClip,
    Playlist,
    Timeline,
)
from vibewhl.fx import FXChain
from vibewhl.instruments.faust_synths import Synth


def _impulse(sample_index: int, total_samples: int = SAMPLE_RATE) -> AudioBuffer:
    data = np.zeros((2, total_samples), dtype=np.float32)
    if 0 <= sample_index < total_samples:
        data[:, sample_index] = 0.8
    return AudioBuffer(data)


def _dc(value: float, total_samples: int = SAMPLE_RATE * 2) -> AudioBuffer:
    return AudioBuffer(np.full((2, total_samples), value, dtype=np.float32))


# ---------------------------------------------------------------------------
# Task #45: AutomationLane transforms & non-destructive AutomationClip
# ---------------------------------------------------------------------------


def test_automation_lane_transforms_preserve_metadata_and_clear_smooth_source() -> None:
    lane = AutomationLane(
        points=[
            AutomationPoint(0.0, 0.0, curve="exp", tension=0.3),
            AutomationPoint(1.0, 0.5, curve="linear", tension=0.0),
            AutomationPoint(2.0, 1.0, curve="step", tension=-0.2),
        ],
        curve="linear",
    )
    lane._smooth_source = "dummy"

    scaled = lane.scale(2.0, pivot=0.5)
    assert scaled._smooth_source is None
    assert scaled.points[0].value == pytest.approx(-0.5)
    assert scaled.points[1].value == pytest.approx(0.5)
    assert scaled.points[2].value == pytest.approx(1.5)
    assert scaled.points[0].curve == "exp"
    assert scaled.points[0].tension == pytest.approx(0.3)

    offset = lane.offset(1.0)
    assert [p.value for p in offset.points] == pytest.approx([1.0, 1.5, 2.0])

    inv = lane.invert(pivot=0.5)
    assert [p.value for p in inv.points] == pytest.approx([1.0, 0.5, 0.0])

    remapped = lane.remap(0.0, 1.0, -12.0, 0.0)
    assert [p.value for p in remapped.points] == pytest.approx([-12.0, -6.0, 0.0])

    clamped = scaled.clamp(0.0, 1.0)
    assert [p.value for p in clamped.points] == pytest.approx([0.0, 0.5, 1.0])

    rev = lane.reverse()
    assert [p.beat for p in rev.points] == pytest.approx([0.0, 1.0, 2.0])
    assert [p.value for p in rev.points] == pytest.approx([1.0, 0.5, 0.0])

    stretched = lane.stretch(2.0)
    assert [p.beat for p in stretched.points] == pytest.approx([0.0, 2.0, 4.0])

    repeated = lane.repeat(3, period_beats=2.0)
    assert repeated.points[-1].beat == pytest.approx(6.0)
    assert len(repeated.points) >= 6

    # Thin removes collinear midpoint (1.0, 0.5) on a linear ramp
    collinear = AutomationLane.from_pairs([(0.0, 0.0), (1.0, 0.5), (2.0, 1.0)])
    thinned = collinear.thin(tolerance=1e-4)
    assert len(thinned.points) == 2
    assert [p.beat for p in thinned.points] == pytest.approx([0.0, 2.0])


def test_automation_clip_non_destructive_loop_rate_scale_offset_and_slice() -> None:
    tl = Timeline(bpm=120.0)
    base_lane = AutomationLane.from_pairs([(0.0, 0.0), (1.0, 1.0), (2.0, 0.0)])
    clip = AutomationClip(
        lane=base_lane,
        target="lead.volume",
        start_beat=0.0,
        length_beats=4.0,
        loop=True,
        loop_start_beats=0.0,
        loop_end_beats=2.0,
        rate=2.0,
        value_scale=-6.0,
        value_offset=-6.0,
    )
    resolved = clip.resolve_lane(tl)
    # At rate=2.0, a 2-beat loop completes in 1 timeline beat -> peaks at 0.5, 1.5, 2.5, 3.5
    curve = resolved.evaluate(tl, int(tl.beats_to_samples(4.0)))
    assert float(curve[0]) == pytest.approx(-6.0, abs=1e-2)
    assert float(curve[int(tl.beats_to_samples(0.5))]) == pytest.approx(-12.0, abs=1e-2)
    assert float(curve[int(tl.beats_to_samples(1.0))]) == pytest.approx(-6.0, abs=1e-2)
    assert float(curve[int(tl.beats_to_samples(1.5))]) == pytest.approx(-12.0, abs=1e-2)

    pl = Playlist()
    pl.add_clip("lead", clip)
    sliced = pl.slice_range(1.0, 3.0, timeline=tl)
    sliced_clips = [
        c for c in sliced.clips_by_track["lead"] if isinstance(c, AutomationClip)
    ]
    assert len(sliced_clips) == 1
    scurve = sliced_clips[0].lane.evaluate(tl, int(tl.beats_to_samples(2.0)))
    assert float(scurve[int(tl.beats_to_samples(0.5))]) == pytest.approx(
        -12.0, abs=1e-2
    )


# ---------------------------------------------------------------------------
# Task #40: Post-strip delay_ms and Track.offset_samples
# ---------------------------------------------------------------------------


def test_track_and_bus_post_strip_delay_ms_and_preview(tmp_path: Path) -> None:
    sess = Session(bpm=120.0, bars=1.0)
    imp = _impulse(1000, total_samples=SAMPLE_RATE * 2)
    sess.add_bus("grp", delay_ms=10.0)  # +480 samples
    sess.add_track("t_pos", imp, bus="grp", delay_ms=5.0)  # +240 samples -> total +720
    sess.add_track("t_neg", imp, delay_ms=-5.0)  # -240 samples -> peak at 760

    bundle = sess.render(tmp_path / "out", save_bus_stems=True, bypass_mastering=True)
    # t_pos stem has +5ms (+240 samples) -> peak at 1240
    t_pos_peak = int(np.argmax(np.abs(bundle.stems["t_pos"].data[0])))
    assert t_pos_peak == 1240
    # grp bus adds +10ms (+480 samples) -> peak at 1720
    grp_peak = int(np.argmax(np.abs(bundle.bus_stems["grp"].data[0])))
    assert grp_peak == 1720
    # t_neg stem has -5ms (-240 samples) -> peak at 760
    t_neg_peak = int(np.argmax(np.abs(bundle.stems["t_neg"].data[0])))
    assert t_neg_peak == 760

    # inspect() & inspect_text() expose delay_ms
    info = sess.inspect()
    assert info["tracks"]["t_pos"]["delay_ms"] == pytest.approx(5.0)
    assert info["buses"]["grp"]["delay_ms"] == pytest.approx(10.0)
    txt = sess.inspect_text()
    assert "delay=+5.00ms" in txt
    assert "delay=+10.00ms" in txt

    # Preview window honors delay_ms
    prev = sess.render_preview(beats=(0.0, 1.0))
    assert prev.audio.peak_dbfs() > -12.0


def test_track_offset_samples_applies_to_audio_clip_and_pattern_clip(
    tmp_path: Path,
) -> None:
    sess = Session(bpm=120.0, bars=2.0)
    imp = _impulse(0, total_samples=SAMPLE_RATE // 4)
    aclip = AudioClip(
        source=imp, start_beat=0.0, declick=False, fade_in_ms=0.0, fade_out_ms=0.0
    )
    # 1 beat at 120 BPM = 0.5s = 24000 samples
    sess.add_track("ac", clips=[aclip], offset_beats=1.0)

    pat = Pattern(
        notes=[NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=110)]
    )
    sess.add_track("pc", instrument=Synth("epiano"), pattern=pat, offset_beats=1.0)

    bundle = sess.render(tmp_path / "out", bypass_mastering=True)
    ac_peak = int(np.argmax(np.abs(bundle.stems["ac"].data[0])))
    assert abs(ac_peak - 24000) <= 2

    # Pattern clip track should be silent before beat 1 (24000 samples) and active after
    pc_data = np.abs(bundle.stems["pc"].data[0])
    assert float(np.max(pc_data[:23000])) < 1e-4
    assert float(np.max(pc_data[24000:36000])) > 0.05


# ---------------------------------------------------------------------------
# Task #47: Mute automation + DAWproject automation/clip round-trip
# ---------------------------------------------------------------------------


def test_mute_automation_step_gate_and_dawproject_roundtrip(tmp_path: Path) -> None:
    sess = Session(bpm=120.0, bars=2.0, title="Interchange Full")
    sess.add_aux("verb", fx=FXChain().reverb(room_size=0.4, mix=0.3))
    fx = FXChain().lowpass(cutoff_hz=2000.0)

    # Track with mute_automation, FX modulation, send modulation, and non-zero delay_ms
    mute_lane = AutomationLane(
        points=[
            AutomationPoint(0.0, 0.0, curve="step"),
            AutomationPoint(2.0, 1.0, curve="step"),
            AutomationPoint(4.0, 0.0, curve="step"),
        ],
        curve="step",
    )
    cutoff_lane = AutomationLane.from_pairs([(0.0, 600.0), (4.0, 4000.0)])
    send_lane = AutomationLane.from_pairs([(0.0, -18.0), (4.0, -3.0)])

    buf = _dc(0.25, total_samples=SAMPLE_RATE * 4)
    aclip = AudioClip(
        source=AudioBuffer(np.full((2, SAMPLE_RATE), 0.15, dtype=np.float32)),
        start_beat=0.0,
        length_beats=4.0,
        loop=True,
        loop_start_beats=0.0,
        loop_end_beats=1.0,
    )
    sess.add_track(
        "pad",
        audio=buf,
        fx=fx,
        sends={"verb": SendRoute(target="verb", gain_db=-12.0)},
        delay_ms=2.5,
        mute_automation=mute_lane,
        modulations=[
            ModulationRoute(
                target="pad.fx:0.cutoff_hz", source=cutoff_lane, mode="replace"
            ),
            ModulationRoute(target="pad.send:verb", source=send_lane, mode="replace"),
        ],
    )
    sess.add_track("loop_trk", clips=[aclip])

    # Non-destructive trimmed PatternClip
    pat = Pattern(
        notes=[
            NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=100),
            NoteEvent(pitch=64, start_beat=2.0, duration_beats=1.0, velocity=100),
        ],
        length_beats=4.0,
    )
    pclip = PatternClip(pattern=pat, start_beat=0.0, offset_beats=1.0, length_beats=2.0)
    sess.add_track("midi_trk", instrument=Synth("epiano"), clips=[pclip], fader_db=-6.0)

    # Render mute_automation and verify muted region [beat 2..4] = [1.0s..2.0s] is silent
    bundle = sess.render(tmp_path / "out", bypass_mastering=True)
    pad_stem = bundle.stems["pad"].data[0]
    # Beat 0..2 (samples 0..48000): unmuted
    assert float(np.max(np.abs(pad_stem[5000:40000]))) > 0.1
    # Beat 2..4 (samples 48000..96000): muted (allowing delay_ms=2.5ms = 120 samples)
    assert float(np.max(np.abs(pad_stem[50000:90000]))) < 1e-5
    # Beat 4..6 (samples 96000..144000): unmuted again
    assert float(np.max(np.abs(pad_stem[100000:130000]))) > 0.1

    # Export to .dawproject and verify report + round-trip import
    archive = tmp_path / "full.dawproject"
    exp_report = export_dawproject(sess, archive)
    assert any("delay_ms" in d.item for d in exp_report.dropped)

    imported, _imp_report = import_dawproject(archive)
    assert imported.tracks["pad"].mute_automation is not None
    assert len(imported.tracks["pad"].mute_automation.points) == 3
    assert imported.tracks["pad"].mute_automation.points[1].value == pytest.approx(1.0)

    # FX & send automation imported as ModulationRoutes
    mod_targets = {m.target for m in imported.modulations}
    assert "track:pad.fx:0.cutoff_hz" in mod_targets
    assert "track:pad.send:verb" in mod_targets

    # AudioClip loop round-tripped
    imp_aclip = next(
        c for c in imported.tracks["loop_trk"].clips if isinstance(c, AudioClip)
    )
    assert imp_aclip.loop is True
    assert imp_aclip.loop_start_beats == pytest.approx(0.0, abs=1e-3)
    assert imp_aclip.loop_end_beats == pytest.approx(1.0, abs=1e-3)

    # PatternClip non-destructive playStart/playStop round-tripped
    imp_pclip = next(
        c for c in imported.tracks["midi_trk"].clips if isinstance(c, PatternClip)
    )
    assert imp_pclip.offset_beats == pytest.approx(1.0, abs=1e-3)
    assert imp_pclip.length_beats == pytest.approx(2.0, abs=1e-3)
    assert len(imp_pclip.pattern.notes) == 2


def test_dawproject_sidecar_v5_roundtrip_drop_reporting_and_backward_compat(
    tmp_path: Path,
) -> None:
    """Wave 1 Task 7: sidecar v5 round-trips all 17 Session/Track/NoteEvent fields and reports drops."""
    import json
    import zipfile

    from vibewhl.assembly import ControlRoomConfig, CueMix, ListenConfig
    from vibewhl.assembly.dawproject import _VIBEWHL_SIDECAR_PATH
    from vibewhl.core import ArticulationMap, ArticulationRule
    from vibewhl.theory.tuning import TuningSystem

    sess = Session(
        bpm=120.0,
        bars=2.0,
        title="SidecarV5",
        pan_law="-4.5db",
        delay_compensation=False,
        tuning=TuningSystem.preset("12tet", reference_hz=432.0),
    )
    sess.set_control_room(
        ControlRoomConfig(
            enabled=True, dim_db=-9.0, mono=True, speaker_profile="mono_cube"
        )
    )
    sess.add_cue_mix("vox_cue", fader_db=-3.0)

    art_map = ArticulationMap(
        rules={
            "staccato": ArticulationRule(
                name="staccato", duration_scale=0.5, velocity_scale=1.1
            )
        }
    )
    note = NoteEvent(
        pitch=60,
        start_beat=0.0,
        duration_beats=1.0,
        velocity=100,
        articulation="staccato",
    )
    sess.add_track(
        "lead",
        instrument=Synth("epiano"),
        pattern=[note],
        articulation_map=art_map,
        overlap_mode="sum",
        pan_mode="dual",
        pan_l=-0.6,
        pan_r=0.4,
        pan_law="-3db",
        solo_safe=True,
        follow_key=True,
        key_mode="transpose",
        tuning=TuningSystem.preset("12tet", reference_hz=442.0),
    )
    sess.set_listen("lead", mode="pfl", dim_others_db=-6.0)

    # 1. With sidecar v5: all 17 fields round-trip faithfully
    v5_archive = tmp_path / "v5.dawproject"
    exp_v5 = export_dawproject(sess, v5_archive, include_vibewhl_sidecar=True)
    assert exp_v5.format == "dawproject"

    imp, _ = import_dawproject(v5_archive)
    assert imp.pan_law == "-4.5db"
    assert imp.delay_compensation is False
    assert isinstance(imp.tuning, TuningSystem)
    assert imp.tuning.reference_hz == pytest.approx(432.0)
    assert imp._control_room is not None and imp._control_room.mono is True
    assert "vox_cue" in imp._cue_mixes
    assert isinstance(imp._cue_mixes["vox_cue"], CueMix)
    assert imp._cue_mixes["vox_cue"].fader_db == pytest.approx(-3.0)
    assert imp._listen_config == ListenConfig(
        target="lead", mode="pfl", dim_others_db=-6.0
    )

    imp_trk = imp.tracks["lead"]
    assert imp_trk.articulation_map is not None
    assert "staccato" in imp_trk.articulation_map.rules
    assert imp_trk.overlap_mode == "sum"
    assert imp_trk.pan_mode == "dual"
    assert imp_trk.pan_l == pytest.approx(-0.6)
    assert imp_trk.pan_r == pytest.approx(0.4)
    assert imp_trk.pan_law == "-3db"
    assert imp_trk.solo_safe is True
    assert imp_trk.follow_key is True
    assert imp_trk.key_mode == "transpose"
    assert isinstance(imp_trk.tuning, TuningSystem)
    assert imp_trk.tuning.reference_hz == pytest.approx(442.0)

    imp_notes = [
        n for c in imp_trk.clips if isinstance(c, PatternClip) for n in c.pattern.notes
    ]
    assert len(imp_notes) == 1
    assert imp_notes[0].articulation == "staccato"

    # 2. Without sidecar: ADR 0025 drop reporting flags all 17 non-native fields
    no_sc_archive = tmp_path / "no_sidecar.dawproject"
    exp_no_sc = export_dawproject(sess, no_sc_archive, include_vibewhl_sidecar=False)
    assert exp_no_sc.is_lossless is False
    dropped_items = {d.item for d in exp_no_sc.dropped}
    for expected in (
        "session.pan_law",
        "session.delay_compensation",
        "session.tuning",
        "session.control_room",
        "session.cue_mixes",
        "session.listen_config",
        "lead.articulation_map",
        "lead.overlap_mode",
        "lead.pan_mode",
        "lead.pan_l",
        "lead.pan_r",
        "lead.pan_law",
        "lead.solo_safe",
        "lead.follow_key",
        "lead.key_mode",
        "lead.tuning",
        "lead:note@0.00",
    ):
        assert expected in dropped_items

    # 3. Callable tuning records a dropped issue while preserving other fields
    sess_call = Session(bpm=120.0, bars=1.0, tuning=lambda pitch: 440.0)
    sess_call.add_track("t", AudioBuffer.silence(sess_call.total_samples))
    call_archive = tmp_path / "callable_tuning.dawproject"
    exp_call = export_dawproject(sess_call, call_archive, include_vibewhl_sidecar=True)
    assert any(d.item == "session.tuning" for d in exp_call.dropped)

    # 4. Backward compatibility with v4 sidecars
    v4_archive = tmp_path / "v4_compat.dawproject"
    with (
        zipfile.ZipFile(v5_archive, "r") as zin,
        zipfile.ZipFile(v4_archive, "w", compression=zipfile.ZIP_DEFLATED) as zout,
    ):
        for item in zin.infolist():
            raw = zin.read(item.filename)
            if item.filename == _VIBEWHL_SIDECAR_PATH:
                meta = json.loads(raw.decode("utf-8"))
                meta["schema_version"] = 4
                meta.pop("v5", None)
                raw = json.dumps(meta).encode("utf-8")
            zout.writestr(item, raw)
    imp_v4, _ = import_dawproject(v4_archive)
    assert imp_v4.title == "SidecarV5"
