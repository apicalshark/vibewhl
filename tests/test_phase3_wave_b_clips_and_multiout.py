"""Phase 3 Wave B tests: AudioClip FX/envelopes, TakeLane comping, strip_silence, split_on_transients (#30) & live Multi-Out DrumKit/InstrumentRack (#31)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from vibewhl.assembly.session import Session
from vibewhl.core.automation import AutomationLane, AutomationPoint
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.comping import (
    TakeLane,
    split_on_transients,
    strip_silence,
)
from vibewhl.core.playlist import AudioClip, Pattern, PatternClip
from vibewhl.core.timeline import NoteEvent, Timeline
from vibewhl.fx.chain import FXChain
from vibewhl.instruments.drum_kit import DrumKit
from vibewhl.instruments.protocol import MultiOutInstrumentProtocol
from vibewhl.instruments.rack import InstrumentRack, RackLayer
from vibewhl.instruments.wavetable import WavetableSynth


def _sine_buf(freq: float, dur_sec: float, amp: float = 0.5) -> AudioBuffer:
    n = round(dur_sec * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float32) / float(SAMPLE_RATE)
    sig = (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    return AudioBuffer(np.stack([sig, sig], axis=0))


def _peak(buf: AudioBuffer) -> float:
    return float(np.max(np.abs(buf.data))) if buf.num_samples > 0 else 0.0


# ====================================================================== #30


def test_audio_clip_fx_tail_and_envelopes() -> None:
    tl = Timeline(bpm=120.0)  # 1 beat = 0.5 s
    src = _sine_buf(440.0, 0.5, amp=0.5)

    gain_env = AutomationLane(
        points=[AutomationPoint(0.0, -6.0), AutomationPoint(1.0, 0.0)]
    )
    pan_env = AutomationLane(
        points=[AutomationPoint(0.0, -1.0), AutomationPoint(1.0, 1.0)]
    )

    chain = FXChain().delay(delay_seconds=0.1, feedback=0.3, mix=0.5)
    clip = AudioClip(
        source=src,
        start_beat=0.0,
        fx=chain,
        fx_tail_sec=0.25,
        gain_envelope=gain_env,
        pan_envelope=pan_env,
    )
    assert clip.segment_duration_seconds(tl) == pytest.approx(0.75, rel=1e-3)
    seg = clip.render_segment(tl)
    assert seg.num_samples == round(0.75 * SAMPLE_RATE)
    # Start should be panned left (L > R)
    early_l = float(np.sqrt(np.mean(seg.data[0, 1000:4000] ** 2)))
    early_r = float(np.sqrt(np.mean(seg.data[1, 1000:4000] ** 2)))
    assert early_l > early_r * 2.0
    # Tail beyond 0.5s should have delay energy.
    tail_rms = float(np.sqrt(np.mean(seg.data[:, int(0.52 * SAMPLE_RATE) :] ** 2)))
    assert tail_rms > 1e-3


def test_take_lane_comping_and_session_integration(tmp_path: Path) -> None:
    tl = Timeline(bpm=120.0)
    take_a = AudioClip(source=_sine_buf(220.0, 2.0, amp=0.4), start_beat=0.0)
    take_b = AudioClip(source=_sine_buf(880.0, 2.0, amp=0.4), start_beat=0.0)

    lane = TakeLane(name="vox", default_crossfade_ms=10.0)
    t0 = lane.add_take(take_a)
    t1 = lane.add_take(take_b)
    lane.add_comp_region(0.0, 2.0, t0)
    lane.add_comp_region(2.0, 4.0, t1)
    assert not lane.validate()

    flattened = lane.flatten(tl)
    assert len(flattened) == 2
    # Equal-power crossfade overlap at boundary
    assert flattened[0].fade_out_ms == pytest.approx(10.0, rel=1e-3)
    assert flattened[1].fade_in_ms == pytest.approx(10.0, rel=1e-3)

    # Session integration with live TakeLane (without flattening)
    sess = Session(bpm=120.0, bars=1)
    sess.add_track("vox", AudioBuffer.silence(0))
    sess.add_take_lane("vox", lane)
    assert sess.validate().ok
    bundle = sess.render(tmp_path / "take_out")
    assert _peak(bundle.mix) > 0.1


def test_strip_silence_and_split_on_transients() -> None:
    tl = Timeline(bpm=120.0)  # 0.5s per beat
    n_total = int(2.0 * SAMPLE_RATE)
    data = np.zeros((2, n_total), dtype=np.float32)
    t1 = np.arange(int(0.3 * SAMPLE_RATE), dtype=np.float32) / float(SAMPLE_RATE)
    burst = (0.5 * np.sin(2.0 * np.pi * 440.0 * t1)).astype(np.float32)
    s1 = int(0.2 * SAMPLE_RATE)
    s2 = int(1.2 * SAMPLE_RATE)
    data[:, s1 : s1 + burst.size] = burst
    data[:, s2 : s2 + burst.size] = burst
    buf = AudioBuffer(data)

    clips = strip_silence(
        buf,
        open_threshold_db=-35.0,
        close_threshold_db=-45.0,
        min_silence_ms=100.0,
        min_region_ms=50.0,
        pre_roll_ms=5.0,
        post_roll_ms=10.0,
        timeline=tl,
    )
    assert len(clips) == 2
    assert clips[0].start_beat < clips[1].start_beat

    # Construct percussive transients for split_on_transients
    perc = np.zeros((2, int(1.5 * SAMPLE_RATE)), dtype=np.float32)
    env = np.exp(-np.arange(int(0.1 * SAMPLE_RATE), dtype=np.float32) / 800.0)
    rng = np.random.default_rng(0)
    hit = (0.8 * env * rng.standard_normal(env.size)).astype(np.float32)
    for pos in (int(0.1 * SAMPLE_RATE), int(0.6 * SAMPLE_RATE), int(1.1 * SAMPLE_RATE)):
        perc[:, pos : pos + hit.size] += hit
    sliced = split_on_transients(AudioBuffer(perc), timeline=tl, min_slice_ms=100.0)
    assert len(sliced) >= 2


# ====================================================================== #31


def test_drum_kit_pad_shaping_mute_solo_and_preset_roundtrip() -> None:
    kit = DrumKit(pads={})
    kit.set_pad(
        36,
        "b-kick-punchy",
        output_bus="kick_bus",
        sends={"verb_aux": -12.0},
        attack_ms=2.0,
        decay_ms=120.0,
        pitch_env_semitones=6.0,
        pitch_env_ms=20.0,
        filter_cutoff_hz=2000.0,
        filter_q=1.2,
        filter_mode="lowpass",
    )
    kit.set_pad(38, "b-snare-trap", output_bus="snare_bus", mute=True)
    assert isinstance(kit, MultiOutInstrumentProtocol)
    assert kit.multiout_targets() == ("kick_bus", "snare_bus")
    assert kit.multiout_sends() == {"kick_bus": {"verb_aux": -12.0}}

    tl = Timeline(bpm=120.0)
    notes = [
        NoteEvent(pitch=36, start_beat=0.0, duration_beats=0.5, velocity=110),
        NoteEvent(pitch=38, start_beat=1.0, duration_beats=0.5, velocity=110),
    ]
    stems = kit.render_stems(notes, timeline=tl, duration_beats=2.0)
    assert "kick_bus" in stems and _peak(stems["kick_bus"]) > 0.05
    assert "snare_bus" not in stems  # muted pad produces no output

    # Preset roundtrip preserves new DrumPad fields
    preset = kit.to_preset("test_kit")
    restored = DrumKit.from_preset(preset)
    cfg36 = restored.pad_configs[36]
    assert cfg36.output_bus == "kick_bus"
    assert cfg36.sends == {"verb_aux": -12.0}
    assert cfg36.attack_ms == pytest.approx(2.0)
    assert cfg36.decay_ms == pytest.approx(120.0)
    assert cfg36.pitch_env_semitones == pytest.approx(6.0)
    assert cfg36.filter_cutoff_hz == pytest.approx(2000.0)
    assert restored.pad_configs[38].mute is True


def test_live_multiout_drum_kit_and_instrument_rack_in_session(tmp_path: Path) -> None:
    kit = DrumKit(pads={})
    kit.set_pad(36, "b-kick-punchy", output_bus="kick_bus")
    kit.set_pad(38, "b-snare-trap", output_bus="snare_bus", sends={"verb": -6.0})

    sess = Session(bpm=120.0, bars=1)
    sess.add_aux("verb", fx=FXChain().reverb(room_size=0.6, mix=1.0))
    tracks = sess.add_drum_kit("drums", kit, notes=None, parent_bus="drum_sub")
    assert "drums" in tracks
    assert "kick_bus" in sess.buses
    assert "snare_bus" in sess.buses
    assert "drum_sub" in sess.buses

    pat = Pattern(
        notes=[
            NoteEvent(pitch=36, start_beat=0.0, duration_beats=0.5, velocity=110),
            NoteEvent(pitch=38, start_beat=1.0, duration_beats=0.5, velocity=110),
        ]
    )
    sess.add_clip("drums", PatternClip(pattern=pat, start_beat=0.0, length_beats=4.0))
    assert sess.validate().ok
    bundle = sess.render(tmp_path / "drums_out")
    assert _peak(bundle.mix) > 0.05
    assert _peak(bundle.bus_stems["kick_bus"]) > 0.05
    assert _peak(bundle.bus_stems["snare_bus"]) > 0.05
    assert _peak(bundle.bus_stems["verb"]) > 1e-3  # snare pad send reached aux bus

    # InstrumentRack multi-out
    rack = InstrumentRack(
        layers=[
            RackLayer(
                instrument=WavetableSynth("tri"),
                name="sub",
                key_range=(0, 59),
                output_bus="sub_bus",
            ),
            RackLayer(
                instrument=WavetableSynth("saw"),
                name="lead",
                key_range=(60, 127),
                output_bus="lead_bus",
            ),
        ]
    )
    assert isinstance(rack, MultiOutInstrumentProtocol)
    assert rack.multiout_targets() == ("lead_bus", "sub_bus")

    sess2 = Session(bpm=120.0, bars=1)
    sess2.add_bus("sub_bus")
    sess2.add_bus("lead_bus")
    sess2.add_track(
        "keys",
        instrument=rack,
        pattern=[
            NoteEvent(pitch=48, start_beat=0.0, duration_beats=1.0, velocity=100),
            NoteEvent(pitch=72, start_beat=1.0, duration_beats=1.0, velocity=100),
        ],
    )
    assert sess2.validate().ok
    bundle2 = sess2.render(tmp_path / "rack_out")
    assert _peak(bundle2.mix) > 0.05
    assert _peak(bundle2.bus_stems["sub_bus"]) > 0.05
    assert _peak(bundle2.bus_stems["lead_bus"]) > 0.05

    # Preset roundtrip preserves RackLayer.output_bus and sends
    rack_p = rack.to_preset("multi_rack")
    rack_restored = InstrumentRack.from_preset(rack_p)
    assert rack_restored.multiout_targets() == ("lead_bus", "sub_bus")


def test_session_validate_catches_unknown_multiout_bus() -> None:
    kit = DrumKit(pads={})
    kit.set_pad(36, "b-kick-punchy", output_bus="missing_bus")
    sess = Session(bpm=120.0, bars=1)
    sess.add_track("drums", instrument=kit)
    report = sess.validate()
    assert not report.ok
    assert any(i.code == "unknown_multiout_bus" for i in report.errors)


def test_midi_take_lane_comping_validation_linked_groups_and_dawproject(
    tmp_path: Path,
) -> None:
    from vibewhl.assembly.dawproject import export_dawproject, import_dawproject
    from vibewhl.core.comping import CompRegion, TakeLane
    from vibewhl.core.errors import TypeValidationError
    from vibewhl.core.pattern import Pattern
    from vibewhl.core.playlist import AudioClip, PatternClip
    from vibewhl.core.timeline import Timeline

    # 1. Mixed AudioClip + PatternClip raises TypeValidationError
    p1 = Pattern(
        name="take1",
        notes=[
            NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=100),
            NoteEvent(pitch=62, start_beat=2.0, duration_beats=1.0, velocity=100),
        ],
        length_beats=4.0,
    )
    p2 = Pattern(
        name="take2",
        notes=[
            NoteEvent(pitch=67, start_beat=0.0, duration_beats=1.0, velocity=100),
            NoteEvent(pitch=69, start_beat=2.0, duration_beats=1.0, velocity=100),
        ],
        length_beats=4.0,
    )
    ac = AudioClip(AudioBuffer.silence(4800), start_beat=0.0)
    pc1 = PatternClip(pattern=p1, start_beat=0.0, transpose=2, gain_db=-1.0, seed=7)
    pc2 = PatternClip(pattern=p2, start_beat=0.0, follow_chords=True, follow_key=True)
    with pytest.raises(TypeValidationError):
        TakeLane(name="mixed", takes=[ac, pc1])
    lane = TakeLane(name="lead_takes", takes=[pc1])
    with pytest.raises(TypeValidationError):
        lane.add_take(ac)
    assert lane.is_midi is True
    lane.add_take(pc2)
    lane.add_comp_region(0.0, 2.0, take_index=0)
    lane.add_comp_region(2.0, 4.0, take_index=1)

    # 2. Flattening slices PatternClip takes and preserves properties + muted sections
    s = Session(bpm=120.0, bars=1)
    s.add_track("lead", instrument=WavetableSynth("saw"))
    s.playlist.add_take_lane("lead", lane)
    s.playlist.add_section("part_a", 0.0, 2.0, mute=False)
    s.playlist.add_section("part_b", 2.0, 2.0, mute=True)

    tl = Timeline(bpm=120.0)
    flat_muted = s.playlist.flatten_take_lane("lead", timeline=tl)
    assert len(flat_muted) == 1
    assert isinstance(flat_muted[0], PatternClip)
    assert flat_muted[0].transpose == 2
    assert flat_muted[0].seed == 7
    assert flat_muted[0].length_beats == pytest.approx(2.0)

    # Unmute section and resolve MIDI events + render audio
    s.playlist.mute_section("part_b", False)
    notes, _, _ = s._resolve_track_midi_events(s.tracks["lead"], tl, total_beats=4.0)
    # Take 0 (pitch 60 + transpose 2 = 62) at beat 0; Take 1 (pitch 69) at beat 2
    assert [(n.pitch, n.start_beat) for n in notes] == [(62, 0.0), (69, 2.0)]
    bundle = s.render(tmp_path / "midi_comp")
    assert _peak(bundle.mix) > 0.02

    # 3. Validation catches MIDI TakeLane on track without instrument
    s_bad = Session(bpm=120.0, bars=1)
    s_bad.add_track("no_inst", audio=AudioBuffer.silence(4800))
    s_bad.playlist.add_take_lane("no_inst", TakeLane(name="m", takes=[pc1]))
    rep_bad = s_bad.validate()
    assert any(i.code == "midi_take_lane_without_instrument" for i in rep_bad.errors)

    # 4. Phase-locked MixLinkGroup comping + bus member safety + take count mismatch
    s_grp = Session(bpm=120.0, bars=1)
    s_grp.add_bus("drums_bus")
    s_grp.add_track("t1", instrument=WavetableSynth("saw"))
    s_grp.add_track("t2", instrument=WavetableSynth("tri"))
    s_grp.playlist.add_take_lane("t1", TakeLane(name="t1", takes=[pc1, pc2]))
    s_grp.playlist.add_take_lane("t2", TakeLane(name="t2", takes=[pc1, pc2]))
    s_grp.add_link_group("linked", ["t1", "t2", "drums_bus"], link_comping=True)
    assert s_grp.validate().ok
    s_grp.add_comp_region("t1", 0.0, 2.0, take_index=1)
    assert len(s_grp.playlist.take_lane_for("t2").comp_regions) == 1
    assert s_grp.playlist.take_lane_for("t2").comp_regions[0].take_index == 1

    # Explicit sync_link_group_comp
    s_grp.playlist.take_lane_for("t1").comp_regions = [
        CompRegion(start_beat=0.0, end_beat=4.0, take_index=0)
    ]
    synced = s_grp.sync_link_group_comp("linked", "t1")
    assert synced == 1
    assert s_grp.playlist.take_lane_for("t2").comp_regions[0].take_index == 0

    # DAWproject sidecar round-trip for MIDI takes & link_comping
    dp_path = tmp_path / "midi_comp.dawproject"
    export_dawproject(s_grp, dp_path)
    restored, _ = import_dawproject(dp_path)
    assert restored.link_groups["linked"].link_comping is True
    r_lane = restored.playlist.take_lane_for("t1")
    assert r_lane is not None and r_lane.is_midi is True
    assert len(r_lane.takes) == 2
    assert len(r_lane.comp_regions) == 1

    # Incompatible take counts across comp-linked tracks caught by validate()
    s_grp.playlist.take_lane_for("t2").add_take(pc1)
    rep_mismatch = s_grp.validate()
    assert any(i.code == "incompatible_linked_comp_takes" for i in rep_mismatch.errors)
