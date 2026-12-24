"""Tests for in-place CRUD APIs and referential integrity across Session, FXChain, and Playlist."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from vibewhl import (
    AudioBuffer,
    AudioClip,
    AutomationClip,
    AutomationLane,
    FXChain,
    NoteEvent,
    Pattern,
    PatternClip,
    Playlist,
    SendRoute,
    Session,
    Track,
)
from vibewhl.core.automation import AutomationPoint
from vibewhl.core.buffer import SAMPLE_RATE
from vibewhl.core.modulation import LFO
from vibewhl.core.playlist import ChordLane, SectionsLane
from vibewhl.fx.chain import _NON_STAGE_METHODS


def _sine(freq_hz: float, duration_sec: float = 0.5, amp: float = 0.25) -> AudioBuffer:
    n = round(duration_sec * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    wave = (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    return AudioBuffer(np.stack([wave, wave], axis=0))


# ------------------------------------------------------------------ Duplicate guards


def test_add_track_duplicate_raises_by_default_and_overwrites_with_pruning(
    tmp_path: Path,
) -> None:
    session = Session(bpm=120.0, bars=1.0)
    tone = _sine(220.0, 2.0)
    session.add_track("kick", tone, fx=FXChain().lowpass(800.0))
    session.add_modulation("kick.fx:0.cutoff_hz", LFO("sine", rate_hz=1.0), depth=200.0)
    session.add_modulation("kick.gain_db", LFO("sine", rate_hz=0.5), depth=1.0)

    with pytest.raises(ValueError, match="already exists"):
        session.add_track("kick", tone)

    # Bad overwrite call fails validation without destroying existing track.
    with pytest.raises(ValueError, match="requires an audio buffer"):
        session.add_track("kick", overwrite=True)
    assert "kick" in session.tracks
    assert len(session.modulations) == 2

    # Valid overwrite=True replaces track and prunes stale FX modulation while keeping valid gain modulation.
    session.add_track("kick", _sine(110.0, 2.0), fx=None, overwrite=True)
    assert [m.target for m in session.modulations] == ["kick.gain_db"]
    bundle = session.render(tmp_path / "out")
    assert bundle.mix_path.exists()


def test_add_bus_and_add_aux_duplicate_guards_and_overwrite(tmp_path: Path) -> None:
    session = Session(bpm=120.0, bars=1.0)
    session.add_bus("drums", fx=FXChain().lowpass(4000.0))
    session.add_track("kick", _sine(80.0, 2.0), bus="drums")
    session.add_modulation(
        "bus:drums.fx:0.cutoff_hz", LFO("sine", rate_hz=1.0), depth=500.0
    )

    with pytest.raises(ValueError, match="already exists"):
        session.add_bus("drums")
    with pytest.raises(ValueError, match="already exists"):
        session.add_aux("drums")

    # Overwriting a submix bus with an aux bus resets tracks targeting bus="drums" to "master"
    # and prunes stale bus FX modulations.
    session.add_aux("drums", fx=None, overwrite=True)
    assert session.buses["drums"].is_aux is True
    assert session.tracks["kick"].bus == "master"
    assert session.modulations == []
    bundle = session.render(tmp_path / "out")
    assert bundle.mix_path.exists()


# ------------------------------------------------------------------ Session track CRUD


def test_replace_and_remove_track_prune_stale_modulations_and_sidechains(
    tmp_path: Path,
) -> None:
    session = Session(bpm=120.0, bars=1.0)
    session.add_track("kick", _sine(80.0, 2.0), fx=FXChain().lowpass(600.0))
    session.add_track("bass", _sine(110.0, 2.0))
    session.add_modulation("kick.fx:0.cutoff_hz", LFO("sine", rate_hz=1.0), depth=150.0)
    session.add_modulation(
        "bass.gain_db", LFO("sine", rate_hz=1.0), depth=1.0, trigger="kick"
    )
    session.add_sidechain(target="bass", trigger="kick")

    with pytest.raises(KeyError):
        session.replace_track("missing", _sine(100.0, 1.0))

    # Replace kick without FX: stale FX modulation pruned, trigger/sidechain preserved, render succeeds.
    session.replace_track("kick", _sine(60.0, 2.0), fx=None)
    assert len(session.modulations) == 1
    assert session.modulations[0].target == "bass.gain_db"
    assert len(session.sidechains) == 1
    bundle = session.render(tmp_path / "after_replace")
    assert bundle.mix_path.exists()

    # Remove kick: dependent trigger modulation and sidechain pruned, render succeeds.
    removed = session.remove_track("kick")
    assert removed.name == "kick"
    assert "kick" not in session.tracks
    assert "kick" not in session.playlist.clips_by_track
    assert session.modulations == []
    assert session.sidechains == []
    bundle2 = session.render(tmp_path / "after_remove")
    assert bundle2.mix_path.exists()

    with pytest.raises(KeyError):
        session.remove_track("kick")


def test_rename_track_cascades_clips_modulations_and_sidechains(tmp_path: Path) -> None:
    session = Session(bpm=120.0, bars=1.0)
    clip = AudioClip(source=_sine(220.0, 0.5), start_beat=0.0)
    session.add_track("lead", clips=[clip], fx=FXChain().lowpass(2000.0), isolate=False)
    session.add_track("pad", _sine(330.0, 2.0))
    session.add_modulation("lead.fx:0.cutoff_hz", LFO("sine", rate_hz=1.0), depth=400.0)
    session.add_modulation("track:lead.pan", LFO("sine", rate_hz=0.5), depth=0.3)
    session.add_sidechain(target="pad", trigger="lead")

    with pytest.raises(KeyError):
        session.rename_track("nope", "x")
    with pytest.raises(ValueError):
        session.rename_track("lead", "")
    with pytest.raises(ValueError):
        session.rename_track("lead", "pad")

    renamed = session.rename_track("lead", "synth_lead")
    assert renamed.name == "synth_lead"
    assert list(session.tracks.keys()) == ["synth_lead", "pad"]
    assert "lead" not in session.playlist.clips_by_track
    assert session.playlist.clips_for("synth_lead") == [clip]
    assert renamed.clips == [clip]
    assert [m.target for m in session.modulations] == [
        "synth_lead.fx:0.cutoff_hz",
        "track:synth_lead.pan",
    ]
    assert session.sidechains[0].trigger == "synth_lead"

    bundle = session.render(tmp_path / "renamed")
    assert "synth_lead" in bundle.stems
    assert "lead" not in bundle.stems


# ------------------------------------------------------------------ Session bus CRUD


def test_remove_replace_and_rename_bus_cascade_all_references(tmp_path: Path) -> None:
    session = Session(bpm=120.0, bars=1.0)
    session.add_bus("drums", fx=FXChain().highpass(60.0))
    session.add_bus("sub_master", output_bus="master")
    session.buses["drums"].output_bus = "sub_master"
    session.add_aux("hall", fx=FXChain().lowpass(5000.0))
    session.add_track(
        "kick",
        _sine(80.0, 2.0),
        bus="drums",
        sends={"hall": -6.0},
    )
    session.add_track(
        "snare",
        _sine(200.0, 2.0),
        bus="drums",
        sends=[SendRoute(target="hall", gain_db=-9.0, pre_fader=True)],
    )
    session.add_modulation(
        "bus:drums.fx:0.cutoff_hz", LFO("sine", rate_hz=1.0), depth=20.0
    )
    session.add_modulation("kick.send:hall", LFO("sine", rate_hz=0.5), depth=2.0)
    session.add_sidechain(target="sub_master", trigger="drums")

    # Rename bus "drums" -> "perc" and aux "hall" -> "room"
    session.rename_bus("drums", "perc")
    session.rename_bus("hall", "room")
    assert session.tracks["kick"].bus == "perc"
    assert session.tracks["snare"].bus == "perc"
    assert "room" in session.tracks["kick"].sends
    assert "hall" not in session.tracks["kick"].sends
    assert session.tracks["snare"].sends[0].target == "room"
    assert [m.target for m in session.modulations] == [
        "bus:perc.fx:0.cutoff_hz",
        "kick.send:room",
    ]
    assert session.sidechains[0].trigger == "perc"
    assert session.render(tmp_path / "renamed_bus").mix_path.exists()

    # Replace bus "perc" without FX prunes stale bus FX modulation while preserving is_aux=False
    session.replace_bus("perc", fx=None, output_bus="sub_master")
    assert session.buses["perc"].is_aux is False
    assert [m.target for m in session.modulations] == ["kick.send:room"]

    # Remove aux "room": removes sends & send modulation
    session.remove_bus("room")
    assert session.tracks["kick"].sends == {}
    assert session.tracks["snare"].sends == []
    assert session.modulations == []

    # Remove submix "sub_master": resets output_bus on "perc" and prunes sidechain
    session.remove_bus("sub_master")
    assert session.buses["perc"].output_bus is None
    assert session.sidechains == []

    # Remove submix "perc": resets tracks' bus to "master"
    session.remove_bus("perc")
    assert session.tracks["kick"].bus == "master"
    assert session.tracks["snare"].bus == "master"
    assert session.render(tmp_path / "after_bus_removals").mix_path.exists()


def test_remove_modulation_and_remove_sidechain() -> None:
    session = Session(bpm=120.0, bars=1.0)
    session.add_track("kick", _sine(80.0, 1.0))
    session.add_track("bass", _sine(110.0, 1.0))

    r1 = session.add_modulation("kick.gain_db", LFO("sine", rate_hz=1.0), depth=1.0)
    r2 = session.add_modulation("bass.pan", LFO("sine", rate_hz=1.0), depth=0.2)
    r3 = session.add_modulation("bass.gain_db", LFO("sine", rate_hz=2.0), depth=1.0)

    assert session.remove_modulation(r1) is r1
    assert session.remove_modulation(0) is r2
    removed_list = session.remove_modulation("bass.gain_db")
    assert removed_list == [r3]
    assert session.modulations == []

    with pytest.raises(ValueError):
        session.remove_modulation(r1)
    with pytest.raises(KeyError):
        session.remove_modulation("bass.gain_db")

    sc1 = session.add_sidechain(target="bass", trigger="kick")
    sc2 = session.add_sidechain(target="kick", trigger="bass")
    assert session.remove_sidechain(sc1) is sc1
    assert session.remove_sidechain(target="kick", trigger="bass") == [sc2]
    assert session.sidechains == []

    with pytest.raises(KeyError):
        session.remove_sidechain(target="kick")


# ------------------------------------------------------------------ Bus validation


def test_session_validate_and_render_reject_unknown_or_aux_track_bus(
    tmp_path: Path,
) -> None:
    # 1. Typo / unknown track.bus
    s_typo = Session(bpm=120.0, bars=1.0)
    s_typo.add_bus("drums")
    s_typo.add_track("snare", _sine(200.0, 1.0), bus="drusm")

    report_typo = s_typo.validate()
    assert not report_typo.ok
    assert any("unknown bus 'drusm'" in e.message for e in report_typo.errors)

    out_typo = tmp_path / "should_not_exist_typo"
    with pytest.raises(ValueError, match="unknown bus 'drusm'"):
        s_typo.render(out_typo)
    assert not out_typo.exists()

    # 2. Track routing directly to an aux bus (is_aux=True)
    s_aux = Session(bpm=120.0, bars=1.0)
    s_aux.add_aux("hall")
    s_aux.add_track("lead", _sine(440.0, 1.0), bus="hall")

    report_aux = s_aux.validate()
    assert not report_aux.ok
    assert any("aux bus" in e.message for e in report_aux.errors)

    out_aux = tmp_path / "should_not_exist_aux"
    with pytest.raises(ValueError, match="aux bus"):
        s_aux.render(out_aux)
    assert not out_aux.exists()

    # 3. Unknown bus.output_bus
    s_bus = Session(bpm=120.0, bars=1.0)
    s_bus.add_bus("drums", output_bus="missing_parent")
    report_bus = s_bus.validate()
    assert not report_bus.ok
    assert any("unknown Bus 'missing_parent'" in e.message for e in report_bus.errors)


# ------------------------------------------------------------------ Canonical clip store


def test_single_canonical_clip_store_and_standalone_track() -> None:
    clip1 = AudioClip(source=_sine(440.0, 0.25), start_beat=0.0)
    clip2 = AudioClip(source=_sine(880.0, 0.25), start_beat=1.0)

    # Standalone Track.clips remains readable and writable.
    standalone = Track(name="solo", clips=[clip1])
    assert standalone.clips == [clip1]
    standalone.clips.append(clip2)
    assert standalone.clips == [clip1, clip2]

    # Session-managed track uses Playlist.clips_by_track as the single canonical store.
    session = Session(bpm=120.0, bars=1.0)
    track = session.add_track("lead", clips=[clip1, clip2], isolate=False)
    assert track.clips == [clip1, clip2]
    assert session._merged_clips(track) == [clip1, clip2]

    # Deleting via session.remove_clip() removes completely from canonical store and _merged_clips().
    assert session.remove_clip("lead", clip1) is clip1
    assert session._merged_clips(track) == [clip2]
    assert track.clips == [clip2]

    # Deleting via playlist.remove_clip() ALSO removes completely with zero dual-list retention.
    assert session.playlist.remove_clip("lead", clip2) is clip2
    assert session._merged_clips(track) == []
    assert track.clips == []


# ------------------------------------------------------------------ FXChain CRUD & modulation stability


def test_fxchain_stage_lifecycle_and_modulation_stability() -> None:
    for method_name in (
        "remove_stage",
        "replace_stage",
        "insert_stage",
        "move_stage",
        "clear_stages",
        "remove_modulation",
    ):
        assert method_name in _NON_STAGE_METHODS

    buf = _sine(440.0, 0.5)
    chain = FXChain().highpass(80.0).lowpass(1200.0).gain(0.0)
    lpf_stage = chain.get_stage(1)
    hpf_stage = chain.get_stage(0)

    lfo = LFO("sine", rate_hz=2.0)
    chain.modulate_param(
        1, "cutoff_hz", lfo, depth=400.0, min_value=200.0, max_value=4000.0
    )
    chain.modulate_param(
        0, "cutoff_hz", lfo, depth=20.0, min_value=40.0, max_value=200.0
    )

    # Move lowpass from index 1 to index 0: modulation stays bound to lpf_stage.
    chain.move_stage(1, 0)
    assert chain.stages[0] is lpf_stage
    assert chain.stages[1] is hpf_stage
    out_moved = chain.process(buf)
    assert out_moved.num_samples == buf.num_samples

    # Remove highpass (now at index 1): its modulation is pruned, lpf_stage modulation survives.
    removed = chain.remove_stage(1)
    assert removed is hpf_stage
    assert len(chain._param_modulations) == 1
    assert chain._param_modulations[0]["stage"] is lpf_stage
    out_removed = chain.process(buf)
    assert out_removed.num_samples == buf.num_samples

    # Insert a new stage at index 0 before lpf_stage: lpf_stage shifts to index 1, modulation still works!
    chain.insert_stage(0, FXChain().highpass(60.0))
    assert chain.stages[1] is lpf_stage
    out_inserted = chain.process(buf)
    assert out_inserted.num_samples == buf.num_samples

    # Remove index 0 (the newly inserted highpass): lpf_stage shifts back to 0 without IndexError.
    chain.remove_stage(0)
    assert chain.stages[0] is lpf_stage
    assert chain.process(buf).num_samples == buf.num_samples

    # Replace lpf_stage: prunes modulation bound to old lpf_stage.
    new_stage = chain.replace_stage(0, FXChain().lowpass(2500.0))
    assert chain.stages[0] is new_stage
    assert chain._param_modulations == []

    # Add modulation again and test remove_modulation + clear_stages.
    chain.modulate_param(0, "cutoff_hz", lfo, depth=300.0)
    removed_mods = chain.remove_modulation(0, "cutoff_hz")
    assert len(removed_mods) == 1
    assert chain._param_modulations == []

    chain.modulate_param(0, "cutoff_hz", lfo, depth=300.0)
    chain.clear_stages()
    assert len(chain) == 0
    assert chain._param_modulations == []


# ------------------------------------------------------------------ Playlist / SectionsLane / ChordLane CRUD


def test_playlist_sections_and_chord_lane_removal_methods() -> None:
    pl = Playlist()
    c1 = AudioClip(source=_sine(220.0, 0.25), start_beat=0.0)
    c2 = PatternClip(
        pattern=Pattern(
            notes=[NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0)]
        ),
        start_beat=4.0,
    )
    c3 = AutomationClip(
        lane=AutomationLane(
            points=[AutomationPoint(0.0, 0.0), AutomationPoint(4.0, -6.0)]
        ),
        target="volume",
        start_beat=8.0,
        length_beats=4.0,
    )
    pl.add_clip("lead", c1)
    pl.add_clip("lead", c2)
    pl.add_clip("pad", c3)

    assert pl.remove_clip("lead", c1) is c1
    assert pl.clips_for("lead") == [c2]
    assert pl.remove_clip("lead", 0) is c2
    assert pl.clips_for("lead") == []
    assert pl.clear_clips("pad") == 1
    assert pl.clips_for("pad") == []

    # SectionsLane & Playlist.remove_section
    sec_lane = SectionsLane()
    s_intro = sec_lane.add_section("intro", 0.0, 4.0)
    sec_lane.add_section("verse", 4.0, 8.0)
    assert sec_lane.remove_section("intro") is s_intro
    assert "intro" not in sec_lane
    with pytest.raises(KeyError):
        sec_lane.remove_section("intro")

    pl.add_section("intro", 0.0, 4.0)
    pl.add_section("verse", 4.0, 8.0)
    pl.add_clip("lead", AudioClip(source=_sine(220.0, 0.25), start_beat=1.0))
    pl.add_clip("lead", AudioClip(source=_sine(220.0, 0.25), start_beat=5.0))
    pl.add_chord(0.0, "Cmaj7", 4.0)
    pl.add_chord(4.0, "Am7", 4.0)

    pl.remove_section("intro", remove_clips=True)
    assert "intro" not in pl.sections
    assert len(pl.clips_for("lead")) == 1
    assert pl.clips_for("lead")[0].start_beat == 5.0
    assert len(pl.chord_lane) == 1

    # ChordLane & Playlist.remove_chord
    cl = ChordLane()
    b0 = cl.add_chord(0.0, "C", 4.0)
    b1 = cl.add_chord(4.0, "G", 4.0)
    b2 = cl.add_chord(8.0, "Am", 4.0)
    assert cl.remove_chord(b0) is b0
    assert cl.remove_chord(4.0) is b1
    assert cl.remove_chord(0) is b2
    assert len(cl) == 0

    removed_pl_chord = pl.remove_chord(4.0)
    assert removed_pl_chord.start_beat == 4.0
    assert len(pl.chord_lane) == 0


# ------------------------------------------------------------------ Regression tests for #61 fixes


def test_remove_and_rename_preserve_automation_clip_integrity() -> None:
    """Fixes (a) & (b): prune dead AutomationClips on remove, and don't corrupt FX targets on rename."""
    s = Session(bpm=120.0, bars=1.0)
    s.add_bus("reverb")
    s.add_track("lead", _sine(440.0, 1.0), fx=FXChain().reverb(mix=0.25))
    s.add_track("bass", _sine(110.0, 1.0))

    lane = AutomationLane(points=[AutomationPoint(0.0, 0.2), AutomationPoint(4.0, 0.5)])
    # Track-local FX target starts with "reverb." — must NOT be rewritten when bus "reverb" is renamed.
    fx_clip = AutomationClip(
        lane=lane, target="reverb.mix", start_beat=0.0, length_beats=4.0
    )
    # Explicit bus target on lead track — MUST be rewritten when bus "reverb" is renamed.
    bus_clip = AutomationClip(
        lane=lane, target="bus:reverb.fader_db", start_beat=0.0, length_beats=4.0
    )
    # Explicit track target on lead track targeting bass — MUST be pruned when bass is removed.
    bass_clip = AutomationClip(
        lane=lane, target="track:bass.fader_db", start_beat=0.0, length_beats=4.0
    )
    fx_clip = s.add_clip("lead", fx_clip)
    bus_clip = s.add_clip("lead", bus_clip)
    bass_clip = s.add_clip("lead", bass_clip)

    s.rename_bus("reverb", "hall")
    assert fx_clip.target == "reverb.mix"
    assert bus_clip.target == "bus:hall.fader_db"

    s.remove_track("bass")
    assert bass_clip not in s.tracks["lead"].clips
    assert fx_clip in s.tracks["lead"].clips
    assert bus_clip in s.tracks["lead"].clips

    s.remove_bus("hall")
    assert bus_clip not in s.tracks["lead"].clips
    assert fx_clip in s.tracks["lead"].clips


def test_remove_modulation_by_target_searches_track_and_bus_modulations() -> None:
    """Fix (c): Session.remove_modulation(str) removes matching routes on track and bus too."""
    from vibewhl.assembly.session import ModulationRoute

    s = Session(bpm=120.0, bars=1.0)
    lfo = LFO(rate_hz=2.0)
    bus = s.add_bus(
        "drums", modulations=[ModulationRoute(source=lfo, target="fader_db", depth=1.0)]
    )
    track = s.add_track(
        "lead",
        _sine(440.0, 1.0),
        modulations=[ModulationRoute(source=lfo, target="pan", depth=0.3)],
    )
    assert len(track.modulations) == 1
    assert len(bus.modulations) == 1

    removed_track = s.remove_modulation("pan")
    assert len(removed_track) == 1
    assert track.modulations == []

    removed_bus = s.remove_modulation("fader_db")
    assert len(removed_bus) == 1
    assert bus.modulations == []


def test_fxchain_replace_stage_rebuilds_processor_when_params_updated() -> None:
    """Fix (d): _coerce_stage rebuilds slot.processor when params are updated via replace_stage."""
    import numpy as np

    buf = _sine(1000.0, 0.25)
    stage = FXChain().gain(0.0).stages[0]
    chain = FXChain().gain(0.0)
    chain.replace_stage(0, stage, params={"gain_db": -12.0})
    out = chain.process(buf)
    rms_in = float(np.sqrt(np.mean(buf.data**2)))
    rms_out = float(np.sqrt(np.mean(out.data**2)))
    assert rms_out == pytest.approx(rms_in * (10.0 ** (-12.0 / 20.0)), rel=1e-2)
