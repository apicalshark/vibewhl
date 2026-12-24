"""Regression tests for Batch 2 hardening (#28, #31, #32, #36)."""

from __future__ import annotations

import numpy as np
import pytest

from vibewhl.assembly._session_models import _normalize_sends
from vibewhl.assembly.session import (
    SendRoute,
    Session,
    SidechainRoute,
)
from vibewhl.core.automation import AutomationLane, AutomationPoint
from vibewhl.core.buffer import AudioBuffer
from vibewhl.core.comping import CompRegion, TakeLane
from vibewhl.core.errors import ParameterValidationError, SessionValidationError
from vibewhl.core.modulation import EnvelopeFollower, VelocityModulator
from vibewhl.core.pattern import Pattern
from vibewhl.core.playlist import AudioClip, PatternClip
from vibewhl.core.timeline import NoteEvent
from vibewhl.fx.chain import FXChain
from vibewhl.instruments import DrumKit, Synth
from vibewhl.instruments.granular import GranularSynth
from vibewhl.instruments.physical_synth import PhysicalSynth
from vibewhl.instruments.spectral_synth import SpectralSynth


def _sine_buf(
    freq_hz: float = 220.0, duration_sec: float = 1.0, amp: float = 0.25
) -> AudioBuffer:
    n = round(duration_sec * 48000)
    t = np.arange(n, dtype=np.float64) / 48000.0
    wave = (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    return AudioBuffer(np.stack([wave, wave], axis=0))


# ── #28: Inspect parity, dual-pan targets/curves, send preservation, SpectralSynth inspect ──


def test_session_inspect_exposes_pan_and_take_lanes_and_dual_pan_targets() -> None:
    session = Session(bpm=120.0, bars=1.0, pan_law="-4.5db")
    tl = session.timeline
    buf = _sine_buf(220.0, tl.bars_to_seconds(1.0))
    session.add_bus("fx_bus", pan_mode="dual", pan_law="-6db", pan_l=-0.5, pan_r=0.5)
    session.add_track(
        "lead",
        buf,
        pan_mode="dual",
        pan_law="-3db",
        pan_l=-0.8,
        pan_r=0.8,
        follow_key=True,
        key_mode="snap",
        overlap_mode="crossfade",
        sends=[
            SendRoute(
                target="fx_bus",
                gain_db=-6.0,
                tap="pre_fx",
                mute=False,
                pan_mode="stereo",
                pan_law="-6db",
                pan_l=-0.25,
                pan_r=0.25,
            )
        ],
    )
    lane = TakeLane(
        name="lead",
        takes=[AudioClip(source=buf, start_beat=0.0)],
        comp_regions=[CompRegion(start_beat=0.0, end_beat=4.0, take_index=0)],
    )
    session.playlist.take_lanes["lead"] = lane

    info = session.inspect()
    assert info["pan_law"] == "-4.5db"
    tr = info["tracks"]["lead"]
    assert tr["pan_mode"] == "dual"
    assert tr["pan_law"] == "-3db"
    assert tr["pan_l"] == pytest.approx(-0.8)
    assert tr["pan_r"] == pytest.approx(0.8)
    assert tr["follow_key"] is True
    assert tr["key_mode"] == "snap"
    assert tr["overlap_mode"] == "crossfade"
    assert "multiout" in tr
    bus = info["buses"]["fx_bus"]
    assert bus["pan_mode"] == "dual"
    assert bus["pan_law"] == "-6db"
    assert bus["pan_l"] == pytest.approx(-0.5)
    assert bus["pan_r"] == pytest.approx(0.5)
    assert "lead" in info["playlist"]["take_lanes"]

    # SendRoute metadata preserved through _normalize_sends
    send = _normalize_sends(session.tracks["lead"].sends)["fx_bus"]
    assert send.tap == "pre_fx"
    assert send.pan_mode == "stereo"
    assert send.pan_law == "-6db"
    assert send.pan_l == pytest.approx(-0.25)
    assert send.pan_r == pytest.approx(0.25)

    # list_targets exposes pan_l and pan_r on tracks and buses
    targets = {t["target"] for t in session.list_targets()}
    assert "lead.pan_l" in targets
    assert "lead.pan_r" in targets
    assert "bus:fx_bus.pan_l" in targets
    assert "bus:fx_bus.pan_r" in targets

    # inspect_text renders cleanly
    txt = session.inspect_text()
    assert "lead" in txt
    assert "fx_bus" in txt


def test_dual_pan_automation_curves_affect_mix() -> None:
    s1 = Session(bpm=120.0, bars=1.0)
    s2 = Session(bpm=120.0, bars=1.0)
    tl = s1.timeline
    buf = _sine_buf(220.0, tl.bars_to_seconds(1.0))
    s1.add_track("pad", buf, pan_mode="dual", pan_l=-1.0, pan_r=1.0)
    s2.add_track("pad", buf, pan_mode="dual", pan_l=-1.0, pan_r=1.0)
    s2.add_modulation(
        "pad.pan_l",
        AutomationLane([AutomationPoint(0.0, 1.0), AutomationPoint(4.0, 1.0)]),
    )
    r1 = s1.render_preview(bars=(0, 1))
    r2 = s2.render_preview(bars=(0, 1))
    assert not np.allclose(r1.audio.data, r2.audio.data)
    # Moving left channel hard right should make left channel nearly silent
    assert float(np.max(np.abs(r2.audio.data[0]))) < 1e-4


def test_spectral_synth_inspect_no_top_level_param_duplication() -> None:
    synth = SpectralSynth("glass_pad")
    info = synth.inspect()
    assert "params" in info
    assert isinstance(info["params"], dict)
    assert "harmonic_gain" in info["params"]
    assert "harmonic_gain" not in info
    assert "spectral_tilt" in info["params"]
    assert "spectral_tilt" not in info


# ── #31: Preview window deferred modulators, array trigger slicing, unkeyed EF warning ──


def test_render_preview_evaluates_note_modulator_and_slices_array_trigger() -> None:
    session = Session(bpm=120.0, bars=2.0)
    pat = Pattern(
        notes=[
            NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=32),
            NoteEvent(pitch=60, start_beat=4.0, duration_beats=1.0, velocity=127),
        ],
        length_beats=8.0,
    )
    session.add_track(
        "lead",
        instrument=Synth("supersaw"),
        clips=[PatternClip(pattern=pat, start_beat=0.0)],
    )
    session.add_modulation(
        "lead.trim_db",
        VelocityModulator(),
        depth=6.0,
    )
    # Explicit ndarray trigger sliced for bar 1..2
    total_samples = session.timeline.bars_to_samples(2.0)
    trig = np.zeros(total_samples, dtype=np.float32)
    half = total_samples // 2
    trig[half:] = 0.8
    session.add_modulation(
        "lead.fader_db",
        EnvelopeFollower(attack_ms=5.0, release_ms=40.0),
        depth=-3.0,
        trigger=trig,
    )
    prev = session.render_preview(bars=(1, 2))
    assert prev.audio.num_samples == session.timeline.bars_to_samples(1.0)
    assert float(np.max(np.abs(prev.audio.data))) > 1e-3


def test_validate_warns_on_unkeyed_envelope_follower() -> None:
    session = Session(bpm=120.0, bars=1.0)
    session.add_track("pad", _sine_buf(220.0, session.timeline.bars_to_seconds(1.0)))
    session.add_modulation(
        "pad.fader_db",
        EnvelopeFollower(),
        depth=-6.0,
        trigger=None,
    )
    report = session.validate()
    codes = {w.code for w in report.warnings}
    assert "unkeyed_envelope_follower" in codes


# ── #32: Preflight validation for pan, sidechains, take lanes, instruments, render_preview ──


def test_validate_catches_invalid_pan_sidechain_orphan_take_lane_and_instruments() -> (
    None
):
    session = Session(bpm=120.0, bars=1.0)
    session.pan_law = "bogus_law"  # type: ignore[assignment]
    tl = session.timeline
    buf = _sine_buf(220.0, tl.bars_to_seconds(1.0))
    session.add_track("kick", buf)
    session.tracks["kick"].pan_mode = "bogus_mode"  # type: ignore[assignment]
    session.add_track("bass", buf)
    sc = SidechainRoute(trigger="kick", target="bass")
    sc.mode = "invalid_mode"  # type: ignore[assignment]
    sc.trigger_tap = "invalid_tap"  # type: ignore[assignment]
    sc.low_hz = 500.0
    sc.high_hz = 200.0
    sc.key_hp_hz = 400.0
    sc.key_lp_hz = 100.0
    session.sidechains.append(sc)
    session.playlist.take_lanes["ghost_track"] = TakeLane(
        name="ghost_track",
        takes=[AudioClip(source=buf, start_beat=0.0)],
    )
    report = session.validate()
    err_codes = {e.code for e in report.errors}
    warn_codes = {w.code for w in report.warnings}
    assert "invalid_pan_law" in err_codes
    assert "invalid_pan_mode" in err_codes
    assert "invalid_sidechain_mode" in err_codes
    assert "invalid_sidechain_trigger_tap" in err_codes
    assert "invalid_sidechain_band" in err_codes
    assert "invalid_sidechain_key_filter" in err_codes
    assert "orphan_take_lane" in warn_codes

    # render_preview() preflight-gates on Session.validate()
    with pytest.raises(SessionValidationError):
        session.render_preview(bars=(0, 1))


def test_instrument_zero_dsp_validate_methods() -> None:
    ps = PhysicalSynth("marimba")
    ps.exciter = "invalid_exciter"  # type: ignore[assignment]
    assert any(i.severity == "error" for i in ps.validate())

    ss = SpectralSynth("glass_pad")
    ss.num_partials = 0
    assert any(i.severity == "error" for i in ss.validate())

    gs = GranularSynth(source=_sine_buf(220.0, 0.25))
    gs.grain_ms = -5.0
    assert any(i.severity == "error" for i in gs.validate())


# ── #36: Multi-out channel strip parity, insert FX warning, freeze rejection ──


def test_multiout_channel_strip_sends_warning_and_freeze_rejection() -> None:
    session = Session(bpm=120.0, bars=1.0)
    session.add_bus("drums_kick")
    session.add_bus("verb")

    pat = Pattern(
        notes=[NoteEvent(pitch=36, start_beat=0.0, duration_beats=0.5, velocity=110)],
        length_beats=4.0,
    )
    kit = DrumKit()
    kit.set_pad(36, "b-kick-punchy", output_bus="drums_kick")
    session.add_track(
        "drums",
        instrument=kit,
        clips=[PatternClip(pattern=pat, start_beat=0.0)],
        fader_db=-6.0,
        fx=FXChain().gain(-6.0),
        sends={"verb": -6.0},
    )

    # Validation warns about track-level insert FX on live multi-out track
    report = session.validate()
    assert any(w.code == "multiout_track_insert_fx" for w in report.warnings)

    # freeze_track rejects live multi-out tracks with ParameterValidationError
    with pytest.raises(ParameterValidationError, match="multi-out"):
        session.freeze_track("drums")

    # Channel strip gain (-6 dB fader + -6 dB insert FX = -12 dB) is applied to multi-out stem
    s_ref = Session(bpm=120.0, bars=1.0)
    s_ref.add_bus("drums_kick")
    kit_ref = DrumKit()
    kit_ref.set_pad(36, "b-kick-punchy", output_bus="drums_kick")
    s_ref.add_track(
        "drums",
        instrument=kit_ref,
        clips=[PatternClip(pattern=pat, start_beat=0.0)],
    )
    prev_attenuated = session.render_preview(bars=(0, 1))
    prev_ref = s_ref.render_preview(bars=(0, 1))
    peak_ref = float(np.max(np.abs(prev_ref.audio.data)))
    peak_att = float(np.max(np.abs(prev_attenuated.audio.data)))
    assert peak_ref > 1e-3
    assert peak_att < peak_ref * 0.6
