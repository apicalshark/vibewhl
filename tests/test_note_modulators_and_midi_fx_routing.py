"""Tests for #13: Note modulators (Velocity/Keytrack/NoteRandom/Expression),
LFO(retrigger=True), and post-MIDI-FX routing with single-pass caching.
"""

from __future__ import annotations

import numpy as np

from vibewhl.assembly.session import ModulationRoute, Session
from vibewhl.core.midi_fx import MidiFXChain
from vibewhl.core.modulation import (
    LFO,
    ADSRModulator,
    ExpressionModulator,
    KeytrackModulator,
    NoteRandomModulator,
    VelocityModulator,
    evaluate_modulator,
)
from vibewhl.core.pattern import Pattern
from vibewhl.core.timeline import CCEvent, NoteEvent, PitchBendEvent, Timeline
from vibewhl.fx.chain import FXChain
from vibewhl.instruments import Synth


def _count_rising_edges(arr: np.ndarray, threshold: float = 0.5) -> int:
    above = arr > threshold
    return int(np.sum(above[1:] & ~above[:-1]) + (1 if above[0] else 0))


def test_lfo_retrigger_resets_phase_on_rising_gate_edges() -> None:
    tl = Timeline(bpm=120.0)
    total = tl.bars_to_samples(1.0)
    gate = np.zeros(total, dtype=np.float64)
    # Two gate pulses at bar 0 and bar 0.5
    half = total // 2
    gate[: total // 4] = 1.0
    gate[half : half + total // 4] = 1.0

    lfo = LFO(rate_hz=1.0, shape="saw", unipolar=True, retrigger=True)
    curve = lfo.evaluate(tl, total, gate=gate)
    # At the second rising edge, phase resets to 0 -> saw restarts near 0
    assert curve[half] < 0.05
    assert curve[half - 1] > curve[half]


def test_note_modulators_direct_evaluation() -> None:
    tl = Timeline(bpm=120.0)
    total = tl.bars_to_samples(1.0)
    notes = [
        NoteEvent(pitch=48, start_beat=0.0, duration_beats=1.5, velocity=32),
        NoteEvent(pitch=72, start_beat=2.0, duration_beats=1.5, velocity=127),
    ]
    ccs = [
        CCEvent(controller=1, value=0, beat=0.0),
        CCEvent(controller=1, value=127, beat=2.0),
    ]
    bends = [
        PitchBendEvent(semitones=0.0, beat=0.0),
        PitchBendEvent(semitones=2.0, beat=2.0),
    ]

    vel_curve = evaluate_modulator(VelocityModulator(), tl, total, notes=notes)
    s0 = tl.beats_to_samples(0.5)
    s2 = tl.beats_to_samples(2.5)
    assert np.isclose(vel_curve[s0], 32 / 127.0, atol=0.02)
    assert np.isclose(vel_curve[s2], 1.0, atol=0.02)

    kt_curve = evaluate_modulator(
        KeytrackModulator(center_pitch=60, span_semitones=12.0), tl, total, notes=notes
    )
    assert np.isclose(kt_curve[s0], -1.0, atol=0.02)
    assert np.isclose(kt_curve[s2], 1.0, atol=0.02)

    # NoteRandomModulator deterministic with seed
    nr1 = evaluate_modulator(NoteRandomModulator(seed=42), tl, total, notes=notes)
    nr2 = evaluate_modulator(NoteRandomModulator(seed=42), tl, total, notes=notes)
    assert np.allclose(nr1, nr2)
    assert not np.isclose(nr1[s0], nr1[s2])

    # ExpressionModulator cc:1 & pitch_bend (linear interpolation between beat 0.0 and beat 2.0)
    cc_curve = evaluate_modulator(
        ExpressionModulator(source="cc:1"), tl, total, notes=notes, cc_events=ccs
    )
    assert np.isclose(cc_curve[0], 0.0, atol=0.02)
    assert np.isclose(cc_curve[s0], 0.25, atol=0.02)
    assert cc_curve[s2] > 0.9

    pb_curve = evaluate_modulator(
        ExpressionModulator(source="pitch_bend", bend_range_semitones=2.0),
        tl,
        total,
        notes=notes,
        pitch_bends=bends,
    )
    assert np.isclose(pb_curve[0], 0.5, atol=0.02)
    assert np.isclose(pb_curve[s0], 0.625, atol=0.02)
    assert np.isclose(pb_curve[s2], 1.0, atol=0.02)


def test_post_midi_fx_arpeggiator_triggers_adsr_and_lfo_16_times_and_runs_once() -> (
    None
):
    """1-bar held chord arpeggiated to 16ths triggers ADSR and LFO(retrigger=True) 16 times,
    and Track.midi_fx.process() runs strictly once per render pass.
    """
    sess = Session(bpm=120.0, bars=1.0)
    # 1-bar held C major chord
    chord_pat = Pattern(
        notes=[
            NoteEvent(pitch=60, start_beat=0.0, duration_beats=4.0, velocity=100),
            NoteEvent(pitch=64, start_beat=0.0, duration_beats=4.0, velocity=100),
            NoteEvent(pitch=67, start_beat=0.0, duration_beats=4.0, velocity=100),
        ]
    )
    arp_chain = MidiFXChain().arpeggiator(rate_beats=0.25, gate=0.5, mode="up")
    call_count = 0
    orig_process = arp_chain.process

    def _counting_process(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        return orig_process(*args, **kwargs)

    arp_chain.process = _counting_process  # type: ignore[method-assign]

    adsr = ADSRModulator(
        attack=0.002, decay=0.02, sustain=0.0, release=0.01, unit="seconds"
    )
    lfo = LFO(rate_hz=2.0, shape="saw", unipolar=True, retrigger=True)
    vel_mod = VelocityModulator()
    kt_mod = KeytrackModulator(center_pitch=60, span_semitones=12.0)

    sess.add_instrument_track(
        "arp",
        Synth(),
        pattern=chord_pat,
        midi_fx=arp_chain,
        fx=FXChain().lowpass(cutoff_hz=2000.0),
        modulations=[
            ModulationRoute(
                target="fx.0.cutoff_hz", source=adsr, depth=1000.0, mode="add"
            ),
            ModulationRoute(target="pan", source=lfo, depth=0.5, mode="replace"),
            ModulationRoute(target="width", source=vel_mod, depth=0.5, mode="add"),
            ModulationRoute(target="fader_db", source=kt_mod, depth=1.0, mode="add"),
        ],
        isolate=False,
    )

    out_curves: dict = {}
    tl = sess.timeline
    total = sess.total_samples
    sess._render_mix_graph(tl, total, bus_order=[], out_curves=out_curves)

    # midi_fx.process() must have run strictly once during the render pass
    assert call_count == 1

    # Check ADSR curve on fx.0.cutoff_hz has 16 peaks/rising edges
    cutoff_curve = out_curves["fx"][("track", "arp", 0)]["cutoff_hz"]
    # Base cutoff is 2000, peaks rise toward 3000 on each 16th note
    edges = _count_rising_edges(cutoff_curve, threshold=2500.0)
    assert edges == 16

    # Check LFO(retrigger=True) reset 16 times on pan
    pan_curve = out_curves["param"][("track", "arp", "pan", None)]
    # Each 16th note is total / 16 samples; check pan resets near 0 at each 16th onset
    step = total // 16
    for i in range(16):
        assert pan_curve[i * step] < 0.05


def test_cross_track_trigger_and_modulator_graph_note_routing() -> None:
    """Note modulators work cross-track via trigger='<track>' and via Session.modulators."""
    sess = Session(bpm=120.0, bars=1.0)
    lead_pat = Pattern(
        notes=[
            NoteEvent(pitch=60, start_beat=0.0, duration_beats=2.0, velocity=38),
            NoteEvent(pitch=72, start_beat=2.0, duration_beats=2.0, velocity=114),
        ]
    )
    pad_pat = Pattern(
        notes=[NoteEvent(pitch=48, start_beat=0.0, duration_beats=4.0, velocity=89)]
    )
    sess.add_instrument_track("lead", Synth(), pattern=lead_pat)

    vel_mod = VelocityModulator()
    sess.modulators["lead_vel"] = vel_mod

    sess.add_instrument_track(
        "pad",
        Synth(),
        pattern=pad_pat,
        modulations=[
            ModulationRoute(
                target="width",
                source=vel_mod,
                trigger="lead",
                depth=1.0,
                mode="replace",
            )
        ],
    )

    out_curves: dict = {}
    tl = sess.timeline
    total = sess.total_samples
    sess._render_mix_graph(tl, total, bus_order=[], out_curves=out_curves)

    w_curve = out_curves["param"][("track", "pad", "width", None)]
    assert np.isclose(w_curve[tl.beats_to_samples(0.5)], 38 / 127.0, atol=0.05)
    assert np.isclose(w_curve[tl.beats_to_samples(2.5)], 114 / 127.0, atol=0.05)
