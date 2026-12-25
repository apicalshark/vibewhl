"""Offline deterministic tests for AquanodeModularPatch, 11 CV/LFO/EG blocks, and 7 MIDI FX stages."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from vibewhl.assembly.catalog import midi_fx_catalog
from vibewhl.core import (
    AnalogEG,
    AquanodeModularPatch,
    CurveCV,
    DrawLFO,
    DXEnvelope,
    DXPitchEG,
    EuclidSeq,
    MidiBloom,
    MidiFXChain,
    MidiRain,
    MidiStamp,
    NoteEvent,
    NoteRandom,
    PitchQuantizer,
    RandomSweep,
    SampleAndHold,
    SkewLFO,
    SlewLimiter,
    StateMorph,
    StepSeq,
    SuperMidi,
    euclid_seq,
    midi_bloom,
    midi_rain,
    midi_stamp,
    note_random,
    step_seq,
    super_midi,
)
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer


def test_all_11_modular_cv_and_eg_blocks() -> None:
    n = 4800

    # 1. SkewLFO
    for shape in ("triangle", "sine", "saw", "square"):
        lfo = SkewLFO(rate_hz=4.0, skew=0.25, shape=shape)
        sig = lfo.generate(n)
        assert sig.shape == (n,) and sig.dtype == np.float32
        assert np.all(np.isfinite(sig))
        assert float(np.max(np.abs(sig))) > 0.5

    # 2. DrawLFO
    dlfo = DrawLFO((0.0, 1.0, -0.5, 0.8, 0.0), rate_hz=2.0)
    dsig = dlfo.generate(n)
    assert dsig.shape == (n,) and np.all(np.isfinite(dsig))

    # 3. RandomSweep (deterministic)
    rs1 = RandomSweep(rate_hz=6.0, seed=123).generate(n)
    rs2 = RandomSweep(rate_hz=6.0, seed=123).generate(n)
    assert np.allclose(rs1, rs2)
    assert float(np.std(rs1)) > 0.05

    # 4. DXEnvelope & 5. DXPitchEG
    dxe = DXEnvelope((95, 60, 40, 55), (99, 75, 50, 0)).generate(n, gate_samples=3000)
    assert dxe.shape == (n,) and float(np.max(dxe)) > 0.9
    dxp = DXPitchEG((95, 70, 50, 60), (70, 50, 50, 45), range_semitones=12.0).generate(
        n, gate_samples=3000
    )
    assert dxp.shape == (n,) and np.all(np.isfinite(dxp))

    # 6. AnalogEG
    aeg = AnalogEG(attack_s=0.01, decay_s=0.03, sustain=0.5, release_s=0.03).generate(
        n, gate_samples=3000
    )
    assert aeg.shape == (n,) and float(np.max(aeg)) > 0.9

    # 7. CurveCV
    ccv = CurveCV(((0.0, 0.0), (0.5, 1.0), (1.0, 0.2)), curves=(2.0, -2.0)).generate(n)
    assert ccv.shape == (n,) and float(np.max(ccv)) > 0.95

    # 8. SlewLimiter
    step = np.concatenate([np.zeros(200), np.ones(400), np.zeros(400)]).astype(
        np.float32
    )
    slewed = SlewLimiter(rise_s=0.005, fall_s=0.01).process(step)
    assert slewed.shape == step.shape
    assert 0.1 < float(slewed[250]) < 0.99

    # 9. PitchQuantizer
    pq = PitchQuantizer(root=0, scale="major")
    q = pq.process(np.array([60.2, 61.1, 64.3, 66.9], dtype=np.float32))
    assert np.allclose(q, np.array([60.0, 62.0, 64.0, 67.0], dtype=np.float32))

    # 10. SampleAndHold
    sh = SampleAndHold(rate_hz=20.0, seed=7).process(num_samples=n)
    assert sh.shape == (n,) and len(np.unique(sh)) > 1

    # 11. StateMorph
    sm = StateMorph([{"cutoff": 400.0, "res": 0.1}, {"cutoff": 4000.0, "res": 0.8}])
    mid = sm.evaluate(0.5)
    assert mid["cutoff"] == pytest.approx(2200.0)
    assert mid["res"] == pytest.approx(0.45)


def test_modular_patch_audio_cv_midi_feedback_mutate_and_breed() -> None:
    def cv_lfo(
        _inputs: dict[str, Any], bs: int, pos: int, sr: int, params: dict[str, Any]
    ) -> np.ndarray:
        return SkewLFO(
            rate_hz=float(params.get("rate_hz", 3.0)), sample_rate=sr
        ).generate(bs, start_sample=pos)

    def midi_proc(
        inputs: dict[str, Any], _bs: int, _pos: int, _sr: int, _params: dict[str, Any]
    ) -> list[NoteEvent]:
        return midi_bloom(inputs.get("in", ()), bloom_voices=3)

    def osc_node(
        inputs: dict[str, Any], bs: int, pos: int, sr: int, params: dict[str, Any]
    ) -> np.ndarray:
        t = (np.arange(bs, dtype=np.float64) + pos) / float(sr)
        base_f = float(params.get("freq_hz", 220.0))
        cv = inputs.get("cv", np.zeros(bs, dtype=np.float32))
        fb = inputs.get("fb", np.zeros((2, bs), dtype=np.float32))
        sig = np.sin(2.0 * np.pi * (base_f + 30.0 * cv) * t) * 0.5
        return np.vstack([sig, sig]).astype(np.float32) + 0.35 * fb

    def gain_node(
        inputs: dict[str, Any], bs: int, _pos: int, _sr: int, params: dict[str, Any]
    ) -> np.ndarray:
        x = inputs.get("in", np.zeros((2, bs), dtype=np.float32))
        return np.tanh(x * float(params.get("drive", 1.2))).astype(np.float32)

    patch_a = AquanodeModularPatch(name="patch_a", block_size=128, output_node="out")
    patch_a.add_node("lfo", cv_lfo, params={"rate_hz": 2.5}, signal_kind="cv")
    patch_a.add_node("midi", midi_proc, signal_kind="midi")
    patch_a.add_node("osc", osc_node, params={"freq_hz": 220.0}, signal_kind="audio")
    patch_a.add_node("out", gain_node, params={"drive": 1.3}, signal_kind="audio")
    patch_a.connect("lfo", "osc", dst_port="cv")
    patch_a.connect("osc", "out", dst_port="in")
    # Feedback loop: out -> osc (1-block delayed + DC-blocked + soft-limited)
    patch_a.connect("out", "osc", dst_port="fb", gain=0.6)

    order, fb_edges = patch_a.schedule()
    assert len(order) == 4
    assert len(fb_edges) == 1

    seed_notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=100)]
    outputs = patch_a.process(2048, midi_notes=seed_notes)
    assert len(outputs["midi"]) == 3

    buf = patch_a.render(4800, midi_notes=seed_notes)
    assert isinstance(buf, AudioBuffer)
    assert buf.sample_rate == SAMPLE_RATE
    assert buf.data.shape == (2, 4800)
    assert np.all(np.isfinite(buf.data))
    assert 0.05 < float(np.max(np.abs(buf.data))) <= 1.0

    # Mutate & Breed
    mutated = patch_a.mutate(amount=0.2, seed=9)
    assert (
        mutated.nodes["osc"].params["freq_hz"] != patch_a.nodes["osc"].params["freq_hz"]
    )

    patch_b = patch_a.clone()
    patch_b.nodes["osc"].params["freq_hz"] = 440.0
    child = AquanodeModularPatch.breed(patch_a, patch_b, ratio=0.5, seed=3)
    assert child.nodes["osc"].params["freq_hz"] == pytest.approx(330.0)


def test_all_7_new_midi_fx_stages_and_catalog() -> None:
    base = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=100)]

    assert len(MidiBloom(bloom_voices=4).process_notes(base)) == 4
    assert len(midi_bloom(base, bloom_voices=5)) == 5

    rain1 = MidiRain(density=4.0, bars=1.0, merge=False, seed=7).process_notes([])
    rain2 = midi_rain([], density=4.0, bars=1.0, merge=False, seed=7)
    assert len(rain1) > 0
    assert [(n.pitch, n.start_beat) for n in rain1] == [
        (n.pitch, n.start_beat) for n in rain2
    ]

    stamped = MidiStamp(pattern="X.x.", step_beats=0.25).process_notes(base)
    assert len(stamped) == 2
    assert len(midi_stamp(base, pattern="X.x.", step_beats=0.25)) == 2

    nr = NoteRandom(
        pitch_range=4, probability=1.0, key="C", scale_mode="minor", seed=5
    ).process_notes(base)
    assert len(nr) == 1
    assert len(note_random(base, probability=1.0, seed=5)) == 1

    sm = SuperMidi(chord_intervals=(0, 4, 7), echo_repeats=2).process_notes(base)
    assert len(sm) == 9
    assert len(super_midi(base, chord_intervals=(0, 4, 7), echo_repeats=2)) == 9

    eq = EuclidSeq(steps=16, pulses=5, bars=1.0).process_notes([])
    assert len(eq) == 5
    assert len(euclid_seq([], steps=16, pulses=5, bars=1.0)) == 5

    sq = StepSeq(pitches=(60, None, 63, 67), step_beats=0.25, bars=0.5).process_notes(
        []
    )
    assert len(sq) == 6
    assert len(step_seq([], pitches=(60, None, 63, 67), step_beats=0.25, bars=0.5)) == 6

    # MidiFXChain fluent methods + midi_fx_catalog
    chain = (
        MidiFXChain(seed=11)
        .euclid_seq(steps=8, pulses=3, bars=1.0)
        .midi_bloom(bloom_voices=2)
        .midi_stamp(pattern="X.x.", step_beats=0.25)
        .note_random(probability=1.0)
        .super_midi(chord_intervals=(0, 7), echo_repeats=1)
        .midi_rain(density=2.0, bars=1.0, merge=True)
    )
    out = chain.process_notes([])
    assert len(out) > 0

    chain_step = MidiFXChain(seed=1).step_seq(pitches=(60, 64, 67, None), bars=1.0)
    assert len(chain_step.process_notes([])) > 0

    cat = midi_fx_catalog()
    for stage_name in (
        "midi_bloom",
        "midi_rain",
        "midi_stamp",
        "note_random",
        "super_midi",
        "euclid_seq",
        "step_seq",
    ):
        assert stage_name in cat, f"{stage_name} missing from midi_fx_catalog()"
