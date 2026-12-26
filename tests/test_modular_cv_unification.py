"""Tests for Part C (Solution 4): Modular CV unification with ModulationGraph and 48 kHz contract."""

from __future__ import annotations

import json

import numpy as np
import pytest

from vibewhl.assembly.catalog import subsystem_catalog
from vibewhl.core.aquanode_modular import (
    AnalogEG,
    AquanodeModularPatch,
    AquanodeModularPatchModulator,
    CurveCV,
    DrawLFO,
    DXEnvelope,
    DXPitchEG,
    PitchQuantizer,
    RandomSweep,
    SampleAndHold,
    SkewLFO,
    SlewLimiter,
    StateMorph,
    StateMorphModulator,
)
from vibewhl.core.buffer import SAMPLE_RATE
from vibewhl.core.errors import ParameterValidationError
from vibewhl.core.modulation import (
    LFO,
    ModulationGraph,
    deserialize_modulator,
    evaluate_modulator,
    serialize_modulator,
)
from vibewhl.core.swtd_control import V0ltControl, V0ltJackModulator
from vibewhl.core.timeline import NoteEvent, Timeline


@pytest.mark.parametrize(
    ("factory",),
    [
        (lambda sr: SkewLFO(sample_rate=sr),),
        (lambda sr: DrawLFO(sample_rate=sr),),
        (lambda sr: RandomSweep(sample_rate=sr),),
        (lambda sr: DXEnvelope(sample_rate=sr),),
        (lambda sr: DXPitchEG(sample_rate=sr),),
        (lambda sr: AnalogEG(sample_rate=sr),),
        (lambda sr: CurveCV(sample_rate=sr),),
        (lambda sr: SlewLimiter(sample_rate=sr),),
        (lambda sr: SampleAndHold(sample_rate=sr),),
        (lambda sr: AquanodeModularPatch(sample_rate=sr),),
        (lambda sr: V0ltControl(sample_rate=sr),),
    ],
)
def test_cv_blocks_reject_non_48khz_sample_rate(factory) -> None:
    """Every CV block, AquanodeModularPatch, and V0ltControl enforces sample_rate == 48000."""
    # Valid 48 kHz succeeds
    obj = factory(SAMPLE_RATE)
    assert obj.sample_rate == SAMPLE_RATE

    # Non-48 kHz raises ParameterValidationError
    for bad_sr in (44100, 96000, 22050, 0):
        with pytest.raises(ParameterValidationError, match="48000"):
            factory(bad_sr)


def test_all_aquanode_cv_blocks_evaluate_and_roundtrip_in_modulation_graph() -> None:
    """All Aquanode CV blocks evaluate cleanly through evaluate_modulator and JSON round-trip."""
    tl = Timeline(bpm=120.0)
    n = 4800

    blocks = [
        SkewLFO(rate_hz=2.5, skew=0.3, shape="triangle", depth=0.8),
        DrawLFO(points=(0.0, 0.9, -0.4, 0.2), rate_hz=1.5, smooth=True),
        RandomSweep(rate_hz=3.0, smoothness=0.7, seed=12),
        DXEnvelope(rates=(90, 50, 40, 60), levels=(99, 75, 50, 0)),
        DXPitchEG(rates=(92, 65, 50, 55), levels=(68, 50, 50, 45), range_semitones=7.0),
        AnalogEG(attack_s=0.01, decay_s=0.08, sustain=0.5, release_s=0.1, curve=2.5),
        CurveCV(points=((0.0, 0.0), (0.4, 1.0), (1.0, 0.2)), curves=(2.0, -1.5)),
        SlewLimiter(
            rise_s=0.01, fall_s=0.03, source=SkewLFO(rate_hz=4.0, shape="square")
        ),
        PitchQuantizer(root=2, scale="dorian", source=SkewLFO(rate_hz=1.0, depth=12.0)),
        SampleAndHold(rate_hz=10.0, seed=7, source=DrawLFO(rate_hz=2.0)),
    ]

    for blk in blocks:
        y1 = evaluate_modulator(blk, tl, n)
        assert y1.dtype == np.float32
        assert y1.shape == (n,)
        assert np.all(np.isfinite(y1))

        # JSON round-trip via serialize_modulator / deserialize_modulator
        raw = json.loads(json.dumps(serialize_modulator(blk)))
        restored = deserialize_modulator(raw)
        assert type(restored) is type(blk)
        y2 = evaluate_modulator(restored, tl, n)
        np.testing.assert_array_equal(y1, y2)


def test_state_morph_and_state_morph_modulator() -> None:
    """StateMorph raises ParameterValidationError without target (never TypeError) and works via as_modulator()."""
    tl = Timeline(bpm=120.0)
    n = 1024
    sm = StateMorph(
        [{"cutoff": 400.0, "res": 0.2}, {"cutoff": 4000.0, "res": 0.8}],
        morph=0.5,
    )

    with pytest.raises(ParameterValidationError, match="as_modulator"):
        evaluate_modulator(sm, tl, n)

    # With target matching a key, evaluate_modulator succeeds
    const_curve = evaluate_modulator(sm, tl, n, target="cutoff")
    assert const_curve.shape == (n,)
    assert np.all(np.isfinite(const_curve))

    # Dynamic morph via StateMorphModulator
    mod = sm.as_modulator("cutoff", morph=LFO(rate_hz=2.0, bipolar=False))
    assert isinstance(mod, StateMorphModulator)
    y1 = evaluate_modulator(mod, tl, n)
    assert y1.dtype == np.float32
    assert y1.shape == (n,)
    assert float(np.min(y1)) >= 399.0
    assert float(np.max(y1)) <= 4001.0

    raw = json.loads(json.dumps(serialize_modulator(mod)))
    restored = deserialize_modulator(raw)
    assert isinstance(restored, StateMorphModulator)
    np.testing.assert_allclose(y1, evaluate_modulator(restored, tl, n), atol=1e-5)


def test_aquanode_modular_patch_as_modulator_and_serialization() -> None:
    """AquanodeModularPatch.as_modulator() integrates with ModulationGraph and round-trips JSON."""
    tl = Timeline(bpm=120.0)
    n = 2048

    patch = AquanodeModularPatch(name="cv_chain", block_size=256)
    patch.add_cv_block("lfo", SkewLFO(rate_hz=3.0, shape="sine"))
    patch.add_cv_block("slew", SlewLimiter(rise_s=0.01, fall_s=0.02))
    patch.connect("lfo", "slew", signal_kind="cv", gain=0.75)

    mod = patch.as_modulator("slew")
    assert isinstance(mod, AquanodeModularPatchModulator)
    y1 = evaluate_modulator(mod, tl, n)
    assert y1.dtype == np.float32
    assert y1.shape == (n,)
    assert np.all(np.isfinite(y1))
    assert float(np.max(np.abs(y1))) > 0.05

    # Round-trip through JSON
    raw = json.loads(json.dumps(serialize_modulator(mod)))
    restored = deserialize_modulator(raw)
    assert isinstance(restored, AquanodeModularPatchModulator)
    y2 = evaluate_modulator(restored, tl, n)
    np.testing.assert_allclose(y1, y2, atol=1e-6)

    # Unregistered ad-hoc lambda raises ParameterValidationError on to_dict()
    bad_patch = AquanodeModularPatch(name="adhoc")
    bad_patch.add_node(
        "x",
        lambda inputs, bs, pos, sr, params: np.zeros(bs, dtype=np.float32),
        signal_kind="cv",
    )
    with pytest.raises(ParameterValidationError, match="not registered"):
        bad_patch.to_dict()


def test_v0lt_jack_modulator_in_modulation_graph_and_roundtrip() -> None:
    """V0ltControl.jack_modulator() evaluates in ModulationGraph and round-trips JSON."""
    tl = Timeline(bpm=120.0)
    n = 24000
    notes = [
        NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=100),
        NoteEvent(pitch=67, start_beat=0.5, duration_beats=0.5, velocity=110),
    ]
    v0lt = V0ltControl(bpm=120.0, root_note=48)
    lfo_mod = v0lt.jack_modulator(6)
    pitch_mod = v0lt.jack_modulator(0)
    assert isinstance(lfo_mod, V0ltJackModulator)

    # Evaluate LFO jack and pitch jack with notes
    y_lfo = evaluate_modulator(lfo_mod, tl, n)
    y_pitch = evaluate_modulator(pitch_mod, tl, n, notes=notes)
    assert y_lfo.dtype == np.float32 and y_lfo.shape == (n,)
    assert y_pitch.dtype == np.float32 and y_pitch.shape == (n,)
    assert float(np.max(np.abs(y_lfo))) > 0.05
    assert float(np.max(y_pitch)) > float(np.min(y_pitch))

    # ModulationGraph routing with V0ltJackModulator -> LFO
    graph = ModulationGraph()
    target_lfo = LFO(rate_hz=2.0, depth=1.0)
    graph.add_modulator("v0lt_lfo", lfo_mod)
    graph.add_modulator("target_lfo", target_lfo)
    graph.add_route("v0lt_lfo", "target_lfo", param="depth", depth=0.5, base=0.5)
    curves = graph.evaluate(tl, n)
    assert "target_lfo" in curves
    assert curves["target_lfo"].shape == (n,)
    assert np.all(np.isfinite(curves["target_lfo"]))

    # JSON round-trip
    raw = json.loads(json.dumps(serialize_modulator(lfo_mod)))
    restored = deserialize_modulator(raw)
    assert isinstance(restored, V0ltJackModulator)
    np.testing.assert_array_equal(y_lfo, evaluate_modulator(restored, tl, n))


def test_modular_cv_registered_in_subsystem_catalog() -> None:
    """modular_cv is registered in subsystem_catalog() with live resolvable symbols."""
    cat = subsystem_catalog()
    assert "modular_cv" in cat
    entry = cat["modular_cv"]
    assert entry["category"] == "modulation"
    assert any("AquanodeModularPatch" in s for s in entry["symbols"])
    assert any("V0ltJackModulator" in s for s in entry["symbols"])
