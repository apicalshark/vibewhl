"""Tests for InstrumentRack, RackLayer, MacroBinding, Session integration, and Preset round-trips."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from vibewhl import (
    AudioBuffer,
    AutomationLane,
    FXChain,
    NoteEvent,
    Pattern,
    Session,
    Synth,
    Timeline,
)
from vibewhl.assembly.presets import build_instrument_from_preset
from vibewhl.core.automation import AutomationPoint
from vibewhl.core.midi_fx import MidiFXChain
from vibewhl.core.modulation import MacroKnob
from vibewhl.core.presets import (
    FXStageSpec,
    MidiFXStageSpec,
    Preset,
    load_preset,
    preset_from_instrument,
    save_preset,
)
from vibewhl.instruments import (
    InstrumentProtocol,
    InstrumentRack,
    MacroBinding,
    RackLayer,
    WavetableSynth,
)
from vibewhl.theory import Key


def _rms(buf: AudioBuffer) -> float:
    if buf.num_samples == 0:
        return 0.0
    return float(np.sqrt(np.mean(buf.data.astype(np.float64) ** 2)))


# ---------------------------------------------------------------------------
# 1. Protocol compliance, determinism, and heterogeneous layering on Session
# ---------------------------------------------------------------------------


def test_instrument_rack_protocol_and_parameter_surface() -> None:
    rack = InstrumentRack(
        [
            RackLayer(Synth("reese_bass"), name="bass"),
            RackLayer(WavetableSynth("moog"), name="pad"),
        ],
        name="hybrid_stack",
        macros={"macro_1": 0.25, "macro_8": 0.75},
        chain_selector=42.0,
    )
    assert isinstance(rack, InstrumentProtocol)

    specs = rack.parameter_specs()
    defaults = rack.parameter_defaults()
    expected_keys = {f"macro_{i}" for i in range(1, 9)} | {"chain_selector"}
    assert set(specs.keys()) == expected_keys
    assert set(defaults.keys()) == expected_keys

    assert defaults["macro_1"] == pytest.approx(0.25)
    assert defaults["macro_2"] == pytest.approx(0.0)
    assert defaults["macro_8"] == pytest.approx(0.75)
    assert defaults["chain_selector"] == pytest.approx(42.0)

    assert specs["macro_1"].range == (0.0, 1.0)
    assert specs["chain_selector"].range == (0.0, 127.0)


def test_instrument_rack_heterogeneous_session_render_and_determinism(
    tmp_path: Path,
) -> None:
    rack = InstrumentRack(
        [
            RackLayer(Synth("reese_bass"), name="bass", key_range=(0, 55)),
            RackLayer(WavetableSynth("saw"), name="pad", key_range=(56, 127)),
        ],
        name="bass_pad_rack",
    )
    assert isinstance(rack, InstrumentProtocol)

    notes = [
        NoteEvent(pitch=40, start_beat=0.0, duration_beats=2.0, velocity=105),
        NoteEvent(pitch=64, start_beat=0.0, duration_beats=2.0, velocity=95),
        NoteEvent(pitch=67, start_beat=2.0, duration_beats=2.0, velocity=95),
    ]
    tl = Timeline(bpm=120.0)
    buf1 = rack.render(notes, timeline=tl, duration_beats=4.0)
    buf2 = rack.render(notes, timeline=tl, duration_beats=4.0)
    assert _rms(buf1) > 1e-3
    assert np.array_equal(buf1.data, buf2.data), (
        "InstrumentRack rendering must be bit-deterministic"
    )

    # Renders natively via Session.add_instrument_track without modifying Session track routing.
    session = Session(bpm=120.0, bars=1.0, title="Rack Session")
    session.add_instrument_track(
        "stack", rack, pattern=Pattern(notes=notes, length_beats=4.0)
    )
    bundle = session.render(tmp_path / "out")
    rendered_track = bundle.stems["stack"]
    assert _rms(rendered_track) > 1e-3


# ---------------------------------------------------------------------------
# 2. Key splits, velocity splits, chain_selector zones, crossfades, mute/solo
# ---------------------------------------------------------------------------


def test_key_velocity_and_selector_splits_with_crossfades() -> None:
    tl = Timeline(bpm=120.0)

    # Hard-panned layers make it easy to verify which layer fired on L vs R.
    low_layer = RackLayer(
        WavetableSynth("saw"),
        name="low",
        key_range=(0, 64),
        key_fade=(0, 8),
        velocity_range=(0, 127),
        pan=-1.0,
    )
    high_layer = RackLayer(
        WavetableSynth("sqr"),
        name="high",
        key_range=(56, 127),
        key_fade=(8, 0),
        velocity_range=(64, 127),
        velocity_fade=(16, 0),
        pan=1.0,
    )
    rack = InstrumentRack([low_layer, high_layer])

    # Low key (48) -> only left channel (low_layer)
    low_buf = rack.render(
        [NoteEvent(pitch=48, start_beat=0.0, duration_beats=1.0, velocity=100)],
        timeline=tl,
        duration_beats=1.5,
    )
    l_rms = float(np.sqrt(np.mean(low_buf.data[0].astype(np.float64) ** 2)))
    r_rms = float(np.sqrt(np.mean(low_buf.data[1].astype(np.float64) ** 2)))
    assert l_rms > 1e-3
    assert r_rms < 1e-6

    # High key (76) with low velocity (40) -> excluded from both layers -> silent
    silent_buf = rack.render(
        [NoteEvent(pitch=76, start_beat=0.0, duration_beats=1.0, velocity=40)],
        timeline=tl,
        duration_beats=1.5,
    )
    assert _rms(silent_buf) < 1e-6

    # High key (76) with high velocity (110) -> only right channel (high_layer)
    high_buf = rack.render(
        [NoteEvent(pitch=76, start_beat=0.0, duration_beats=1.0, velocity=110)],
        timeline=tl,
        duration_beats=1.5,
    )
    assert float(np.sqrt(np.mean(high_buf.data[0].astype(np.float64) ** 2))) < 1e-6
    assert float(np.sqrt(np.mean(high_buf.data[1].astype(np.float64) ** 2))) > 1e-3

    # Midpoint key (60) in fade overlap (56..64) with velocity 110 -> both L and R active,
    # and attenuated smoothly compared to full-gain pitch inside the non-faded zone.
    fade_buf = rack.render(
        [NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=110)],
        timeline=tl,
        duration_beats=1.5,
    )
    full_low_at_60 = RackLayer(WavetableSynth("saw"), name="ref", pan=-1.0)
    ref_buf = InstrumentRack([full_low_at_60]).render(
        [NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=110)],
        timeline=tl,
        duration_beats=1.5,
    )
    fade_l_rms = float(np.sqrt(np.mean(fade_buf.data[0].astype(np.float64) ** 2)))
    fade_r_rms = float(np.sqrt(np.mean(fade_buf.data[1].astype(np.float64) ** 2)))
    ref_l_rms = float(np.sqrt(np.mean(ref_buf.data[0].astype(np.float64) ** 2)))
    assert fade_l_rms > 1e-3 and fade_r_rms > 1e-3
    # Equal-power midpoint sin(pi/4) = sqrt(0.5) ~= 0.7071
    assert fade_l_rms / ref_l_rms == pytest.approx(np.sqrt(0.5), rel=1e-3)


def test_chain_selector_crossfade_and_mute_solo() -> None:
    tl = Timeline(bpm=120.0)
    rack = InstrumentRack(
        [
            RackLayer(
                WavetableSynth("saw"),
                name="a",
                selector_range=(0, 64),
                selector_fade=(0, 16),
                pan=-1.0,
            ),
            RackLayer(
                WavetableSynth("tri"),
                name="b",
                selector_range=(48, 127),
                selector_fade=(16, 0),
                pan=1.0,
            ),
        ]
    )
    note = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=2.0, velocity=100)]

    # Selector = 10 -> only A (left)
    rack.set_chain_selector(10.0)
    buf_a = rack.render(note, timeline=tl, duration_beats=2.0)
    assert float(np.max(np.abs(buf_a.data[0]))) > 1e-3
    assert float(np.max(np.abs(buf_a.data[1]))) < 1e-6

    # Selector = 100 -> only B (right)
    rack.set_chain_selector(100.0)
    buf_b = rack.render(note, timeline=tl, duration_beats=2.0)
    assert float(np.max(np.abs(buf_b.data[0]))) < 1e-6
    assert float(np.max(np.abs(buf_b.data[1]))) > 1e-3

    # Selector = 56 (midpoint of 48..64 crossfade) -> both L and R active
    rack.set_chain_selector(56.0)
    buf_mid = rack.render(note, timeline=tl, duration_beats=2.0)
    assert float(np.max(np.abs(buf_mid.data[0]))) > 1e-3
    assert float(np.max(np.abs(buf_mid.data[1]))) > 1e-3

    # Mute layer A -> only B sounds
    rack.get_layer("a").mute = True
    buf_mute = rack.render(note, timeline=tl, duration_beats=2.0)
    assert float(np.max(np.abs(buf_mute.data[0]))) < 1e-6
    assert float(np.max(np.abs(buf_mute.data[1]))) > 1e-3

    # Unmute A, solo A -> only A sounds
    rack.get_layer("a").mute = False
    rack.get_layer("a").solo = True
    buf_solo = rack.render(note, timeline=tl, duration_beats=2.0)
    assert float(np.max(np.abs(buf_solo.data[0]))) > 1e-3
    assert float(np.max(np.abs(buf_solo.data[1]))) < 1e-6


# ---------------------------------------------------------------------------
# 3. Per-layer MidiFXChain, per-layer FXChain, rack post FXChain, nested racks
# ---------------------------------------------------------------------------


def test_per_layer_midi_fx_and_audio_fx_isolation() -> None:
    tl = Timeline(bpm=120.0)
    note = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=2.0, velocity=100)]

    # Layer A has chord_generator MidiFX and heavy lowpass FX; Layer B is untouched.
    midi_fx_a = MidiFXChain(seed=7).chord_generator(intervals=(0, 7))
    fx_a = FXChain().lowpass(cutoff_hz=250.0)
    rack = InstrumentRack(
        [
            RackLayer(
                WavetableSynth("saw"), name="a", midi_fx=midi_fx_a, fx=fx_a, pan=-1.0
            ),
            RackLayer(WavetableSynth("saw"), name="b", pan=1.0),
        ]
    )
    buf = rack.render(note, timeline=tl, duration_beats=2.5)

    # Verify Layer B (right channel) matches a standalone un-effected WavetableSynth panned right.
    ref_b = (
        WavetableSynth("saw")
        .render(
            note,
            timeline=tl,
            duration_seconds=tl.beats_to_seconds(2.5),
            tail_seconds=0.0,
        )
        .apply_pan(1.0)
    )
    assert np.allclose(buf.data[1], ref_b.data[1], atol=1e-5)

    # Verify Layer A (left channel) differs from un-effected signal because of MidiFX + FXChain.
    ref_a = (
        WavetableSynth("saw")
        .render(
            note,
            timeline=tl,
            duration_seconds=tl.beats_to_seconds(2.5),
            tail_seconds=0.0,
        )
        .apply_pan(-1.0)
    )
    assert not np.allclose(buf.data[0], ref_a.data[0], atol=1e-2)

    # Rack-level post FXChain processes summed output.
    rack_with_post = InstrumentRack(
        [RackLayer(WavetableSynth("saw"), name="only")],
        fx=FXChain().gain(-12.0),
    )
    dry_rack = InstrumentRack([RackLayer(WavetableSynth("saw"), name="only")])
    dry_buf = dry_rack.render(note, timeline=tl, duration_beats=1.5)
    post_buf = rack_with_post.render(note, timeline=tl, duration_beats=1.5)
    assert _rms(post_buf) == pytest.approx(
        _rms(dry_buf) * 10.0 ** (-12.0 / 20.0), rel=2e-2
    )


def test_nested_instrument_rack() -> None:
    tl = Timeline(bpm=120.0)
    inner = InstrumentRack(
        [
            RackLayer(WavetableSynth("moog"), name="sub_a", pan=-0.5),
            RackLayer(WavetableSynth("tri"), name="sub_b", pan=0.5),
        ],
        name="inner_rack",
    )
    outer = InstrumentRack(
        [
            RackLayer(inner, name="nested"),
            RackLayer(Synth("pluck"), name="top_pluck", gain_db=-3.0),
        ],
        name="outer_rack",
    )
    outer.bind_macro("macro_1", "nested.chain_selector", 0.0, 127.0)
    buf = outer.render(
        [NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=100)],
        timeline=tl,
        duration_beats=1.5,
    )
    assert _rms(buf) > 1e-3


# ---------------------------------------------------------------------------
# 4. MacroBinding validation, curve math, and Session automation / MacroKnob
# ---------------------------------------------------------------------------


def test_macro_binding_validation_errors() -> None:
    rack = InstrumentRack(
        [
            RackLayer(
                WavetableSynth("moog"),
                name="pad",
                fx=FXChain().lowpass(cutoff_hz=4000.0),
            )
        ],
        name="val_rack",
    )

    with pytest.raises(ValueError, match="macro_1..macro_8|Invalid macro slot"):
        rack.bind_macro("macro_9", "pad.cutoff_hz", 200.0, 8000.0)

    with pytest.raises(ValueError, match="no layer 'missing'"):
        rack.bind_macro("macro_1", "missing.cutoff_hz", 200.0, 8000.0)

    with pytest.raises(ValueError, match="has no automatable parameter 'nonexistent'"):
        rack.bind_macro("macro_1", "pad.nonexistent", 0.0, 1.0)

    with pytest.raises(ValueError, match="FX stage 'reverb' not found"):
        rack.bind_macro("macro_1", "pad.fx:reverb:wet_level", 0.0, 1.0)

    with pytest.raises(ValueError, match="has no automatable parameter 'bogus_param'"):
        rack.bind_macro("macro_1", "pad.fx:0:bogus_param", 0.0, 1.0)

    # Binding to rack FX when rack.fx is None raises clear error.
    with pytest.raises(ValueError, match="requires an FXChain"):
        rack.bind_macro("macro_1", "fx:0:gain_db", -12.0, 0.0)


def test_macro_binding_curve_and_session_automation(tmp_path: Path) -> None:
    rack = InstrumentRack(
        [
            RackLayer(
                WavetableSynth("saw", cutoff_hz=300.0),
                name="pad",
                selector_range=(0, 80),
                selector_fade=(0, 20),
                fx=FXChain().gain(0.0),
                pan=-1.0,
            ),
            RackLayer(
                Synth("supersaw"),
                name="lead",
                selector_range=(60, 127),
                selector_fade=(20, 0),
                pan=1.0,
            ),
        ],
        name="macro_rack",
    )

    # Map macro_1 -> pad.cutoff_hz (power curve 2.0), pad.fx:0:gain_db, and lead.cutoff
    b1 = rack.bind_macro("macro_1", "pad.cutoff_hz", 300.0, 12000.0, curve=2.0)
    rack.bind_macro("macro_1", "pad.fx:0:gain_db", -12.0, 0.0)
    rack.bind_macro("macro_1", "lead.cutoff", 400.0, 10000.0)
    # Map macro_2 -> chain_selector
    rack.bind_macro("macro_2", "chain_selector", 0.0, 127.0)

    # Verify MacroRoute curve math: at v=0.5 with curve=2.0, shaped=0.25
    assert b1.map_value(0.5) == pytest.approx(300.0 + (12000.0 - 300.0) * 0.25)

    notes = [
        NoteEvent(pitch=60, start_beat=0.0, duration_beats=4.0, velocity=100),
    ]

    # 1. Session.add_automation on synth:macro_1 and synth:chain_selector
    session = Session(bpm=120.0, bars=1.0, title="Macro Auto")
    session.add_instrument_track(
        "stack", rack, pattern=Pattern(notes=notes, length_beats=4.0)
    )
    session.add_automation(
        "stack",
        "synth:macro_1",
        AutomationLane(
            points=[AutomationPoint(0.0, 0.0), AutomationPoint(4.0, 1.0)],
        ),
    )
    session.add_automation(
        "stack",
        "synth:chain_selector",
        AutomationLane(
            points=[AutomationPoint(0.0, 0.0), AutomationPoint(4.0, 127.0)],
        ),
    )
    bundle = session.render(tmp_path / "auto_out")
    auto_buf = bundle.stems["stack"]

    # First quarter (selector near 0): pad (L) dominates, lead (R) near silent
    q = auto_buf.num_samples // 4
    first_l = float(np.sqrt(np.mean(auto_buf.data[0, :q].astype(np.float64) ** 2)))
    first_r = float(np.sqrt(np.mean(auto_buf.data[1, :q].astype(np.float64) ** 2)))
    last_l = float(np.sqrt(np.mean(auto_buf.data[0, -q:].astype(np.float64) ** 2)))
    last_r = float(np.sqrt(np.mean(auto_buf.data[1, -q:].astype(np.float64) ** 2)))
    assert first_l > 1e-3
    assert first_r < first_l * 0.1
    assert last_r > 1e-3
    assert last_l < last_r * 0.1

    # 2. Session.add_macro driving synth:macro_2 (which drives chain_selector via MacroBinding)
    session2 = Session(bpm=120.0, bars=1.0, title="Session MacroKnob")
    session2.add_instrument_track(
        "stack", rack, pattern=Pattern(notes=notes, length_beats=4.0)
    )
    macro_knob = MacroKnob(
        "sweep",
        routes={"synth:macro_2": (0.0, 1.0)},
        automation=AutomationLane(
            points=[AutomationPoint(0.0, 0.0), AutomationPoint(4.0, 1.0)],
        ),
    )
    session2.add_macro(macro_knob, track="stack")
    bundle2 = session2.render(tmp_path / "macro_out")
    macro_buf = bundle2.stems["stack"]
    assert float(np.sqrt(np.mean(macro_buf.data[0, :q].astype(np.float64) ** 2))) > 1e-3
    assert (
        float(np.sqrt(np.mean(macro_buf.data[1, -q:].astype(np.float64) ** 2))) > 1e-3
    )


# ---------------------------------------------------------------------------
# 5. Preset round-trip & security allowlist guardrails
# ---------------------------------------------------------------------------


def test_instrument_rack_preset_round_trip(tmp_path: Path) -> None:
    inner = InstrumentRack(
        [RackLayer(WavetableSynth("tri", cutoff_hz=3200.0), name="sub_tri")],
        name="sub_rack",
    )
    rack = InstrumentRack(
        [
            RackLayer(
                Synth("reese_bass", params={"cutoff": 600.0}),
                name="bass",
                key_range=(0, 55),
                key_fade=(0, 4),
                velocity_range=(1, 127),
                selector_range=(0, 127),
                midi_fx=MidiFXChain(seed=11)
                .scale_quantizer(key=Key("C", "minor"))
                .velocity_processor(scale=0.95),
                fx=FXChain().lowpass(cutoff_hz=1200.0).gain(-2.0),
                gain_db=-1.5,
                pan=-0.2,
            ),
            RackLayer(
                WavetableSynth("saw", cutoff_hz=5000.0),
                name="pad",
                key_range=(52, 127),
                key_fade=(4, 0),
                velocity_range=(20, 127),
                velocity_fade=(10, 0),
                selector_range=(0, 96),
                selector_fade=(0, 16),
                midi_fx=MidiFXChain(seed=3).chord_generator(intervals=(0, 7)),
                fx=FXChain().highpass(cutoff_hz=180.0),
                gain_db=-3.0,
                pan=0.25,
            ),
            RackLayer(
                inner,
                name="nested_sub",
                key_range=(60, 127),
                selector_range=(64, 127),
                selector_fade=(16, 0),
            ),
        ],
        name="studio_stack",
        fx=FXChain().highpass(cutoff_hz=30.0).gain(-1.0),
        macros={"macro_1": 0.4, "macro_2": 0.6},
        chain_selector=32.0,
    )
    rack.bind_macro("macro_1", "bass.cutoff", 200.0, 3000.0, curve=1.5)
    rack.bind_macro("macro_1", "pad.fx:0:cutoff_hz", 120.0, 800.0)
    rack.bind_macro("macro_2", "chain_selector", 0.0, 127.0)
    rack.bind_macro("macro_2", "pad.pan", -0.5, 0.5)

    preset = preset_from_instrument(rack, name="saved_stack", tags=["layered", "rack"])
    assert preset.kind == "instrument_rack"
    assert len(preset.layers) == 3
    assert len(preset.macro_bindings) == 4

    preset_path = tmp_path / "studio_stack.json"
    save_preset(preset, preset_path)
    loaded = load_preset(preset_path)
    rebuilt = build_instrument_from_preset(loaded)
    assert isinstance(rebuilt, InstrumentRack)

    assert rebuilt.name == "saved_stack"
    assert rebuilt.chain_selector == pytest.approx(32.0)
    assert rebuilt.macros["macro_1"] == pytest.approx(0.4)
    assert rebuilt.macros["macro_2"] == pytest.approx(0.6)
    assert [layer.name for layer in rebuilt.layers] == ["bass", "pad", "nested_sub"]
    assert rebuilt.get_layer("bass").key_range == (0, 55)
    assert rebuilt.get_layer("bass").key_fade == (0.0, 4.0)
    assert rebuilt.get_layer("pad").velocity_range == (20, 127)
    assert rebuilt.get_layer("pad").velocity_fade == (10.0, 0.0)
    assert rebuilt.get_layer("pad").selector_range == (0, 96)
    assert rebuilt.get_layer("pad").selector_fade == (0.0, 16.0)
    assert isinstance(rebuilt.get_layer("nested_sub").instrument, InstrumentRack)
    assert len(rebuilt.macro_bindings) == 4
    assert rebuilt.macro_bindings[0].curve == pytest.approx(1.5)

    # Rendered audio from original and round-tripped rack must be bit-identical!
    tl = Timeline(bpm=120.0)
    notes = [
        NoteEvent(pitch=42, start_beat=0.0, duration_beats=1.5, velocity=100),
        NoteEvent(pitch=64, start_beat=0.0, duration_beats=1.5, velocity=90),
    ]
    orig_buf = rack.render(notes, timeline=tl, duration_beats=2.0)
    rebuilt_buf = rebuilt.render(notes, timeline=tl, duration_beats=2.0)
    assert _rms(orig_buf) > 1e-3
    assert np.allclose(orig_buf.data, rebuilt_buf.data, atol=1e-6)


def test_preset_rejects_custom_callables_and_disallowed_stages() -> None:
    # 1. Custom MidiFXStage callable rejected on serialization
    custom_midi = MidiFXChain().add_stage(lambda notes: notes, name="custom_fn")
    rack_custom_midi = InstrumentRack(
        [RackLayer(WavetableSynth("moog"), name="a", midi_fx=custom_midi)]
    )
    with pytest.raises(
        ValueError, match="Cannot serialize custom or unregistered MidiFXChain stage"
    ):
        preset_from_instrument(rack_custom_midi)

    # 2. Custom FXChain callable rejected on serialization
    custom_fx = FXChain().add_stage(lambda buf: buf, name="custom_fx")
    rack_custom_fx = InstrumentRack(
        [RackLayer(WavetableSynth("moog"), name="a", fx=custom_fx)]
    )
    with pytest.raises(ValueError, match="Cannot serialize unregistered FXChain stage"):
        preset_from_instrument(rack_custom_fx)

    # 3. Disallowed MidiFXStageSpec or FXStageSpec rejected on schema validation
    with pytest.raises(ValueError, match="Unknown or disallowed MidiFXChain stage"):
        MidiFXStageSpec(type="__import__", params={})

    with pytest.raises(ValueError, match="Unknown FXChain stage"):
        FXStageSpec(type="__import__", params={})

    # 4. MacroBinding cannot be instantiated with non-positive curve
    with pytest.raises(ValueError, match="curve must be > 0"):
        MacroBinding("macro_1", "a.cutoff_hz", 100.0, 5000.0, curve=0.0)

    # 5. InstrumentRack.from_preset rejects wrong PresetKind
    with pytest.raises(ValueError, match="requires kind='instrument_rack'"):
        InstrumentRack.from_preset(
            Preset(name="not_a_rack", kind="synth", instrument="supersaw")
        )


# ---------------------------------------------------------------------------
# 6. Generative & note-extending per-layer MidiFX (Wave 2 Item 14)
# ---------------------------------------------------------------------------


def test_instrument_rack_empty_input_generative_midi_fx_and_muted_layer() -> None:
    tl = Timeline(bpm=120.0)
    call_count = 0

    def _gen_notes(notes: list[NoteEvent]) -> list[NoteEvent]:
        nonlocal call_count
        call_count += 1
        return [
            *notes,
            NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=100),
            NoteEvent(pitch=67, start_beat=1.0, duration_beats=1.0, velocity=100),
        ]

    gen_fx = MidiFXChain().add_stage(_gen_notes, name="gen")
    rack = InstrumentRack(
        [RackLayer(WavetableSynth("saw"), name="gen_layer", midi_fx=gen_fx)]
    )

    # Implicit duration: empty input still renders generated notes (2 beats = 1.0s + 0.5s default release)
    buf = rack.render([], timeline=tl, tail_seconds=0.0)
    assert call_count == 1
    assert buf.duration_seconds == pytest.approx(1.5, abs=0.02)
    assert _rms(buf) > 1e-3

    # Explicit duration is respected when provided
    buf_explicit = rack.render([], timeline=tl, duration_beats=4.0, tail_seconds=0.0)
    assert buf_explicit.duration_seconds == pytest.approx(2.0, abs=0.02)
    assert _rms(buf_explicit) > 1e-3

    # Muted generative layer must not run midi_fx or produce audio
    call_count = 0
    rack.get_layer("gen_layer").mute = True
    buf_muted = rack.render([], timeline=tl, tail_seconds=0.0)
    assert call_count == 0
    assert _rms(buf_muted) == 0.0


def test_instrument_rack_note_extending_midi_fx_and_selector_automation() -> None:
    tl = Timeline(bpm=120.0)

    def _echo_note(notes: list[NoteEvent]) -> list[NoteEvent]:
        out = list(notes)
        for n in notes:
            out.append(
                NoteEvent(
                    pitch=n.pitch + 12,
                    start_beat=n.start_beat + 3.0,
                    duration_beats=1.0,
                    velocity=n.velocity,
                )
            )
        return out

    echo_fx = MidiFXChain().add_stage(_echo_note, name="echo")
    rack = InstrumentRack(
        [
            RackLayer(
                WavetableSynth("saw"),
                name="echo_a",
                midi_fx=echo_fx,
                selector_range=(0, 80),
                selector_fade=(0, 20),
                pan=-1.0,
            ),
            RackLayer(
                WavetableSynth("tri"),
                name="echo_b",
                midi_fx=echo_fx,
                selector_range=(60, 127),
                selector_fade=(20, 0),
                pan=1.0,
            ),
        ]
    )

    # Input ends at beat 1.0 (0.5s), but echo_fx extends to beat 4.0 (2.0s + 0.5s default release)
    notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=100)]
    sel_auto = {
        "chain_selector": AutomationLane(
            points=[AutomationPoint(0.0, 0.0), AutomationPoint(4.0, 127.0)]
        )
    }
    buf = rack.render(
        notes,
        timeline=tl,
        tail_seconds=0.0,
        param_automation=sel_auto,
    )
    assert buf.duration_seconds == pytest.approx(2.5, abs=0.02)

    # First beat (0..0.5s): selector near 0 -> echo_a (L) dominates
    sr = buf.sample_rate
    first_l = float(np.sqrt(np.mean(buf.data[0, : sr // 2].astype(np.float64) ** 2)))
    first_r = float(np.sqrt(np.mean(buf.data[1, : sr // 2].astype(np.float64) ** 2)))
    # Echoed beat (1.5..2.0s): echoed note fires and selector near 127 -> echo_b (R) dominates
    e0, e1 = int(1.5 * sr), int(2.0 * sr)
    last_l = float(np.sqrt(np.mean(buf.data[0, e0:e1].astype(np.float64) ** 2)))
    last_r = float(np.sqrt(np.mean(buf.data[1, e0:e1].astype(np.float64) ** 2)))
    assert first_l > 1e-3
    assert first_r < first_l * 0.1
    assert last_r > 1e-3
    assert last_l < last_r * 0.1
