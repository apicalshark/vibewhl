"""Offline deterministic unit tests for Wave 8 SWTD Audio FX, T0X1C Sequencer & V0LT Control."""

from __future__ import annotations

import numpy as np
import pytest

from vibewhl.assembly.catalog import effect_catalog, midi_fx_catalog
from vibewhl.core import (
    MidiFXChain,
    NoteEvent,
    ParameterValidationError,
    T0x1cSequencer,
    V0ltControl,
    V0ltJackConfig,
)
from vibewhl.core.aquanode_modular import AquanodeModularPatch
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.fx import (
    BANDSALAT_PRESETS,
    BLUTDRUCK_PRESETS,
    BREITWAND_PRESETS,
    DOPPELGAENGER_PRESETS,
    DRECKSCHLEUDER_PRESETS,
    DRECKSCHLEUDER_TYPES,
    ENDSTATION_PRESETS,
    FAUSTSCHLAG_PRESETS,
    FETTNAPF_PRESETS,
    GEWALTENTEILUNG_PRESETS,
    GLANZSTUECK_PRESETS,
    HELLSEHER_PRESETS,
    KARUSSELL_PRESETS,
    KLEBSTOFF_PRESETS,
    KORNKREIS_PRESETS,
    LUFTPUMPE_PRESETS,
    PUMP3_SHAPES,
    REPLIKANT_PRESETS,
    SCHATTENMANN_PRESETS,
    SCHLAFWAGEN_PRESETS,
    SCHLUCKAUF_PRESETS,
    TIEFGARAGE_PRESETS,
    TIMEZONE_ERAS,
    TUERSTEHER_PRESETS,
    WACHHUND_PRESETS,
    ZAHNARZT_PRESETS,
    BandsalatFX,
    BlutdruckFX,
    BreitwandFX,
    DoppelgaengerFX,
    DreckschleuderFX,
    EndstationFX,
    FaustschlagFX,
    FettnapfFX,
    GewaltenteilungFX,
    GlanzstueckFX,
    HellseherFX,
    KarussellFX,
    KlebstoffFX,
    KornkreisFX,
    LuftpumpeFX,
    Pump3FX,
    ReplikantFX,
    SchallRaumFX,
    SchattenmannFX,
    SchlafwagenFX,
    SchluckaufFX,
    TiefgarageFX,
    TimezoneFX,
    TuersteherFX,
    WachhundFX,
    ZahnarztFX,
)

ALL_SWTD_FX_CLASSES = [
    # Space, Time, Modulation & Color (13)
    KornkreisFX,
    SchallRaumFX,
    ReplikantFX,
    TimezoneFX,
    SchlafwagenFX,
    BandsalatFX,
    TiefgarageFX,
    BreitwandFX,
    DoppelgaengerFX,
    KarussellFX,
    SchluckaufFX,
    GlanzstueckFX,
    SchattenmannFX,
    # Dynamics, Drive, EQ, Filter, Utility & Sidechain (13)
    DreckschleuderFX,
    KlebstoffFX,
    BlutdruckFX,
    GewaltenteilungFX,
    FaustschlagFX,
    EndstationFX,
    HellseherFX,
    ZahnarztFX,
    FettnapfFX,
    WachhundFX,
    TuersteherFX,
    LuftpumpeFX,
    Pump3FX,
]


def _make_test_audio(seconds: float = 0.5) -> AudioBuffer:
    n = round(seconds * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float32) / float(SAMPLE_RATE)
    # Rich stereo test signal with percussive impulse + bass + harmonics
    env = np.exp(-3.0 * (t % 0.25)).astype(np.float32)
    left = (
        0.35 * np.sin(2.0 * np.pi * 110.0 * t)
        + 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
        + 0.15 * np.sin(2.0 * np.pi * 2400.0 * t)
    ) * env
    right = (
        0.35 * np.sin(2.0 * np.pi * 110.0 * t + 0.2)
        + 0.22 * np.sin(2.0 * np.pi * 554.37 * t)
        + 0.18 * np.sin(2.0 * np.pi * 3200.0 * t)
    ) * env
    return AudioBuffer(np.stack([left, right], axis=0).astype(np.float32))


@pytest.mark.parametrize("fx_cls", ALL_SWTD_FX_CLASSES, ids=lambda c: c.__name__)
def test_swtd_fx_contract_determinism_and_specs(fx_cls: type) -> None:
    """Every Wave 8 SWTD FX processor returns deterministic finite (2, N) float32 48 kHz AudioBuffer."""
    buf = _make_test_audio(0.35)
    fx = fx_cls()
    out1 = fx(buf)
    out2 = fx.process(buf)

    assert isinstance(out1, AudioBuffer)
    assert out1.sample_rate == SAMPLE_RATE
    assert out1.data.shape == buf.data.shape
    assert out1.data.dtype == np.float32
    assert np.all(np.isfinite(out1.data))
    assert np.max(np.abs(out1.data)) > 1e-4
    np.testing.assert_allclose(out1.data, out2.data, atol=1e-6)

    specs = fx_cls.parameter_specs()
    assert isinstance(specs, dict)
    assert len(specs) >= 5


def test_swtd_fx_registered_in_effect_catalog() -> None:
    """All 26 Wave 8 SWTD FX are registered in effect_catalog() (297 total)."""
    cat = effect_catalog()
    assert len(cat) == 297
    for cls in ALL_SWTD_FX_CLASSES:
        assert cls.__name__ in cat, f"{cls.__name__} missing from effect_catalog()"


def test_swtd_fx_presets_and_modes() -> None:
    """Factory presets and upstream modes execute cleanly for representative SWTD FX."""
    buf = _make_test_audio(0.25)

    for p in KORNKREIS_PRESETS:
        assert np.all(np.isfinite(KornkreisFX(preset=p)(buf).data))
    for p in REPLIKANT_PRESETS:
        assert np.all(np.isfinite(ReplikantFX(preset=p)(buf).data))
    for era in TIMEZONE_ERAS:
        assert np.all(np.isfinite(TimezoneFX(era=era, x_amount=0.5)(buf).data))
    for p in SCHLAFWAGEN_PRESETS:
        assert np.all(np.isfinite(SchlafwagenFX(preset=p)(buf).data))
    for p in BANDSALAT_PRESETS:
        assert np.all(np.isfinite(BandsalatFX(preset=p)(buf).data))
    for p in TIEFGARAGE_PRESETS:
        assert np.all(np.isfinite(TiefgarageFX(preset=p)(buf).data))
    for p in BREITWAND_PRESETS:
        assert np.all(np.isfinite(BreitwandFX(preset=p)(buf).data))
    for p in DOPPELGAENGER_PRESETS:
        assert np.all(np.isfinite(DoppelgaengerFX(preset=p)(buf).data))
    for p in KARUSSELL_PRESETS:
        assert np.all(np.isfinite(KarussellFX(preset=p)(buf).data))
    for p in SCHLUCKAUF_PRESETS:
        assert np.all(np.isfinite(SchluckaufFX(preset=p)(buf).data))
    for p in GLANZSTUECK_PRESETS:
        assert np.all(np.isfinite(GlanzstueckFX(preset=p)(buf).data))
    for p in SCHATTENMANN_PRESETS:
        assert np.all(np.isfinite(SchattenmannFX(preset=p)(buf).data))

    for dt in DRECKSCHLEUDER_TYPES:
        assert np.all(
            np.isfinite(DreckschleuderFX(drive_type=dt, collapse=True)(buf).data)
        )
    for p in DRECKSCHLEUDER_PRESETS:
        assert np.all(np.isfinite(DreckschleuderFX(preset=p)(buf).data))
    for p in KLEBSTOFF_PRESETS:
        assert np.all(np.isfinite(KlebstoffFX(preset=p)(buf).data))
    for p in BLUTDRUCK_PRESETS:
        assert np.all(np.isfinite(BlutdruckFX(preset=p)(buf).data))
    for p in GEWALTENTEILUNG_PRESETS:
        assert np.all(np.isfinite(GewaltenteilungFX(preset=p)(buf).data))
    for p in FAUSTSCHLAG_PRESETS:
        assert np.all(np.isfinite(FaustschlagFX(preset=p)(buf).data))
    for p in ENDSTATION_PRESETS:
        out = EndstationFX(preset=p)(buf).data
        assert np.all(np.isfinite(out))
    for p in HELLSEHER_PRESETS:
        assert np.all(np.isfinite(HellseherFX(preset=p)(buf).data))
    for p in ZAHNARZT_PRESETS:
        assert np.all(np.isfinite(ZahnarztFX(preset=p)(buf).data))
    for p in FETTNAPF_PRESETS:
        assert np.all(np.isfinite(FettnapfFX(preset=p)(buf).data))
    for p in WACHHUND_PRESETS:
        assert np.all(np.isfinite(WachhundFX(preset=p)(buf).data))
    for p in TUERSTEHER_PRESETS:
        assert np.all(np.isfinite(TuersteherFX(preset=p)(buf).data))
    for p in LUFTPUMPE_PRESETS:
        assert np.all(np.isfinite(LuftpumpeFX(preset=p)(buf).data))


def test_endstation_respects_ceiling() -> None:
    """EndstationFX brickwall limiter strictly respects ceiling_db."""
    loud = AudioBuffer(_make_test_audio(0.25).data * 3.0)
    out = EndstationFX(gain_db=6.0, ceiling_db=-3.0, dither="24bit")(loud)
    ceil_lin = 10.0 ** (-3.0 / 20.0)
    assert float(np.max(np.abs(out.data))) <= ceil_lin + 1e-4


def test_pump3_shapes_audio_and_cc_export() -> None:
    """Pump3FX ducks audio across all 5 curve shapes and exports MIDI CC events."""
    buf = _make_test_audio(0.5)
    for shape in PUMP3_SHAPES:
        fx = Pump3FX(shape=shape, depth=0.85, source="grid")
        out = fx(buf)
        assert out.data.shape == buf.data.shape
        assert np.all(np.isfinite(out.data))
        assert float(np.sqrt(np.mean(out.data**2))) < float(
            np.sqrt(np.mean(buf.data**2))
        )

    # Audio kick detector mode
    audio_fx = Pump3FX(source="audio", threshold_db=-30.0, focus_hz=150.0)
    assert np.all(np.isfinite(audio_fx.process(buf, sidechain=buf).data))

    # MIDI CC envelope export
    ccs = Pump3FX(shape="bounce", depth=0.8).generate_cc_events(total_beats=4.0, cc=7)
    assert len(ccs) == 32
    assert min(e.value for e in ccs) < max(e.value for e in ccs)


def test_swtd_fx_validation_errors() -> None:
    """Invalid parameters raise typed ParameterValidationError (never raw ValueError)."""
    with pytest.raises(ParameterValidationError):
        TimezoneFX(era="invalid_era")
    with pytest.raises(ParameterValidationError):
        DreckschleuderFX(drive_type="nonexistent")
    with pytest.raises(ParameterValidationError):
        Pump3FX(grid=(1, 0, 1))
    with pytest.raises(ParameterValidationError):
        TuersteherFX(steps=(1, 0))


def test_t0x1c_sequencer_and_midi_fx_chain() -> None:
    """T0x1cSequencer generates deterministic patterns and wires into MidiFXChain & catalog."""
    cat = midi_fx_catalog()
    assert len(cat) == 58
    assert "t0x1c" in cat

    for mode in ("mono", "chord", "poly", "drum", "euclid"):
        seq = T0x1cSequencer(mode=mode, seed=42, bars=2, ratchet=2, accumulator=2)
        ev1 = seq.generate()
        ev2 = seq.generate()
        assert len(ev1) > 0
        assert [(e.pitch, e.start_beat, e.velocity) for e in ev1] == [
            (e.pitch, e.start_beat, e.velocity) for e in ev2
        ]

    # MidiFXChain.t0x1c() integration
    seed_notes = [
        NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=100),
        NoteEvent(pitch=64, start_beat=1.0, duration_beats=1.0, velocity=95),
    ]
    chain = MidiFXChain(seed=7).t0x1c(mode="chord", chord_type="auto4")
    out_notes, _cc, _pb = chain.process(seed_notes)
    assert len(out_notes) == 8

    with pytest.raises(ParameterValidationError):
        T0x1cSequencer(mode="invalid_mode")


def test_v0lt_control_jacks_safe_arm_and_modular_compat() -> None:
    """V0ltControl renders 8 CV jacks, honors SAFE/ARM guard, and plugs into AquanodeModularPatch."""
    notes = [
        NoteEvent(pitch=48, start_beat=0.0, duration_beats=0.5, velocity=100),
        NoteEvent(pitch=60, start_beat=0.5, duration_beats=0.5, velocity=120),
    ]
    n = SAMPLE_RATE // 2

    # SAFE mode (armed=False) -> all zeros
    safe = V0ltControl(armed=False)
    safe_out = safe.render_jacks(n, notes=notes)
    assert safe_out.shape == (8, n)
    assert float(np.max(np.abs(safe_out))) == 0.0

    # Armed mode -> all 8 jacks active and finite; 1 V/Oct pitch shifts +1 V from 48 -> 60
    ctrl = V0ltControl(armed=True, root_note=48, fs_volts=10.0)
    volts = ctrl.render_jacks(n, notes=notes, normalize=False)
    assert volts.shape == (8, n)
    assert np.all(np.isfinite(volts))
    assert abs(float(volts[0, 100]) - 0.0) < 1e-4
    assert abs(float(volts[0, n - 100]) - 1.0) < 1e-4
    assert float(np.max(volts[1])) > 0.5  # gate
    assert float(np.max(volts[2])) > 0.5  # trig
    assert float(np.max(volts[4])) > 0.5  # clock
    assert float(np.max(np.abs(volts[6]))) > 0.5  # LFO

    # Direct compatibility with AquanodeModularPatch CV interface
    cv = ctrl.generate(1024, jack=6, notes=notes)
    assert cv.shape == (1024,)
    assert cv.dtype == np.float32
    patch = AquanodeModularPatch()
    patch.add_node(
        "volt_lfo",
        lambda _ins, ns, _pos, _sr, _p: ctrl.generate(ns, jack=6),
        signal_kind="cv",
    )
    patch.add_node(
        "osc",
        lambda ins, _ns, _pos, _sr, _p: np.stack(
            [ins["cv"] * 0.5, ins["cv"] * 0.5], axis=0
        ).astype(np.float32),
        signal_kind="audio",
    )
    patch.connect("volt_lfo", "osc", dst_port="cv", signal_kind="cv")
    rendered = patch.render(2048, output_node="osc")
    assert isinstance(rendered, AudioBuffer)
    assert rendered.data.shape == (2, 2048)
    assert np.all(np.isfinite(rendered.data))

    with pytest.raises(ParameterValidationError):
        V0ltJackConfig(mode="invalid_mode")
