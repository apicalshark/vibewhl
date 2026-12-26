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
    """All 26 Wave 8 SWTD FX are registered in effect_catalog() (298 active)."""
    cat = effect_catalog()
    assert len(cat) == 298
    assert "channel_utility" not in cat
    assert "channel_utility" in effect_catalog(include_deprecated=True)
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
    stage_entries = {k: v for k, v in cat.items() if v.get("kind") == "midi_fx_stage"}
    assert len(stage_entries) == 58
    assert "MidiFXRack" in cat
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


def test_zahnarzt_attack_release_smoothing_and_steady_tone_sidebands() -> None:
    """ZahnarztFX honors attack_ms/release_ms on tone bursts and keeps steady 5 kHz sidebands < -40 dBc."""
    sr = SAMPLE_RATE
    n = sr  # 1.0 s
    t = np.arange(n, dtype=np.float64) / sr
    # Tone burst of 5 kHz resonance from 0.15s to 0.45s over low-level pink-ish bed
    rng = np.random.default_rng(7)
    bed = (0.02 * rng.standard_normal(n)).astype(np.float64)
    burst_mask = (t >= 0.15) & (t < 0.45)
    sig = bed + np.where(burst_mask, 0.5 * np.sin(2.0 * np.pi * 5000.0 * t), 0.0)
    buf = AudioBuffer(np.vstack([sig, sig]).astype(np.float32))

    fast = ZahnarztFX(
        depth=0.9,
        sharpness=0.7,
        flow_hz=1000.0,
        fhigh_hz=10000.0,
        attack_ms=1.0,
        release_ms=20.0,
    ).process(buf)
    slow = ZahnarztFX(
        depth=0.9,
        sharpness=0.7,
        flow_hz=1000.0,
        fhigh_hz=10000.0,
        attack_ms=90.0,
        release_ms=500.0,
    ).process(buf)
    assert np.all(np.isfinite(fast.data))
    assert np.all(np.isfinite(slow.data))

    # During early attack (0.15s..0.19s), slow attack suppresses less than fast attack
    att_slice = slice(round(0.15 * sr), round(0.19 * sr))
    rms_fast_att = float(np.sqrt(np.mean(fast.data[:, att_slice] ** 2)))
    rms_slow_att = float(np.sqrt(np.mean(slow.data[:, att_slice] ** 2)))
    assert rms_slow_att > rms_fast_att * 1.05

    # Unity check when depth==0, deess==0
    unity = ZahnarztFX(depth=0.0, deess=0.0).process(buf)
    np.testing.assert_allclose(unity.data, buf.data, atol=1e-4)

    # Steady 5 kHz tone: sidebands outside +/-100 Hz stay well below -40 dBc
    steady = (0.5 * np.sin(2.0 * np.pi * 5000.0 * t)).astype(np.float32)
    steady_out = ZahnarztFX(
        depth=0.8, sharpness=0.6, attack_ms=8.0, release_ms=90.0
    ).process(AudioBuffer(np.vstack([steady, steady])))
    mid = steady_out.data[0, round(0.25 * sr) : round(0.85 * sr)].astype(np.float64)
    win = np.hanning(mid.size)
    spec = np.abs(np.fft.rfft(mid * win)) ** 2
    freqs = np.fft.rfftfreq(mid.size, d=1.0 / sr)
    carrier_e = float(np.sum(spec[np.abs(freqs - 5000.0) <= 100.0]))
    sideband_e = float(np.sum(spec[np.abs(freqs - 5000.0) > 100.0]))
    sideband_dbc = 10.0 * np.log10(max(sideband_e, 1e-30) / max(carrier_e, 1e-30))
    assert sideband_dbc < -40.0, (
        f"Expected ZahnarztFX steady 5 kHz sidebands < -40 dBc, got {sideband_dbc:.2f} dBc"
    )


def test_timezone_chrom_causal_and_dive_cubic_interpolation() -> None:
    """TimezoneFX chrom era has zero pre-echo before late impulse and dive avoids nearest-neighbor aliasing."""
    sr = SAMPLE_RATE
    n = sr  # 1.0 s
    # Late impulse at 0.90s -> circular np.roll(step=0.03s) would wrap energy to t=0..0.03s
    imp = np.zeros((2, n), dtype=np.float32)
    imp_idx = round(0.90 * sr)
    imp[:, imp_idx] = 0.8
    out = TimezoneFX(
        era="chrom", x_amount=0.9, mix=1.0, decay=0.6, predelay=0.0, echo=0.0
    ).process(AudioBuffer(imp))
    assert np.all(np.isfinite(out.data))
    # Strictly zero circular wraparound energy in the first 0.50s (where np.roll wrapped)
    far_pre_peak = float(np.max(np.abs(out.data[:, : round(0.50 * sr)])))
    assert far_pre_peak == 0.0, (
        f"Expected strictly zero circular wraparound pre-echo, got {far_pre_peak}"
    )
    pre_peak = float(np.max(np.abs(out.data[:, : imp_idx - 10])))
    assert pre_peak < 1e-5, (
        f"Expected causal pre-impulse floor < -100 dB, got {pre_peak}"
    )

    # Dive on a 5 kHz tone: Catmull-Rom cubic keeps high-frequency aliasing (> 9 kHz) low
    t = np.arange(n, dtype=np.float64) / sr
    tone = (0.15 * np.sin(2.0 * np.pi * 5000.0 * t)).astype(np.float32)
    dive_out = TimezoneFX(
        era="klar", dive=True, mix=1.0, decay=0.5, high=0.9, low=0.5, mod=0.0
    ).process(AudioBuffer(np.vstack([tone, tone])))
    assert np.all(np.isfinite(dive_out.data))
    seg = dive_out.data[0, round(0.1 * sr) : round(0.8 * sr)].astype(np.float64)
    spec = np.abs(np.fft.rfft(seg * np.hanning(seg.size))) ** 2
    freqs = np.fft.rfftfreq(seg.size, d=1.0 / sr)
    # 5 kHz diving down sweeps below 5 kHz; energy above 9 kHz is interpolation aliasing
    sig_e = float(np.sum(spec[(freqs >= 500.0) & (freqs <= 6000.0)]))
    alias_e = float(np.sum(spec[freqs >= 9000.0]))
    alias_dbc = 10.0 * np.log10(max(alias_e, 1e-30) / max(sig_e, 1e-30))
    assert alias_dbc < -45.0, (
        f"Expected TimezoneFX dive aliasing < -45 dBc, got {alias_dbc:.2f} dBc"
    )


def test_karussell_fx_phaser_allpass_parity_and_determinism() -> None:
    """Item 22: KarussellFX cascaded_allpass1_modulated phaser matches _allpass1 recurrence and is deterministic."""
    from vibewhl.fx.swtd_fx_space_color import KarussellFX, _allpass1

    sr = 48000
    n = 4096
    t = np.arange(n, dtype=np.float32) / np.float32(sr)
    sig = (
        0.35 * np.sin(2.0 * np.pi * 330.0 * t) + 0.25 * np.sin(2.0 * np.pi * 880.0 * t)
    ).astype(np.float32)
    buf = AudioBuffer(np.vstack([sig, sig * np.float32(0.8)]))

    # Pure phaser (zero flanger, zero feedback, zero deptha -> constant fc = 180 Hz)
    fx = KarussellFX(
        speeda_hz=0.31,
        deptha=0.0,
        phaser=1.0,
        feedback=0.0,
        flanger=0.0,
        mix=1.0,
    )
    out1 = fx.process(buf)
    out2 = fx.process(buf)
    assert np.array_equal(out1.data, out2.data)
    assert out1.data.dtype == np.float32
    assert np.all(np.isfinite(out1.data))

    # Compare against 4-stage _allpass1 reference at constant fc = 180 Hz + 4x tanh stage
    from vibewhl.core.dsp import oversampled_process

    ref = buf.data.astype(np.float32).copy()
    for ch in range(2):
        y = ref[ch].copy()
        for _ in range(4):
            y = _allpass1(y, 180.0, sr)
        ref[ch] = ((ref[ch] + y) * 0.65).astype(np.float32)
    ref = oversampled_process(ref, lambda up: np.tanh(up), oversample=4, sample_rate=sr)
    assert float(np.max(np.abs(out1.data - ref))) < 1e-4

    # Modulated stereo phaser with feedback and presets are deterministic and finite
    for preset in ("sunday_ride", "jet_over_the_fair"):
        mod_fx = KarussellFX(preset=preset)
        m1 = mod_fx.process(buf)
        m2 = mod_fx.process(buf)
        assert np.array_equal(m1.data, m2.data)
        assert np.all(np.isfinite(m1.data))
        assert not np.allclose(m1.data[0], m1.data[1])
