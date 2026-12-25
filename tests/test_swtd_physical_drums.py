"""Offline deterministic unit tests for all 26 SWTD Audio physical & drum engines (Wave 6)."""

from __future__ import annotations

import numpy as np
import pytest

from vibewhl.assembly.catalog import instrument_catalog
from vibewhl.core.buffer import SAMPLE_RATE
from vibewhl.core.errors import ParameterValidationError
from vibewhl.core.timeline import NoteEvent, Timeline
from vibewhl.instruments import (
    DAMPF_PRESETS,
    DAUERWELLE_KITS,
    DICHT_PRESETS,
    DRUMFRUIT_KITS,
    FLUEGELSCHLAG_PRESETS,
    FRANZBAER_PRESETS,
    GRAIN_PIANO_PRESETS,
    HD0815_PRESETS,
    HEILANDZACK_PULLS,
    HEILIGS_BLECHLE_VOICES,
    HEISSE_LUFT_VOICES,
    HEXENKESSEL_KITS,
    NACHTEULE_PRESETS,
    PEQUOD_PRESETS,
    PUSTEKUCHEN_INSTRUMENTS,
    SAITENSPRUNG_MODES,
    SANDMAN_MODES,
    T000R_MODES,
    TRAUERKLOSS_MAQAMS,
    WUESTENWIND_MAQAMS,
    CollapseDrumSynth,
    DampfDrumSynth,
    DauerwelleDrumSynth,
    DichtDrumSynth,
    DrumfruitSynth,
    EndegelaendeDrumSynth,
    FluegelschlagSynth,
    GrainPianoSynth,
    HD0815DrumSynth,
    HeilandzackSynth,
    HeiligsBlechleSynth,
    HeisseLuftSynth,
    HerzrasenDrumSynth,
    HexenkesselDrumSynth,
    HexerDrumSynth,
    MFFranzbrDrumSynth,
    NachteuleSynth,
    PequodSynth,
    Pilsner23DrumSynth,
    PustekuchenSynth,
    SaitensprungSynth,
    SandmanSynth,
    SixMachinesDrumSynth,
    T000RDrumSynth,
    TrauerklossSynth,
    WuestenwindSynth,
)

PHYSICAL_CLASSES = (
    PequodSynth,
    HeisseLuftSynth,
    HeiligsBlechleSynth,
    HeilandzackSynth,
    FluegelschlagSynth,
    PustekuchenSynth,
    NachteuleSynth,
    GrainPianoSynth,
    SaitensprungSynth,
    WuestenwindSynth,
    TrauerklossSynth,
    SandmanSynth,
)

DRUM_CLASSES = (
    DichtDrumSynth,
    HexerDrumSynth,
    MFFranzbrDrumSynth,
    CollapseDrumSynth,
    DrumfruitSynth,
    HexenkesselDrumSynth,
    HD0815DrumSynth,
    DampfDrumSynth,
    Pilsner23DrumSynth,
    T000RDrumSynth,
    HerzrasenDrumSynth,
    EndegelaendeDrumSynth,
    DauerwelleDrumSynth,
    SixMachinesDrumSynth,
)

ALL_26_CLASSES = PHYSICAL_CLASSES + DRUM_CLASSES


def _melody_notes() -> list[NoteEvent]:
    return [
        NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=100),
        NoteEvent(pitch=64, start_beat=0.5, duration_beats=0.5, velocity=92),
    ]


def _drum_notes() -> list[NoteEvent]:
    return [
        NoteEvent(pitch=36, start_beat=0.0, duration_beats=0.25, velocity=115),
        NoteEvent(pitch=42, start_beat=0.25, duration_beats=0.25, velocity=95),
        NoteEvent(pitch=38, start_beat=0.5, duration_beats=0.25, velocity=110),
        NoteEvent(pitch=46, start_beat=0.75, duration_beats=0.25, velocity=100),
    ]


@pytest.mark.parametrize("cls", ALL_26_CLASSES, ids=lambda c: c.__name__)
def test_swtd_engine_contract_and_determinism(cls: type) -> None:
    tl = Timeline(bpm=120.0)
    notes = _drum_notes() if cls in DRUM_CLASSES else _melody_notes()
    inst1 = cls(seed=123)
    inst2 = cls(seed=123)

    buf1 = inst1.render(notes, timeline=tl, tail_seconds=0.25)
    buf2 = inst2.render(notes, timeline=tl, tail_seconds=0.25)

    assert buf1.sample_rate == SAMPLE_RATE
    assert buf1.data.dtype == np.float32
    assert buf1.data.ndim == 2 and buf1.data.shape[0] == 2
    assert buf1.data.shape[1] > 1000
    assert np.all(np.isfinite(buf1.data))
    rms = float(np.sqrt(np.mean(buf1.data.astype(np.float64) ** 2)))
    assert rms > 1e-4, f"{cls.__name__} rendered near-silent output (rms={rms})"
    np.testing.assert_array_equal(buf1.data, buf2.data)

    specs = inst1.parameter_specs()
    assert len(specs) >= 2
    assert "gain" in specs


def test_swtd_physical_presets_and_parameter_sensitivity() -> None:
    tl = Timeline(bpm=120.0)
    notes = _melody_notes()

    # Verify representative preset/mode switches change audio output
    pairs = [
        (PequodSynth(preset=PEQUOD_PRESETS[0]), PequodSynth(preset=PEQUOD_PRESETS[-1])),
        (
            HeisseLuftSynth(voice=HEISSE_LUFT_VOICES[0]),
            HeisseLuftSynth(voice=HEISSE_LUFT_VOICES[-1]),
        ),
        (
            HeiligsBlechleSynth(voice=HEILIGS_BLECHLE_VOICES[0], mute="open"),
            HeiligsBlechleSynth(voice=HEILIGS_BLECHLE_VOICES[0], mute="harmon"),
        ),
        (
            HeilandzackSynth(pull=HEILANDZACK_PULLS[0]),
            HeilandzackSynth(pull=HEILANDZACK_PULLS[-1]),
        ),
        (
            FluegelschlagSynth(preset=FLUEGELSCHLAG_PRESETS[0]),
            FluegelschlagSynth(preset="felt"),
        ),
        (
            PustekuchenSynth(instrument=PUSTEKUCHEN_INSTRUMENTS[0]),
            PustekuchenSynth(instrument="deep_choir"),
        ),
        (
            NachteuleSynth(preset=NACHTEULE_PRESETS[0]),
            NachteuleSynth(preset="night_shift"),
        ),
        (
            GrainPianoSynth(preset=GRAIN_PIANO_PRESETS[0], melt=0.0),
            GrainPianoSynth(preset=GRAIN_PIANO_PRESETS[-1], melt=0.8),
        ),
        (
            SaitensprungSynth(mode=SAITENSPRUNG_MODES[0]),
            SaitensprungSynth(mode=SAITENSPRUNG_MODES[-1]),
        ),
        (
            WuestenwindSynth(maqam=WUESTENWIND_MAQAMS[0]),
            WuestenwindSynth(maqam="hijaz", bass_register=True),
        ),
        (
            TrauerklossSynth(maqam=TRAUERKLOSS_MAQAMS[1], dam_level=0.0),
            TrauerklossSynth(maqam=TRAUERKLOSS_MAQAMS[2], dam_level=0.6),
        ),
        (SandmanSynth(mode=SANDMAN_MODES[0]), SandmanSynth(mode=SANDMAN_MODES[-1])),
    ]
    for a, b in pairs:
        ba = a.render(notes, timeline=tl, tail_seconds=0.2)
        bb = b.render(notes, timeline=tl, tail_seconds=0.2)
        n = min(ba.data.shape[1], bb.data.shape[1])
        assert not np.allclose(ba.data[:, :n], bb.data[:, :n]), (
            f"{type(a).__name__} presets identical"
        )


def test_swtd_drum_presets_and_hat_choke() -> None:
    tl = Timeline(bpm=120.0)
    notes = _drum_notes()

    pairs = [
        (
            DichtDrumSynth(preset=DICHT_PRESETS[0]),
            DichtDrumSynth(preset=DICHT_PRESETS[-1]),
        ),
        (
            HexerDrumSynth(engine="drum", dj_filter=0.0),
            HexerDrumSynth(engine="modal", dj_filter=-0.5),
        ),
        (
            MFFranzbrDrumSynth(preset=FRANZBAER_PRESETS[0]),
            MFFranzbrDrumSynth(preset="industrial"),
        ),
        (
            CollapseDrumSynth(mass=0.2, stiffness=0.8),
            CollapseDrumSynth(mass=0.9, stiffness=0.2),
        ),
        (
            DrumfruitSynth(kit=DRUMFRUIT_KITS[0], color=False),
            DrumfruitSynth(kit="gabber_fly", color=True),
        ),
        (
            HexenkesselDrumSynth(kit=HEXENKESSEL_KITS[0]),
            HexenkesselDrumSynth(kit="gabberhexe"),
        ),
        (
            HD0815DrumSynth(preset=HD0815_PRESETS[0]),
            HD0815DrumSynth(preset="drone_field"),
        ),
        (
            DampfDrumSynth(preset=DAMPF_PRESETS[0], frankenstein=False),
            DampfDrumSynth(preset="breakcore", frankenstein=True),
        ),
        (
            Pilsner23DrumSynth(warp=0.1, drive=0.2),
            Pilsner23DrumSynth(warp=0.9, drive=0.9),
        ),
        (T000RDrumSynth(mode=T000R_MODES[0]), T000RDrumSynth(mode="digital")),
        (
            HerzrasenDrumSynth(overdrive=0.1, filter_cutoff_hz=12000.0),
            HerzrasenDrumSynth(overdrive=0.9, filter_cutoff_hz=1800.0),
        ),
        (
            EndegelaendeDrumSynth(digital_grit=0.0),
            EndegelaendeDrumSynth(digital_grit=0.95),
        ),
        (
            DauerwelleDrumSynth(kit=DAUERWELLE_KITS[0], gate_mix=0.0),
            DauerwelleDrumSynth(kit="neon_highway", gate_mix=0.8),
        ),
        (
            SixMachinesDrumSynth(sat_mode="warm", kick_fold=0.0),
            SixMachinesDrumSynth(sat_mode="grit", kick_fold=0.9),
        ),
    ]
    for a, b in pairs:
        ba = a.render(notes, timeline=tl, tail_seconds=0.2)
        bb = b.render(notes, timeline=tl, tail_seconds=0.2)
        n = min(ba.data.shape[1], bb.data.shape[1])
        assert not np.allclose(ba.data[:, :n], bb.data[:, :n]), (
            f"{type(a).__name__} presets identical"
        )

    # Verify closed hat (42) chokes open hat (46) in Hexenkessel excl vs indep mode
    choke_notes = [
        NoteEvent(pitch=46, start_beat=0.0, duration_beats=0.5, velocity=110),
        NoteEvent(pitch=42, start_beat=0.125, duration_beats=0.125, velocity=110),
    ]
    b_excl = HexenkesselDrumSynth(hh_mode="excl", seed=7).render(
        choke_notes, timeline=tl, tail_seconds=0.35
    )
    b_indep = HexenkesselDrumSynth(hh_mode="indep", seed=7).render(
        choke_notes, timeline=tl, tail_seconds=0.35
    )
    # After 120ms, choked open hat has much lower tail energy than independent open hat
    tail_idx = int(0.18 * SAMPLE_RATE)
    e_excl = float(np.mean(b_excl.data[:, tail_idx:] ** 2))
    e_indep = float(np.mean(b_indep.data[:, tail_idx:] ** 2))
    assert e_excl < e_indep * 0.5


def test_swtd_invalid_choices_raise_typed_error() -> None:
    with pytest.raises(ParameterValidationError):
        PequodSynth(preset="nonexistent_preset")
    with pytest.raises(ParameterValidationError):
        DrumfruitSynth(kit="nonexistent_kit")
    with pytest.raises(ParameterValidationError):
        HexenkesselDrumSynth(hh_mode="bogus_mode")


def test_swtd_all_26_registered_in_instrument_catalog() -> None:
    cat = instrument_catalog()
    assert len(cat) >= 139
    for cls in ALL_26_CLASSES:
        name = cls.__name__
        assert name in cat, f"{name} missing from instrument_catalog()"
        assert cat[name]["kind"] == "instrument"
        assert cat[name]["engine"] == "python"
        assert "parameter_specs" in cat[name]


def test_swtd_harmonic_series_kernels_jit_fallback_and_synth_parity() -> None:
    """Shared harmonic-series kernels match float64 reference in JIT & fallback modes."""
    from vibewhl.core.dsp import (
        _harmonic_series_power_weights_kernel,
        synth_harmonic_series_from_phase,
        synth_harmonic_series_power_weights,
    )

    n = 4096
    t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
    ph = 2.0 * np.pi * 220.0 * t + 0.1 * np.sin(2.0 * np.pi * 5.0 * t)
    exponents = np.linspace(1.2, 0.85, n, dtype=np.float64)
    scale_w = np.ones(12, dtype=np.float64)
    scale_w[2] = 1.18

    jit_out = synth_harmonic_series_power_weights(ph, exponents, scale_w)
    py_out = _harmonic_series_power_weights_kernel(ph, exponents, scale_w)
    ref = np.zeros(n, dtype=np.float64)
    for k in range(1, scale_w.size + 1):
        ref += (scale_w[k - 1] / (float(k) ** exponents)) * np.sin(k * ph)

    assert jit_out.dtype == np.float32
    assert py_out.dtype == np.float32
    assert np.all(np.isfinite(jit_out))
    assert float(np.max(np.abs(jit_out - ref.astype(np.float32)))) < 1e-4
    assert float(np.max(np.abs(py_out - ref.astype(np.float32)))) < 1e-4

    # PustekuchenSynth phase-shifted harmonic series matches sin(k * ph + 0.1 * k)
    weights = np.array([1.0 / (k**1.1) for k in range(1, 15)], dtype=np.float64)
    pk_out = synth_harmonic_series_from_phase(ph + 0.1, weights)
    pk_ref = np.zeros(n, dtype=np.float64)
    for k in range(1, weights.size + 1):
        pk_ref += weights[k - 1] * np.sin(k * ph + 0.1 * k)
    assert float(np.max(np.abs(pk_out - pk_ref.astype(np.float32)))) < 1e-4

    # Render sanity & determinism for ensemble brass and woodwind
    tl = Timeline(bpm=120.0)
    notes = _melody_notes()
    hb = HeiligsBlechleSynth(voice="trumpet", ensemble=3, seed=11)
    b1 = hb.render(notes, timeline=tl, tail_seconds=0.2)
    b2 = hb.render(notes, timeline=tl, tail_seconds=0.2)
    assert np.array_equal(b1.data, b2.data)
    assert float(np.max(np.abs(b1.data))) > 0.01

    pk = PustekuchenSynth(instrument="oboe", seed=11)
    p1 = pk.render(notes, timeline=tl, tail_seconds=0.2)
    p2 = pk.render(notes, timeline=tl, tail_seconds=0.2)
    assert np.array_equal(p1.data, p2.data)
    assert float(np.max(np.abs(p1.data))) > 0.01
