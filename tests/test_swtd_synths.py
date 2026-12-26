"""Offline deterministic unit tests for all 51 SWTD Audio synthesizers (Wave 7)."""

from __future__ import annotations

import numpy as np
import pytest

from vibewhl.assembly.catalog import instrument_catalog
from vibewhl.core.buffer import SAMPLE_RATE
from vibewhl.core.errors import ParameterValidationError
from vibewhl.core.timeline import NoteEvent, Timeline
from vibewhl.instruments import (
    AR5CH_PRESETS,
    BA55_FILTER_MODES,
    BA55_PRESETS,
    BRUTKASTEN_PRESETS,
    CHORD_RUN_SOUNDS,
    CRUISE_PRESETS,
    CRUISE_ROUTINGS,
    DIGGATONI_FILTERS,
    DIGGATONI_MACHINES,
    DIGGATONI_PRESETS,
    DOPPELKOPF_MODES,
    DOPPELKOPF_PRESETS,
    DR34MLESS_PRESETS,
    DROHNE_MODES,
    DROHNE_PRESETS,
    F1VE_PRESETS,
    FIKH_ALGORITHMS,
    FR4NKY_PRESETS,
    GALA_SH1T_PRESETS,
    GARGOYLE_CHIPS,
    GELENKBUSFAHRER_PRESETS,
    HARTERMIST_PRESETS,
    HEULSUSE_PRESETS,
    HOLYMOLY_PRESETS,
    HOLZWEG_ORDERS,
    HOLZWEG_PRESETS,
    HYDRATE_MUTATORS,
    HYDRATE_PRESETS,
    INSERT_COIN_SOUNDS,
    JD_NEIN_PRESETS,
    KIRRE_PRESETS,
    KONSEQUENT37_PRESETS,
    MATRATZE_FILTER_MODES,
    MATRATZE_PRESETS,
    MONSUN_PRESETS,
    OASE_PRESETS,
    OBERBUERGERMEISTER_PRESETS,
    OFFWORLD_PRESETS,
    PAPAGEI_PRESETS,
    PIPAPO_PRESETS,
    PONYHOF_PRESETS,
    PROBLEM6_PRESETS,
    PROBLEM10_PRESETS,
    PROBLEM10_REVS,
    PROBLEM12_PRESETS,
    REEVES_PRESETS,
    SAUNA_PRESETS,
    SCHULTZ_PRESETS,
    SOLARIUM23A_PRESETS,
    STABLO9000_PRESETS,
    STRANGER_PRESETS,
    SUEDPOL1A_CONFIGS,
    SUEDPOL1A_PRESETS,
    SUPER_GEMEIN_PRESETS,
    SUPERLOVA_PRESETS,
    TREEGONE_FILTERS,
    TREEGONE_PRESETS,
    UBOOT_PRESETS,
    ULIS_DMNA_PRESETS,
    UNFASSBAR_MODES,
    UNFASSBAR_PRESETS,
    VORSPIEL_MULTI_MODES,
    VORSPIEL_PRESETS,
    YR1998_PRESETS,
    Ar5chSynth,
    Ba55Synth,
    BrutkastenSynth,
    ChordRunSynth,
    CruiseSynth,
    DiggatoniSynth,
    DoppelkopfSynth,
    Dr34mlessSynth,
    DrohneSynth,
    F1veSynth,
    FikhStSynth,
    Fr4nkySynth,
    GalaSh1tSynth,
    GargoyleSynth,
    GelenkbusfahrerSynth,
    HartermistSynth,
    HeulsuseSynth,
    HolymolySynth,
    HolzwegSynth,
    HydrateSynth,
    InsertCoinSynth,
    JdNeinSynth,
    KirreSynth,
    Konsequent37Synth,
    MatratzeSynth,
    MonsunSynth,
    OaseSynth,
    OberbuergermeisterSynth,
    OffworldSynth,
    PapageiSynth,
    PipapoSynth,
    PonyhofSynth,
    Problem6Synth,
    Problem10Synth,
    Problem12Synth,
    ReevesSynth,
    SaunaSynth,
    SchultzSynth,
    Solarium23ASynth,
    Stablo9000Synth,
    StrangerSynth,
    Suedpol1ASynth,
    SuperGemeinSynth,
    SuperlovaSynth,
    SzpiegSynth,
    TreegoneSynth,
    UBootSynth,
    UlisDmnaSynth,
    UnfassbarMSynth,
    VorspielSynth,
    Yr1998Synth,
)

ANALOG_CLASSES = (
    PapageiSynth,
    VorspielSynth,
    Ar5chSynth,
    HeulsuseSynth,
    GargoyleSynth,
    Ba55Synth,
    OberbuergermeisterSynth,
    DoppelkopfSynth,
    BrutkastenSynth,
    PonyhofSynth,
    Stablo9000Synth,
    DiggatoniSynth,
    SzpiegSynth,
    GelenkbusfahrerSynth,
    Fr4nkySynth,
    MatratzeSynth,
    Problem6Synth,
)

POLY_CLASSES = (
    CruiseSynth,
    Solarium23ASynth,
    SaunaSynth,
    DrohneSynth,
    HolzwegSynth,
    UBootSynth,
    Suedpol1ASynth,
    ReevesSynth,
    F1veSynth,
    PipapoSynth,
    GalaSh1tSynth,
    HolymolySynth,
    TreegoneSynth,
    HydrateSynth,
    HartermistSynth,
    Konsequent37Synth,
    UlisDmnaSynth,
)

DIGITAL_CLASSES = (
    FikhStSynth,
    JdNeinSynth,
    Dr34mlessSynth,
    SchultzSynth,
    Problem10Synth,
    Problem12Synth,
    UnfassbarMSynth,
    SuperGemeinSynth,
    SuperlovaSynth,
    KirreSynth,
    Yr1998Synth,
    OaseSynth,
    MonsunSynth,
    OffworldSynth,
    StrangerSynth,
    InsertCoinSynth,
    ChordRunSynth,
)

ALL_51_CLASSES = ANALOG_CLASSES + POLY_CLASSES + DIGITAL_CLASSES


def _synth_notes() -> list[NoteEvent]:
    return [
        NoteEvent(pitch=48, start_beat=0.0, duration_beats=0.5, velocity=105),
        NoteEvent(pitch=60, start_beat=0.5, duration_beats=0.5, velocity=96),
        NoteEvent(pitch=67, start_beat=0.5, duration_beats=0.5, velocity=90),
    ]


@pytest.mark.parametrize("cls", ALL_51_CLASSES, ids=lambda c: c.__name__)
def test_swtd_synth_contract_and_determinism(cls: type) -> None:
    tl = Timeline(bpm=120.0)
    notes = _synth_notes()
    inst1 = cls(seed=42)
    inst2 = cls(seed=42)

    buf1 = inst1.render(notes, timeline=tl, tail_seconds=0.25)
    buf2 = inst2.render(notes, timeline=tl, tail_seconds=0.25)

    assert buf1.sample_rate == SAMPLE_RATE
    assert buf1.data.dtype == np.float32
    assert buf1.data.ndim == 2 and buf1.data.shape[0] == 2
    assert buf1.data.shape[1] > 1000
    assert np.all(np.isfinite(buf1.data))
    peak = float(np.max(np.abs(buf1.data)))
    rms = float(np.sqrt(np.mean(buf1.data.astype(np.float64) ** 2)))
    assert peak <= 1.001, f"{cls.__name__} clipped above 1.0 (peak={peak})"
    assert rms > 1e-4, f"{cls.__name__} rendered near-silent output (rms={rms})"
    np.testing.assert_array_equal(buf1.data, buf2.data)

    specs = inst1.parameter_specs()
    assert len(specs) >= 2
    assert "gain" in specs


def test_swtd_analog_presets_and_modes() -> None:
    tl = Timeline(bpm=120.0)
    notes = _synth_notes()

    pairs = [
        (
            PapageiSynth(preset=PAPAGEI_PRESETS[0]),
            PapageiSynth(preset=PAPAGEI_PRESETS[-1]),
        ),
        (
            VorspielSynth(
                preset=VORSPIEL_PRESETS[0], multi_mode=VORSPIEL_MULTI_MODES[0]
            ),
            VorspielSynth(
                preset=VORSPIEL_PRESETS[-1], multi_mode=VORSPIEL_MULTI_MODES[1]
            ),
        ),
        (Ar5chSynth(preset=AR5CH_PRESETS[0]), Ar5chSynth(preset=AR5CH_PRESETS[-1])),
        (
            HeulsuseSynth(preset=HEULSUSE_PRESETS[0]),
            HeulsuseSynth(preset=HEULSUSE_PRESETS[-1]),
        ),
        (
            GargoyleSynth(chip_a=GARGOYLE_CHIPS[0], chip_b=GARGOYLE_CHIPS[1]),
            GargoyleSynth(chip_a=GARGOYLE_CHIPS[-2], chip_b=GARGOYLE_CHIPS[-1]),
        ),
        (
            Ba55Synth(preset=BA55_PRESETS[0], filter_mode=BA55_FILTER_MODES[0]),
            Ba55Synth(preset=BA55_PRESETS[-1], filter_mode=BA55_FILTER_MODES[1]),
        ),
        (
            OberbuergermeisterSynth(preset=OBERBUERGERMEISTER_PRESETS[0]),
            OberbuergermeisterSynth(preset=OBERBUERGERMEISTER_PRESETS[-1]),
        ),
        (
            DoppelkopfSynth(preset=DOPPELKOPF_PRESETS[0], mode=DOPPELKOPF_MODES[0]),
            DoppelkopfSynth(preset=DOPPELKOPF_PRESETS[-1], mode=DOPPELKOPF_MODES[-1]),
        ),
        (
            BrutkastenSynth(preset=BRUTKASTEN_PRESETS[0]),
            BrutkastenSynth(preset=BRUTKASTEN_PRESETS[-1]),
        ),
        (
            PonyhofSynth(preset=PONYHOF_PRESETS[0]),
            PonyhofSynth(preset=PONYHOF_PRESETS[-1]),
        ),
        (
            Stablo9000Synth(preset=STABLO9000_PRESETS[0]),
            Stablo9000Synth(preset=STABLO9000_PRESETS[-1]),
        ),
        (
            DiggatoniSynth(
                preset=DIGGATONI_PRESETS[0],
                machine=DIGGATONI_MACHINES[0],
                filter_machine=DIGGATONI_FILTERS[0],
            ),
            DiggatoniSynth(
                preset=DIGGATONI_PRESETS[-1],
                machine=DIGGATONI_MACHINES[-1],
                filter_machine=DIGGATONI_FILTERS[-1],
            ),
        ),
        (SzpiegSynth(battery_charge=0.2), SzpiegSynth(battery_charge=0.95)),
        (
            GelenkbusfahrerSynth(preset=GELENKBUSFAHRER_PRESETS[0]),
            GelenkbusfahrerSynth(preset=GELENKBUSFAHRER_PRESETS[-1]),
        ),
        (Fr4nkySynth(preset=FR4NKY_PRESETS[0]), Fr4nkySynth(preset=FR4NKY_PRESETS[-1])),
        (
            MatratzeSynth(
                preset=MATRATZE_PRESETS[0], filter_mode=MATRATZE_FILTER_MODES[0]
            ),
            MatratzeSynth(
                preset=MATRATZE_PRESETS[-1], filter_mode=MATRATZE_FILTER_MODES[-1]
            ),
        ),
        (
            Problem6Synth(preset=PROBLEM6_PRESETS[0]),
            Problem6Synth(preset=PROBLEM6_PRESETS[-1]),
        ),
    ]
    for a, b in pairs:
        ba = a.render(notes, timeline=tl, tail_seconds=0.15)
        bb = b.render(notes, timeline=tl, tail_seconds=0.15)
        n = min(ba.data.shape[1], bb.data.shape[1])
        assert not np.allclose(ba.data[:, :n], bb.data[:, :n]), (
            f"{type(a).__name__} presets/modes identical"
        )


def test_swtd_poly_presets_and_modes() -> None:
    tl = Timeline(bpm=120.0)
    notes = _synth_notes()

    pairs = [
        (
            CruiseSynth(preset=CRUISE_PRESETS[0], routing=CRUISE_ROUTINGS[0]),
            CruiseSynth(preset=CRUISE_PRESETS[-1], routing=CRUISE_ROUTINGS[-1]),
        ),
        (
            Solarium23ASynth(preset=SOLARIUM23A_PRESETS[0]),
            Solarium23ASynth(preset=SOLARIUM23A_PRESETS[-1]),
        ),
        (SaunaSynth(preset=SAUNA_PRESETS[0]), SaunaSynth(preset=SAUNA_PRESETS[-1])),
        (
            DrohneSynth(preset=DROHNE_PRESETS[0], mode=DROHNE_MODES[0]),
            DrohneSynth(preset=DROHNE_PRESETS[-1], mode=DROHNE_MODES[-1]),
        ),
        (
            HolzwegSynth(preset=HOLZWEG_PRESETS[0], order=HOLZWEG_ORDERS[0]),
            HolzwegSynth(preset=HOLZWEG_PRESETS[-1], order=HOLZWEG_ORDERS[-1]),
        ),
        (UBootSynth(preset=UBOOT_PRESETS[0]), UBootSynth(preset=UBOOT_PRESETS[-1])),
        (
            Suedpol1ASynth(preset=SUEDPOL1A_PRESETS[0], config=SUEDPOL1A_CONFIGS[0]),
            Suedpol1ASynth(preset=SUEDPOL1A_PRESETS[-1], config=SUEDPOL1A_CONFIGS[-1]),
        ),
        (ReevesSynth(preset=REEVES_PRESETS[0]), ReevesSynth(preset=REEVES_PRESETS[-1])),
        (F1veSynth(preset=F1VE_PRESETS[0]), F1veSynth(preset=F1VE_PRESETS[-1])),
        (PipapoSynth(preset=PIPAPO_PRESETS[0]), PipapoSynth(preset=PIPAPO_PRESETS[-1])),
        (
            GalaSh1tSynth(preset=GALA_SH1T_PRESETS[0]),
            GalaSh1tSynth(preset=GALA_SH1T_PRESETS[-1]),
        ),
        (
            HolymolySynth(preset=HOLYMOLY_PRESETS[0]),
            HolymolySynth(preset=HOLYMOLY_PRESETS[-1]),
        ),
        (
            TreegoneSynth(preset=TREEGONE_PRESETS[0], filter_type=TREEGONE_FILTERS[0]),
            TreegoneSynth(
                preset=TREEGONE_PRESETS[-1], filter_type=TREEGONE_FILTERS[-1]
            ),
        ),
        (
            HydrateSynth(preset=HYDRATE_PRESETS[0], mutator=HYDRATE_MUTATORS[0]),
            HydrateSynth(preset=HYDRATE_PRESETS[-1], mutator=HYDRATE_MUTATORS[-1]),
        ),
        (
            HartermistSynth(preset=HARTERMIST_PRESETS[0]),
            HartermistSynth(preset=HARTERMIST_PRESETS[-1]),
        ),
        (
            Konsequent37Synth(preset=KONSEQUENT37_PRESETS[0]),
            Konsequent37Synth(preset=KONSEQUENT37_PRESETS[-1]),
        ),
        (
            UlisDmnaSynth(preset=ULIS_DMNA_PRESETS[0]),
            UlisDmnaSynth(preset=ULIS_DMNA_PRESETS[-1]),
        ),
    ]
    for a, b in pairs:
        ba = a.render(notes, timeline=tl, tail_seconds=0.15)
        bb = b.render(notes, timeline=tl, tail_seconds=0.15)
        n = min(ba.data.shape[1], bb.data.shape[1])
        assert not np.allclose(ba.data[:, :n], bb.data[:, :n]), (
            f"{type(a).__name__} presets/modes identical"
        )


def test_swtd_digital_presets_and_modes() -> None:
    tl = Timeline(bpm=120.0)
    notes = _synth_notes()

    pairs = [
        (
            FikhStSynth(algorithm=FIKH_ALGORITHMS[0]),
            FikhStSynth(algorithm=FIKH_ALGORITHMS[-1]),
        ),
        (
            JdNeinSynth(preset=JD_NEIN_PRESETS[0]),
            JdNeinSynth(preset=JD_NEIN_PRESETS[-1]),
        ),
        (
            Dr34mlessSynth(preset=DR34MLESS_PRESETS[0]),
            Dr34mlessSynth(preset=DR34MLESS_PRESETS[-1]),
        ),
        (
            SchultzSynth(preset=SCHULTZ_PRESETS[0]),
            SchultzSynth(preset=SCHULTZ_PRESETS[-1]),
        ),
        (
            Problem10Synth(preset=PROBLEM10_PRESETS[0], rev=PROBLEM10_REVS[0]),
            Problem10Synth(preset=PROBLEM10_PRESETS[-1], rev=PROBLEM10_REVS[-1]),
        ),
        (
            Problem12Synth(preset=PROBLEM12_PRESETS[0]),
            Problem12Synth(preset=PROBLEM12_PRESETS[-1]),
        ),
        (
            UnfassbarMSynth(preset=UNFASSBAR_PRESETS[0], mode=UNFASSBAR_MODES[0]),
            UnfassbarMSynth(preset=UNFASSBAR_PRESETS[-1], mode=UNFASSBAR_MODES[-1]),
        ),
        (
            SuperGemeinSynth(preset=SUPER_GEMEIN_PRESETS[0]),
            SuperGemeinSynth(preset=SUPER_GEMEIN_PRESETS[-1]),
        ),
        (
            SuperlovaSynth(preset=SUPERLOVA_PRESETS[0]),
            SuperlovaSynth(preset=SUPERLOVA_PRESETS[-1]),
        ),
        (KirreSynth(preset=KIRRE_PRESETS[0]), KirreSynth(preset=KIRRE_PRESETS[-1])),
        (Yr1998Synth(preset=YR1998_PRESETS[0]), Yr1998Synth(preset=YR1998_PRESETS[-1])),
        (OaseSynth(preset=OASE_PRESETS[0]), OaseSynth(preset=OASE_PRESETS[-1])),
        (MonsunSynth(preset=MONSUN_PRESETS[0]), MonsunSynth(preset=MONSUN_PRESETS[-1])),
        (
            OffworldSynth(preset=OFFWORLD_PRESETS[0]),
            OffworldSynth(preset=OFFWORLD_PRESETS[-1]),
        ),
        (
            StrangerSynth(preset=STRANGER_PRESETS[0]),
            StrangerSynth(preset=STRANGER_PRESETS[-1]),
        ),
        (
            InsertCoinSynth(sound=INSERT_COIN_SOUNDS[0]),
            InsertCoinSynth(sound=INSERT_COIN_SOUNDS[-1]),
        ),
        (
            ChordRunSynth(sound=CHORD_RUN_SOUNDS[0]),
            ChordRunSynth(sound=CHORD_RUN_SOUNDS[-1]),
        ),
    ]
    for a, b in pairs:
        ba = a.render(notes, timeline=tl, tail_seconds=0.15)
        bb = b.render(notes, timeline=tl, tail_seconds=0.15)
        n = min(ba.data.shape[1], bb.data.shape[1])
        assert not np.allclose(ba.data[:, :n], bb.data[:, :n]), (
            f"{type(a).__name__} presets/modes identical"
        )


def test_swtd_synths_parameter_validation() -> None:
    with pytest.raises(ParameterValidationError):
        PapageiSynth(preset="does_not_exist")
    with pytest.raises(ParameterValidationError):
        VorspielSynth(multi_mode="invalid_mode")
    with pytest.raises(ParameterValidationError):
        GargoyleSynth(chip_a="invalid_chip")
    with pytest.raises(ParameterValidationError):
        DiggatoniSynth(machine="invalid_machine")
    with pytest.raises(ParameterValidationError):
        CruiseSynth(routing="invalid_routing")
    with pytest.raises(ParameterValidationError):
        HolzwegSynth(order="invalid_order")
    with pytest.raises(ParameterValidationError):
        HydrateSynth(mutator="invalid_mutator")
    with pytest.raises(ParameterValidationError):
        FikhStSynth(algorithm="invalid_algorithm")
    with pytest.raises(ParameterValidationError):
        Problem10Synth(rev="rev99")
    with pytest.raises(ParameterValidationError):
        InsertCoinSynth(sound="invalid_sound")
    with pytest.raises(ParameterValidationError):
        ChordRunSynth(sound="invalid_sound")


def test_swtd_synths_catalog_registration() -> None:
    catalog = instrument_catalog()
    assert len(catalog) == 190
    for cls in ALL_51_CLASSES:
        name = cls.__name__
        assert name in catalog, f"{name} missing from instrument_catalog()"
        entry = catalog[name]
        assert entry["kind"] == "instrument"
        assert entry["category"] == "synth"
        assert "swtd" in entry["tags"]


def test_offworld_synth_empty_and_zero_duration_render() -> None:
    """OffworldSynth and _highpass_12db handle empty note lists and zero-duration clips cleanly."""
    from vibewhl.core.buffer import AudioBuffer
    from vibewhl.instruments.swtd_synths_analog import _highpass_12db

    synth = OffworldSynth(rain_level=0.5)
    tl = Timeline(bpm=120.0)
    note = NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=100)

    buf_empty = synth.render([], timeline=tl)
    assert isinstance(buf_empty, AudioBuffer)
    assert buf_empty.sample_rate == SAMPLE_RATE
    assert buf_empty.data.dtype == np.float32
    assert buf_empty.data.shape == (2, 0)

    buf_zero = synth.render([note], timeline=tl, duration_beats=0.0)
    assert isinstance(buf_zero, AudioBuffer)
    assert buf_zero.sample_rate == SAMPLE_RATE
    assert buf_zero.data.dtype == np.float32
    assert np.all(np.isfinite(buf_zero.data))

    hp_2d = _highpass_12db(np.zeros((2, 0), dtype=np.float64), 2800.0, 0.1)
    assert hp_2d.shape == (2, 0)
    assert hp_2d.dtype == np.float64

    hp_1d = _highpass_12db(np.zeros((0,), dtype=np.float64), 2800.0, 0.1)
    assert hp_1d.shape == (0,)
    assert hp_1d.dtype == np.float64
