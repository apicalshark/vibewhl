"""Unit tests for all 28 MIT-licensed Downspout instruments (physical modeling, drums, synths & samplers)."""

from __future__ import annotations

import numpy as np
import pytest

from vibewhl.assembly.catalog import instrument_catalog
from vibewhl.core import SAMPLE_RATE, AudioBuffer, NoteEvent, Timeline
from vibewhl.instruments import (
    BUBBLES_MODES,
    CANTICLE_VOWELS,
    BasilicoSynth,
    BoreSynth,
    BubblesSynth,
    CampioneSynth,
    CanticleSynth,
    ClatterSynth,
    DownspoutDrumkitSynth,
    FathomSynth,
    FloozySynth,
    FontanaSynth,
    GenieSynth,
    GremlinSynth,
    InstrumentProtocol,
    MagnetoSynth,
    MokaSynth,
    MonochordSynth,
    MosaicSynth,
    PaddySynth,
    PlankSynth,
    PrattSynth,
    QuartetSynth,
    SnatchSynth,
    StrataSynth,
    SyrinxSynth,
    ThumperSynth,
    TopsSynth,
    TrajectorySynth,
    TuneySynth,
    WheelhouseSynth,
)

_ALL_DOWNSPOUT_INSTRUMENTS: list[tuple[str, type]] = [
    ("BoreSynth", BoreSynth),
    ("BubblesSynth", BubblesSynth),
    ("CanticleSynth", CanticleSynth),
    ("ClatterSynth", ClatterSynth),
    ("DownspoutDrumkitSynth", DownspoutDrumkitSynth),
    ("FontanaSynth", FontanaSynth),
    ("MokaSynth", MokaSynth),
    ("MonochordSynth", MonochordSynth),
    ("PlankSynth", PlankSynth),
    ("QuartetSynth", QuartetSynth),
    ("SyrinxSynth", SyrinxSynth),
    ("ThumperSynth", ThumperSynth),
    ("TopsSynth", TopsSynth),
    ("WheelhouseSynth", WheelhouseSynth),
    ("BasilicoSynth", BasilicoSynth),
    ("CampioneSynth", CampioneSynth),
    ("FathomSynth", FathomSynth),
    ("FloozySynth", FloozySynth),
    ("GenieSynth", GenieSynth),
    ("GremlinSynth", GremlinSynth),
    ("MagnetoSynth", MagnetoSynth),
    ("MosaicSynth", MosaicSynth),
    ("PaddySynth", PaddySynth),
    ("PrattSynth", PrattSynth),
    ("SnatchSynth", SnatchSynth),
    ("StrataSynth", StrataSynth),
    ("TrajectorySynth", TrajectorySynth),
    ("TuneySynth", TuneySynth),
]

_DRUM_NOTES = [
    NoteEvent(pitch=36, start_beat=0.0, duration_beats=0.25, velocity=110),
    NoteEvent(pitch=38, start_beat=0.5, duration_beats=0.25, velocity=100),
    NoteEvent(pitch=42, start_beat=0.75, duration_beats=0.2, velocity=85),
]

_MELODIC_NOTES = [
    NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=100),
    NoteEvent(pitch=67, start_beat=0.5, duration_beats=0.5, velocity=95),
]

_PERC_NAMES = {
    "ClatterSynth",
    "DownspoutDrumkitSynth",
    "MokaSynth",
    "PlankSynth",
    "ThumperSynth",
    "TopsSynth",
}


@pytest.mark.parametrize("name,cls", _ALL_DOWNSPOUT_INSTRUMENTS)
def test_downspout_instrument_protocol_render_and_determinism(
    name: str, cls: type
) -> None:
    inst = cls()
    assert isinstance(inst, InstrumentProtocol)
    specs = inst.parameter_specs()
    assert isinstance(specs, dict)
    assert len(specs) >= 2

    notes = _DRUM_NOTES if name in _PERC_NAMES else _MELODIC_NOTES
    tl = Timeline(bpm=120.0)
    buf_a = inst.render(notes, timeline=tl, duration_beats=1.5)
    buf_b = inst.render(notes, timeline=tl, duration_beats=1.5)

    assert isinstance(buf_a, AudioBuffer)
    assert buf_a.sample_rate == SAMPLE_RATE
    assert buf_a.data.ndim == 2 and buf_a.data.shape[0] == 2
    assert buf_a.data.dtype == np.float32
    assert np.all(np.isfinite(buf_a.data))
    rms = float(np.sqrt(np.mean(buf_a.data.astype(np.float64) ** 2)))
    assert rms > 1e-4, f"{name} rendered near-silence (rms={rms})"
    assert np.array_equal(buf_a.data, buf_b.data), f"{name} is not deterministic"


def test_bubbles_synth_all_seven_modes() -> None:
    assert len(BUBBLES_MODES) == 7
    tl = Timeline(bpm=120.0)
    for mode in BUBBLES_MODES:
        synth = BubblesSynth(mode=mode)
        buf = synth.render(_MELODIC_NOTES[:1], timeline=tl, duration_beats=1.0)
        assert np.all(np.isfinite(buf.data))
        assert float(np.max(np.abs(buf.data))) > 1e-4


def test_canticle_synth_all_vowels() -> None:
    assert len(CANTICLE_VOWELS) >= 5
    tl = Timeline(bpm=120.0)
    for vowel in CANTICLE_VOWELS:
        synth = CanticleSynth(vowel=vowel)
        buf = synth.render(_MELODIC_NOTES[:1], timeline=tl, duration_beats=0.75)
        assert np.all(np.isfinite(buf.data))
        assert float(np.max(np.abs(buf.data))) > 1e-4


def test_downspout_instruments_registered_in_catalog_and_sam_skipped() -> None:
    ic = instrument_catalog()
    assert len(ic) >= 113
    for name, _ in _ALL_DOWNSPOUT_INSTRUMENTS:
        assert name in ic, f"{name} missing from instrument_catalog()"
        assert "downspout" in ic[name]["tags"]
        assert ic[name]["description"].strip()
    assert "SamSynth" not in ic
    assert "sam" not in {k.lower() for k in ic}
