"""Offline deterministic tests for all 12 Aquanode physical models and 15 drum/sampler engines."""

from __future__ import annotations

import numpy as np
import pytest

from vibewhl.assembly.catalog import instrument_catalog
from vibewhl.core import NoteEvent, Timeline
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.instruments import (
    AQUA_DRUMKIT_ENGINES,
    PIANO_VOICINGS,
    SAMPLE_FOUNDRY_MODES,
    WIND_MODELS,
    Acid303Synth,
    AcousticGuitarSynth,
    AquaDrumkitSynth,
    BowedSynth,
    CelloSynth,
    ClarinetSynth,
    CoveGrooveSynth,
    DrawbarOrganSynth,
    Drum808Synth,
    Drum909Synth,
    DrumMorpherSynth,
    DrumResynthesizerSynth,
    ElectricGuitarSynth,
    ElectricPianoSynth,
    FrequencyDrawerSynth,
    GrainFreezeSynth,
    GranulateSynth,
    InstrumentProtocol,
    MultipartSamplerSynth,
    PhraseMakerSynth,
    PianoModelSynth,
    PluckHarpSynth,
    RawDataSynth,
    SampleFoundrySynth,
    SitarSynth,
    SlicerSynth,
    StringsSectionSynth,
    WindSynth,
)

ALL_PHYSICAL_AND_DRUM_CLASSES = (
    # 12 Physical models
    AcousticGuitarSynth,
    ElectricGuitarSynth,
    CelloSynth,
    StringsSectionSynth,
    ClarinetSynth,
    WindSynth,
    SitarSynth,
    BowedSynth,
    PluckHarpSynth,
    DrawbarOrganSynth,
    ElectricPianoSynth,
    PianoModelSynth,
    # 15 Drums, Samplers & Resynthesis
    Acid303Synth,
    Drum808Synth,
    Drum909Synth,
    AquaDrumkitSynth,
    CoveGrooveSynth,
    DrumResynthesizerSynth,
    DrumMorpherSynth,
    GrainFreezeSynth,
    GranulateSynth,
    FrequencyDrawerSynth,
    SampleFoundrySynth,
    MultipartSamplerSynth,
    RawDataSynth,
    SlicerSynth,
    PhraseMakerSynth,
)


def _sample_notes() -> list[NoteEvent]:
    return [
        NoteEvent(pitch=48, start_beat=0.0, duration_beats=0.5, velocity=105),
        NoteEvent(pitch=55, start_beat=0.25, duration_beats=0.5, velocity=95),
    ]


@pytest.mark.parametrize("synth_cls", ALL_PHYSICAL_AND_DRUM_CLASSES)
def test_physical_and_drum_engines_render_canonical_audio(synth_cls: type) -> None:
    synth = synth_cls()
    assert isinstance(synth, InstrumentProtocol)
    tl = Timeline(bpm=120.0)
    buf = synth.render(_sample_notes(), timeline=tl, duration_seconds=0.35)
    assert isinstance(buf, AudioBuffer)
    assert buf.sample_rate == SAMPLE_RATE
    assert buf.data.dtype == np.float32
    assert buf.data.shape == (2, int(0.35 * SAMPLE_RATE))
    assert np.all(np.isfinite(buf.data))
    peak = float(np.max(np.abs(buf.data)))
    assert peak > 1e-4, f"{synth_cls.__name__} rendered silence"
    assert peak <= 1.0, f"{synth_cls.__name__} exceeded peak ceiling ({peak})"

    buf2 = synth.render(_sample_notes(), timeline=tl, duration_seconds=0.35)
    assert np.allclose(buf.data, buf2.data, atol=1e-6)


def test_all_27_physical_and_drum_engines_in_catalog() -> None:
    cat = instrument_catalog()
    for synth_cls in ALL_PHYSICAL_AND_DRUM_CLASSES:
        name = synth_cls.__name__
        assert name in cat, f"{name} missing from instrument_catalog()"
        assert cat[name]["kind"] == "instrument"
        assert cat[name]["capability_details"]["jit_compiled"] is False


def test_physical_and_drum_modes_and_custom_inputs() -> None:
    note = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.25, velocity=100)]

    for art in ("arco", "pizzicato"):
        b = CelloSynth(articulation=art).render(note, duration_seconds=0.2)
        assert float(np.max(np.abs(b.data))) > 1e-4

    for wm in WIND_MODELS:
        b = WindSynth(model=wm).render(note, duration_seconds=0.2)
        assert float(np.max(np.abs(b.data))) > 1e-4

    for voicing in PIANO_VOICINGS:
        b = PianoModelSynth(voicing=voicing).render(note, duration_seconds=0.2)
        assert float(np.max(np.abs(b.data))) > 1e-4

    for eng in AQUA_DRUMKIT_ENGINES:
        b = AquaDrumkitSynth(engine=eng).render(note, duration_seconds=0.2)
        assert float(np.max(np.abs(b.data))) > 1e-4

    for sm in SAMPLE_FOUNDRY_MODES:
        b = SampleFoundrySynth(warp_mode=sm, stretch=1.2).render(
            note, duration_seconds=0.2
        )
        assert float(np.max(np.abs(b.data))) > 1e-4

    raw_buf = RawDataSynth(data=b"AquanodeWave2SonificationPayload" * 8).render(
        note, duration_seconds=0.2
    )
    assert float(np.max(np.abs(raw_buf.data))) > 1e-4

    canvas = np.ones((8, 12), dtype=np.float64) * 0.6
    draw_buf = FrequencyDrawerSynth(canvas=canvas).render(note, duration_seconds=0.2)
    assert float(np.max(np.abs(draw_buf.data))) > 1e-4

    sl_buf = SlicerSynth(reverse_slices=True, stutter_repeats=3).render(
        note, duration_seconds=0.2
    )
    assert float(np.max(np.abs(sl_buf.data))) > 1e-4
