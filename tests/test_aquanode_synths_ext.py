"""Offline deterministic tests for all 22 extended Aquanode synths."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np
import pytest

from vibewhl.assembly.catalog import instrument_catalog
from vibewhl.core import NoteEvent, Timeline
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.instruments import (
    CZ_SHAPES,
    WARP_OSC_MODES,
    WAVETABLE_MORPH_MODES,
    AdditiveKeysSynth,
    AdditiveWavetableSynth,
    AM20Synth,
    AquanovaSynth,
    AquatiqueSynth,
    AquaVibrioSynth,
    ChordWavetableSynth,
    DualVCOSynth,
    FormantFMSynth,
    GrowlSynth,
    InstrumentProtocol,
    PhaseDistortSynth,
    PhizmoSynth,
    ReflexSynth,
    SoftPadSynth,
    SummerWindsSynth,
    SupersawSynth,
    SyncOscSynth,
    VirtualK5Synth,
    VitaSynth,
    WarpOscSynth,
    WavefoldSynth,
    WavetableMorphSynth,
)

ALL_EXT_SYNTH_CLASSES = (
    AM20Synth,
    AquaVibrioSynth,
    AquanovaSynth,
    AquatiqueSynth,
    AdditiveKeysSynth,
    PhizmoSynth,
    VitaSynth,
    VirtualK5Synth,
    ReflexSynth,
    SupersawSynth,
    GrowlSynth,
    DualVCOSynth,
    PhaseDistortSynth,
    FormantFMSynth,
    ChordWavetableSynth,
    AdditiveWavetableSynth,
    WavetableMorphSynth,
    WavefoldSynth,
    SyncOscSynth,
    WarpOscSynth,
    SoftPadSynth,
    SummerWindsSynth,
)


def _sample_notes() -> list[NoteEvent]:
    return [
        NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=100),
        NoteEvent(pitch=64, start_beat=0.25, duration_beats=0.5, velocity=92),
    ]


@pytest.mark.parametrize("synth_cls", ALL_EXT_SYNTH_CLASSES)
def test_ext_synth_renders_canonical_deterministic_audio(synth_cls: type) -> None:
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


def test_all_22_ext_synths_in_instrument_catalog() -> None:
    cat = instrument_catalog()
    for synth_cls in ALL_EXT_SYNTH_CLASSES:
        name = synth_cls.__name__
        assert name in cat, f"{name} missing from instrument_catalog()"
        assert cat[name]["kind"] == "instrument"
        assert cat[name]["engine"] == "python"
        assert cat[name]["capability_details"]["jit_compiled"] is False


def test_vita_from_vital_and_special_modes(tmp_path: Path) -> None:
    x = np.linspace(0.0, 2.0 * np.pi, 128, endpoint=False)
    frame = (np.sin(x) + 0.4 * np.sin(3.0 * x)).astype("<f4")
    vital_data = {
        "preset_name": "AquaLead",
        "settings": {"filter_1_cutoff": 88.0, "filter_1_resonance": 0.25},
        "wavetables": [
            {
                "name": "AquaWT",
                "groups": [
                    {
                        "components": [
                            {
                                "keyframes": [
                                    {
                                        "wave_data": base64.b64encode(
                                            frame.tobytes()
                                        ).decode("ascii")
                                    }
                                ]
                            }
                        ]
                    }
                ],
            }
        ],
    }
    vp = tmp_path / "aqua_lead.vital"
    vp.write_text(json.dumps(vital_data), encoding="utf-8")
    synth = VitaSynth.from_vital(vp, warp_mode="sync", warp_amount=0.4)
    buf = synth.render(_sample_notes(), duration_seconds=0.25)
    assert float(np.max(np.abs(buf.data))) > 1e-4

    notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.25, velocity=100)]
    for mode in WAVETABLE_MORPH_MODES:
        b = WavetableMorphSynth(morph_mode=mode, morph=0.5).render(
            notes, duration_seconds=0.15
        )
        assert np.all(np.isfinite(b.data))
        assert float(np.max(np.abs(b.data))) > 1e-4

    for shape in CZ_SHAPES:
        b = PhaseDistortSynth(shape=shape).render(notes, duration_seconds=0.15)
        assert float(np.max(np.abs(b.data))) > 1e-4

    for wmode in WARP_OSC_MODES:
        b = WarpOscSynth(warp_mode=wmode, warp_amount=0.5).render(
            notes, duration_seconds=0.15
        )
        assert float(np.max(np.abs(b.data))) > 1e-4


@pytest.mark.parametrize(
    "synth_cls",
    [AM20Synth, AquanovaSynth, AdditiveKeysSynth, GrowlSynth],
    ids=lambda c: c.__name__,
)
def test_aquanode_ext_empty_and_zero_duration_renders(synth_cls: type) -> None:
    """Empty note lists and zero-duration renders return clean (2, 0) silence without ValueError."""
    synth = synth_cls()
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
    assert buf_zero.data.shape == (2, 0)


def test_sosfilt_guards_empty_arrays() -> None:
    """_sosfilt returns empty float64 arrays cleanly for 1D and 2D zero-length inputs."""
    from vibewhl.instruments.aquanode_synths import _sosfilt

    sos = np.array([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    out_2d = _sosfilt(sos, np.zeros((2, 0), dtype=np.float32), axis=1)
    assert out_2d.shape == (2, 0)
    assert out_2d.dtype == np.float64

    out_1d = _sosfilt(sos, np.zeros((0,), dtype=np.float32), axis=-1)
    assert out_1d.shape == (0,)
    assert out_1d.dtype == np.float64
