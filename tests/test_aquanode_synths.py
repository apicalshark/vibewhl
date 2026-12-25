"""Offline deterministic tests for all 11 Aquanode synths and NoteAdder MIDI FX."""

from __future__ import annotations

import base64
import json
import struct
from pathlib import Path

import numpy as np
import pytest

from vibewhl.assembly.catalog import instrument_catalog, midi_fx_catalog
from vibewhl.core import MidiFXChain, NoteAdder, NoteEvent, Timeline, note_adder
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.instruments import (
    DX7_ALGORITHMS,
    DX7_FACTORY_PATCHES,
    PHIZM_ARCHETYPES,
    TABLA_BOLS,
    TIDEBREEZE_WAVES,
    AliasSynth,
    AlphaBetaSynth,
    CombWeaveSynth,
    DropletsSynth,
    DX7Synth,
    FM12Synth,
    InstrumentProtocol,
    PhizmOscSynth,
    SampleFieldSynth,
    SoundscapeEcologySynth,
    TablaSynth,
    TidebreezeSynth,
)

ALL_AQUANODE_SYNTH_CLASSES = (
    DX7Synth,
    AliasSynth,
    AlphaBetaSynth,
    CombWeaveSynth,
    DropletsSynth,
    FM12Synth,
    PhizmOscSynth,
    SampleFieldSynth,
    SoundscapeEcologySynth,
    TidebreezeSynth,
    TablaSynth,
)


def _sample_notes() -> list[NoteEvent]:
    return [
        NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=100),
        NoteEvent(pitch=64, start_beat=0.25, duration_beats=0.5, velocity=90),
    ]


@pytest.mark.parametrize("synth_cls", ALL_AQUANODE_SYNTH_CLASSES)
def test_aquanode_synth_renders_valid_canonical_audio(synth_cls: type) -> None:
    synth = synth_cls()
    assert isinstance(synth, InstrumentProtocol)
    tl = Timeline(bpm=120.0)
    buf = synth.render(_sample_notes(), timeline=tl, duration_seconds=0.5)
    assert isinstance(buf, AudioBuffer)
    assert buf.sample_rate == SAMPLE_RATE
    assert buf.data.dtype == np.float32
    assert buf.data.shape == (2, int(0.5 * SAMPLE_RATE))
    assert np.all(np.isfinite(buf.data))
    peak = float(np.max(np.abs(buf.data)))
    assert peak > 1e-4, f"{synth_cls.__name__} rendered silent output"
    assert peak <= 1.0, f"{synth_cls.__name__} exceeded safe peak ceiling ({peak})"

    # Determinism check
    buf2 = synth.render(_sample_notes(), timeline=tl, duration_seconds=0.5)
    assert np.allclose(buf.data, buf2.data, atol=1e-6)


def test_all_11_aquanode_synths_in_instrument_catalog() -> None:
    cat = instrument_catalog()
    for synth_cls in ALL_AQUANODE_SYNTH_CLASSES:
        name = synth_cls.__name__
        assert name in cat, f"{name} missing from instrument_catalog()"
        assert cat[name]["kind"] == "instrument"
        assert cat[name]["engine"] == "python"
        assert cat[name]["description"].strip()
        assert cat[name]["capability_details"]["jit_compiled"] is False


def test_dx7_all_32_algorithms_and_factory_patches() -> None:
    assert len(DX7_ALGORITHMS) == 32
    assert len(DX7_FACTORY_PATCHES) >= 6
    tl = Timeline(bpm=120.0)
    note = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.25, velocity=100)]
    for algo in (1, 5, 16, 22, 32):
        buf = DX7Synth("aquatic_epiano", algorithm=algo).render(
            note, timeline=tl, duration_seconds=0.2
        )
        assert np.all(np.isfinite(buf.data))
        assert float(np.max(np.abs(buf.data))) > 1e-4


def test_alphabeta_from_fxp_and_characters(tmp_path: Path) -> None:
    params = (0.55, 0.35, 0.2, 0.5, 0.05, 0.25, 0.75, 0.3, 0.35)
    body = struct.pack(f">{len(params)}f", *params)
    name = b"AquaLead".ljust(28, b"\x00")
    hdr = struct.pack(
        ">4sI4sI4sII", b"CcnK", 48 + len(body), b"FxCk", 1, b"Alp3", 300, len(params)
    )
    fxp_path = tmp_path / "aqua_lead.fxp"
    fxp_path.write_bytes(hdr + name + body)

    for char in ("classic", "native"):
        synth = AlphaBetaSynth.from_fxp(fxp_path, character=char)
        buf = synth.render(_sample_notes(), duration_seconds=0.25)
        assert buf.data.shape == (2, int(0.25 * SAMPLE_RATE))
        assert float(np.max(np.abs(buf.data))) > 1e-4


def test_phizm_from_vital_and_archetypes(tmp_path: Path) -> None:
    assert len(PHIZM_ARCHETYPES) == 12
    x = np.linspace(0.0, 2.0 * np.pi, 128, endpoint=False)
    frame = np.sin(x).astype("<f4")
    vital_data = {
        "preset_name": "Coral",
        "settings": {"filter_1_cutoff": 90.0, "filter_1_resonance": 0.2},
        "wavetables": [
            {
                "name": "CoralWT",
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
    vp = tmp_path / "coral.vital"
    vp.write_text(json.dumps(vital_data), encoding="utf-8")
    synth = PhizmOscSynth.from_vital(vp)
    buf = synth.render(_sample_notes(), duration_seconds=0.25)
    assert float(np.max(np.abs(buf.data))) > 1e-4


def test_combweave_droplets_tidebreeze_tabla_modes() -> None:
    notes = _sample_notes()
    for spacing in ("equidistant", "exponential", "harmonic"):
        buf = CombWeaveSynth(num_partials=16, spacing=spacing).render(
            notes, duration_seconds=0.2
        )
        assert float(np.max(np.abs(buf.data))) > 1e-4

    for mode in ("droplet", "stream", "river"):
        buf = DropletsSynth(mode=mode).render(notes, duration_seconds=0.25)
        assert float(np.max(np.abs(buf.data))) > 1e-4

    assert len(TIDEBREEZE_WAVES) == 8
    buf_tb = TidebreezeSynth(layer_a="whale_song", layer_b="bell").render(
        notes, duration_seconds=0.25
    )
    assert float(np.max(np.abs(buf_tb.data))) > 1e-4

    assert len(TABLA_BOLS) == 7
    bol_notes = [
        NoteEvent(pitch=48 + i, start_beat=i * 0.1, duration_beats=0.1, velocity=95)
        for i in range(len(TABLA_BOLS))
    ]
    buf_tab = TablaSynth().render(bol_notes, duration_seconds=0.6)
    assert float(np.max(np.abs(buf_tab.data))) > 1e-4


def test_note_adder_modes_animation_and_chain() -> None:
    base = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=100)]

    # Scale mode (C minor triad -> C, Eb, G = 60, 63, 67)
    scale_out = NoteAdder(mode="scale", key="C", scale_mode="minor").process_notes(base)
    assert [n.pitch for n in scale_out] == [60, 63, 67]
    assert scale_out[0].velocity == 100
    assert scale_out[1].velocity < scale_out[0].velocity

    # Manual mode with animation timing
    manual_out = note_adder(
        base,
        mode="manual",
        intervals=(0, 7, 12),
        animate_beats=0.125,
        animate_mode="up",
    )
    assert [n.pitch for n in manual_out] == [60, 67, 72]
    assert manual_out[1].start_beat == pytest.approx(0.125)
    assert manual_out[2].start_beat == pytest.approx(0.25)

    # Cluster mode with deterministic humanization
    cl1 = note_adder(
        base,
        mode="cluster",
        cluster_size=4,
        cluster_spread=2,
        humanize_beats=0.02,
        humanize_velocity=5,
        seed=99,
    )
    cl2 = note_adder(
        base,
        mode="cluster",
        cluster_size=4,
        cluster_spread=2,
        humanize_beats=0.02,
        humanize_velocity=5,
        seed=99,
    )
    assert len(cl1) == 4
    assert [(n.pitch, n.start_beat, n.velocity) for n in cl1] == [
        (n.pitch, n.start_beat, n.velocity) for n in cl2
    ]

    # Fluent MidiFXChain integration + midi_fx_catalog
    chain = MidiFXChain(seed=7).note_adder(mode="scale", key="D", scale_mode="dorian")
    out_chain = chain.process_notes(base)
    assert len(out_chain) == 3
    assert "note_adder" in midi_fx_catalog()
