"""Unit tests for all 30 MIT-licensed Downspout MIDI, modulation, and audio-to-MIDI processors."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from vibewhl.assembly.catalog import midi_fx_catalog
from vibewhl.core import (
    SAMPLE_RATE,
    ArpgenMidi,
    AudioBuffer,
    BassgenMidi,
    CadenceMidi,
    CCEvent,
    ConductorMidi,
    CounterpointerMidi,
    DriftMidi,
    DrumgenMidi,
    GaterMidi,
    GhostMidi,
    GremlinDriverMidi,
    GroundMidi,
    HarmonicAtlasMidi,
    LifeformMidi,
    LumaMidi,
    MarkovMidi,
    MelevolveMidi,
    MelgenMidi,
    MidiFXChain,
    MidiScribe,
    MixgenMidi,
    MMixMidi,
    MnemosyneMidi,
    NoteEvent,
    OracleMidi,
    PadseqMidi,
    PolymeterMidi,
    PolyscribeAudioToMidi,
    RetuneMidi,
    SidecarMidi,
    SproutMidi,
    WormsMidi,
    XoxoloMidi,
)

_SEED_NOTES: list[NoteEvent] = [
    NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=96),
    NoteEvent(pitch=64, start_beat=1.0, duration_beats=1.0, velocity=90),
    NoteEvent(pitch=67, start_beat=2.0, duration_beats=1.0, velocity=100),
    NoteEvent(pitch=72, start_beat=3.0, duration_beats=1.0, velocity=92),
]

_GENERATIVE_CLASSES = [
    ("arpgen", ArpgenMidi),
    ("bassgen", BassgenMidi),
    ("cadence", CadenceMidi),
    ("conductor", ConductorMidi),
    ("counterpointer", CounterpointerMidi),
    ("drift", DriftMidi),
    ("drumgen", DrumgenMidi),
    ("ghost", GhostMidi),
    ("harmonic_atlas", HarmonicAtlasMidi),
    ("lifeform", LifeformMidi),
    ("markov", MarkovMidi),
    ("melevolve", MelevolveMidi),
    ("melgen", MelgenMidi),
    ("mnemosyne", MnemosyneMidi),
    ("oracle", OracleMidi),
    ("padseq", PadseqMidi),
    ("polymeter", PolymeterMidi),
    ("sprout", SproutMidi),
    ("worms", WormsMidi),
    ("xoxolo", XoxoloMidi),
]

_UTILITY_CHAIN_CLASSES = [
    ("gater", GaterMidi),
    ("gremlin_driver", GremlinDriverMidi),
    ("ground", GroundMidi),
    ("m_mix", MMixMidi),
    ("mixgen", MixgenMidi),
    ("retune", RetuneMidi),
    ("sidecar", SidecarMidi),
]


def _validate_notes(notes: list[NoteEvent]) -> None:
    assert isinstance(notes, list)
    assert len(notes) > 0
    for n in notes:
        assert isinstance(n, NoteEvent)
        assert 0 <= n.pitch <= 127
        assert 0 <= n.velocity <= 127
        assert n.start_beat >= 0.0
        assert n.duration_beats > 0.0


@pytest.mark.parametrize("stage_name,cls", _GENERATIVE_CLASSES + _UTILITY_CHAIN_CLASSES)
def test_downspout_midi_processor_direct_and_deterministic(
    stage_name: str, cls: type
) -> None:
    proc_a = cls()
    proc_b = cls()
    out_a = proc_a(_SEED_NOTES)
    out_b = proc_b(_SEED_NOTES)
    _validate_notes(out_a)
    assert out_a == out_b

    # Verify MidiFXChain fluent method parity
    chain_a = getattr(MidiFXChain(seed=42), stage_name)()
    chain_b = getattr(MidiFXChain(seed=42), stage_name)()
    c_out_a, _, _ = chain_a.process(_SEED_NOTES)
    c_out_b, _, _ = chain_b.process(_SEED_NOTES)
    _validate_notes(c_out_a)
    assert c_out_a == c_out_b


def test_downspout_midi_catalog_contains_all_27_stages() -> None:
    mc = midi_fx_catalog()
    assert len(mc) >= 57
    for stage_name, _ in _GENERATIVE_CLASSES + _UTILITY_CHAIN_CLASSES:
        assert stage_name in mc
        assert mc[stage_name]["kind"] == "midi_fx_stage"
        assert mc[stage_name]["description"].strip()


def test_luma_midi_spectral_brightness_cc() -> None:
    t = np.arange(SAMPLE_RATE // 2, dtype=np.float32) / SAMPLE_RATE
    dark = np.sin(2.0 * np.pi * 180.0 * t).astype(np.float32)
    bright = np.sin(2.0 * np.pi * 4500.0 * t).astype(np.float32)
    buf_dark = AudioBuffer(np.stack([dark, dark]), SAMPLE_RATE)
    buf_bright = AudioBuffer(np.stack([bright, bright]), SAMPLE_RATE)

    luma = LumaMidi(cc_number=74)
    cc_dark = luma.analyze_to_cc(buf_dark, bpm=120.0)
    cc_bright = luma.analyze_to_cc(buf_bright, bpm=120.0)
    assert cc_dark and cc_bright
    assert all(
        isinstance(e, CCEvent) and e.controller == 74 and 0 <= e.value <= 127
        for e in cc_dark
    )
    mean_dark = float(np.mean([e.value for e in cc_dark]))
    mean_bright = float(np.mean([e.value for e in cc_bright]))
    assert mean_bright > mean_dark


def test_midi_scribe_rolling_window_and_smf_export(tmp_path: Path) -> None:
    scribe = MidiScribe(window_beats=4.0, bpm=120.0)
    scribe.capture(_SEED_NOTES)
    captured = scribe.get_window()
    assert len(captured) == len(_SEED_NOTES)
    raw_bytes = scribe.to_midi_bytes()
    assert raw_bytes.startswith(b"MThd")
    assert b"MTrk" in raw_bytes
    out_path = tmp_path / "capture.mid"
    scribe.export_midi(out_path)
    assert out_path.read_bytes() == raw_bytes


def test_polyscribe_audio_to_midi_transcribes_chord() -> None:
    # Synthesize a C-major triad (C4=60, E4=64, G4=67)
    n = int(SAMPLE_RATE * 0.6)
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    freqs = [261.6256, 329.6276, 391.9954]
    sig = sum(0.28 * np.sin(2.0 * np.pi * f * t) for f in freqs).astype(np.float32)
    env = np.minimum(1.0, t / 0.01) * np.minimum(1.0, (0.6 - t) / 0.02)
    sig = (sig * env).astype(np.float32)
    buf = AudioBuffer(np.stack([sig, sig]), SAMPLE_RATE)

    poly = PolyscribeAudioToMidi(max_polyphony=4, threshold_db=-32.0)
    notes = poly.transcribe(buf, bpm=120.0)
    _validate_notes(notes)
    detected = {n.pitch for n in notes}
    assert {60, 64, 67}.issubset(detected)


def test_retune_midi_tuning_systems() -> None:
    for system in ("edo", "just", "pythagorean", "scala"):
        retuner = RetuneMidi(
            system=system,
            edo=19,
            scala_cents=(0.0, 150.0, 350.0, 500.0, 700.0, 880.0, 1050.0),
        )
        out = retuner(_SEED_NOTES)
        _validate_notes(out)
        assert len(out) == len(_SEED_NOTES)
        bends = retuner.pitch_bends_for_notes(_SEED_NOTES)
        assert len(bends) == len(_SEED_NOTES)
