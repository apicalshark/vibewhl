"""Phase 3 Wave C tests: PhysicalSynth, SpectralSynth (#36), and upgraded WavetableSynth (#38)."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest

from vibewhl.assembly.presets import build_instrument_from_preset
from vibewhl.assembly.registry import get_instrument_registry
from vibewhl.core.automation import AutomationLane, AutomationPoint
from vibewhl.core.buffer import AudioBuffer
from vibewhl.core.timeline import NoteEvent, Timeline
from vibewhl.instruments import (
    PHYSICAL_PRESETS,
    SPECTRAL_PRESETS,
    PhysicalSynth,
    SpectralSynth,
    SynthModRoute,
    WavetableSynth,
)


def _peak(buf: AudioBuffer) -> float:
    return float(np.max(np.abs(buf.data))) if buf.data.size else 0.0


def _tl() -> Timeline:
    return Timeline(bpm=120.0)


def _notes() -> list[NoteEvent]:
    return [
        NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=100),
        NoteEvent(pitch=64, start_beat=0.5, duration_beats=0.5, velocity=95),
    ]


# ---------------------------------------------------------------------------
# #36 — PhysicalSynth
# ---------------------------------------------------------------------------


def test_physical_synth_presets_and_exciter_resonator_matrix() -> None:
    assert len(PHYSICAL_PRESETS) >= 10
    tl = _tl()
    notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.4, velocity=100)]
    for preset in ("marimba", "nylon_guitar", "bowed_cello", "flute", "steel_drum"):
        inst = PhysicalSynth(preset=preset)
        buf = inst.render(notes, timeline=tl, duration_beats=1.0)
        assert isinstance(buf, AudioBuffer)
        assert buf.data.shape[0] == 2
        assert np.all(np.isfinite(buf.data))
        assert _peak(buf) > 1e-4, f"Preset {preset} rendered silence"
        info = inst.inspect()
        assert info["exciter"] in ("mallet", "pluck", "bow", "breath", "noise")
        assert "brightness" in info["params"]


def test_physical_synth_automation_mod_route_and_preset_roundtrip() -> None:
    tl = _tl()
    inst = PhysicalSynth(
        exciter="pluck",
        resonator="string",
        brightness=0.6,
        damping=0.25,
        mod_routes=[
            SynthModRoute(source="lfo1", target="brightness", amount=0.3),
        ],
    )
    lane = AutomationLane(points=[AutomationPoint(0.0, 0.2), AutomationPoint(1.0, 0.9)])
    buf = inst.render(
        _notes(),
        timeline=tl,
        duration_beats=1.5,
        param_automation={"brightness": lane},
    )
    assert _peak(buf) > 1e-4
    assert np.all(np.isfinite(buf.data))
    assert "pitch_bend" in inst.supported_note_expressions()

    preset = inst.to_preset("my_phys")
    assert preset.kind == "physical_synth"
    rebuilt = build_instrument_from_preset(preset)
    assert isinstance(rebuilt, PhysicalSynth)
    assert rebuilt.exciter == "pluck"
    assert rebuilt.resonator == "string"
    assert len(rebuilt.mod_routes) == 1


# ---------------------------------------------------------------------------
# #36 — SpectralSynth
# ---------------------------------------------------------------------------


def test_spectral_synth_presets_and_timbral_controls() -> None:
    assert len(SPECTRAL_PRESETS) >= 8
    tl = _tl()
    notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=100)]

    base = SpectralSynth(preset="choir_morph")
    buf_base = base.render(notes, timeline=tl, duration_beats=1.0)
    assert _peak(buf_base) > 1e-4
    assert np.all(np.isfinite(buf_base.data))

    bright = SpectralSynth(
        preset="choir_morph",
        spectral_tilt=0.8,
        odd_even_balance=0.6,
        inharmonicity=0.3,
        formant_shift=4.0,
        freeze=1.0,
        harmonic_gain=1.0,
        noise_gain=0.2,
    )
    buf_bright = bright.render(notes, timeline=tl, duration_beats=1.0)
    assert _peak(buf_bright) > 1e-4
    assert not np.allclose(buf_base.data, buf_bright.data)
    assert "pitch_bend" in base.supported_note_expressions()
    assert base.inspect()["preset"] == "choir_morph"


def test_spectral_synth_from_audio_buffer_and_preset_path_gating(
    tmp_path: Path,
) -> None:
    tl = _tl()
    t = np.arange(12000, dtype=np.float32) / 48000.0
    mono = (
        0.5 * np.sin(2.0 * np.pi * 220.0 * t)
        + 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
        + 0.1 * np.sin(2.0 * np.pi * 660.0 * t)
    ).astype(np.float32)
    src_buf = AudioBuffer(np.stack([mono, mono], axis=0), 48000)

    inst = SpectralSynth(source=src_buf, harmonic_gain=1.0, noise_gain=0.1)
    out = inst.render(_notes(), timeline=tl, duration_beats=1.0)
    assert _peak(out) > 1e-4
    assert np.all(np.isfinite(out.data))

    # Bundled preset round-trip works without external paths
    preset_bundled = SpectralSynth(preset="metallic_bell").to_preset("spec_bundled")
    assert preset_bundled.kind == "spectral_synth"
    rebuilt = build_instrument_from_preset(preset_bundled)
    assert isinstance(rebuilt, SpectralSynth)

    # External path is blocked by default, allowed with allow_external_paths=True
    import soundfile as sf

    wav_path = tmp_path / "src.wav"
    sf.write(str(wav_path), src_buf.data.T, 48000)
    ext_preset = SpectralSynth(source=wav_path).to_preset("spec_ext")
    with pytest.raises(ValueError, match="external or unknown"):
        build_instrument_from_preset(ext_preset)
    rebuilt_ext = build_instrument_from_preset(ext_preset, allow_external_paths=True)
    assert isinstance(rebuilt_ext, SpectralSynth)


# ---------------------------------------------------------------------------
# #38 — Upgraded WavetableSynth & WavetableBank
# ---------------------------------------------------------------------------


def _make_wt_bytes(num_frames: int = 4, frame_size: int = 256) -> bytes:
    header = struct.pack("<4sIHH", b"vawt", frame_size, num_frames, 0)
    x = np.linspace(0.0, 2.0 * np.pi, frame_size, endpoint=False, dtype=np.float32)
    frames = []
    for i in range(num_frames):
        sig = np.zeros(frame_size, dtype=np.float32)
        for h in range(1, i + 2):
            sig += (1.0 / h) * np.sin(h * x)
        frames.append(sig)
    payload = np.concatenate(frames).astype("<f4").tobytes()
    return header + payload


def test_wavetable_bank_and_wt_binary_load(tmp_path: Path) -> None:
    wt_file = tmp_path / "test_bank.wt"
    wt_file.write_bytes(_make_wt_bytes(num_frames=4, frame_size=256))

    tl = _tl()
    wt = WavetableSynth(
        wavetable=wt_file,
        position=0.0,
        cutoff_hz=12000.0,
    )
    assert wt._bank_a.num_frames == 4
    notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=100)]
    buf_pos0 = wt.render(notes, timeline=tl, duration_beats=1.0)
    wt_pos1 = WavetableSynth(wavetable=wt_file, position=1.0, cutoff_hz=12000.0)
    buf_pos1 = wt_pos1.render(notes, timeline=tl, duration_beats=1.0)
    assert _peak(buf_pos0) > 1e-4
    assert _peak(buf_pos1) > 1e-4
    assert not np.allclose(buf_pos0.data, buf_pos1.data)


def test_wavetable_warp_unison_osc2_sub_filter_and_mod_matrix() -> None:
    tl = _tl()
    notes = [NoteEvent(pitch=57, start_beat=0.0, duration_beats=0.6, velocity=100)]
    x = np.linspace(0.0, 2.0 * np.pi, 256, endpoint=False, dtype=np.float32)
    frames = np.stack(
        [np.sin(x), np.sin(x) + 0.5 * np.sin(2.0 * x), np.sign(np.sin(x))],
        axis=0,
    )

    for warp in ("none", "bend", "pwm", "sync", "fold", "fm"):
        wt = WavetableSynth(
            wavetable=frames,
            position=0.5,
            warp_mode=warp,
            warp_amount=0.6,
            unison_voices=3,
            unison_detune_cents=15.0,
            unison_spread=0.8,
            osc2_wavetable="saw",
            osc2_level=0.4,
            osc2_semitones=7.0,
            sub_level=0.35,
            sub_octave=-1,
            sub_waveform="sine",
            filter_mode="lp24",
            cutoff_hz=2500.0,
            resonance=0.35,
            filter_drive=0.3,
            lfo1_rate=4.0,
            lfo2_rate=1.5,
            mod_routes=[
                SynthModRoute(source="lfo1", target="position", amount=0.4, via="lfo2"),
                SynthModRoute(source="env2", target="cutoff", amount=0.5),
            ],
        )
        buf = wt.render(notes, timeline=tl, duration_beats=1.0)
        assert _peak(buf) > 1e-4, f"warp={warp} produced silence"
        assert np.all(np.isfinite(buf.data))

    for fmode in ("lp12", "lp24", "hp12", "bp12", "notch"):
        wt_f = WavetableSynth(
            wavetable="saw",
            filter_mode=fmode,
            cutoff_hz=1200.0,
            resonance=0.3,
        )
        buf_f = wt_f.render(notes, timeline=tl, duration_beats=0.8)
        assert _peak(buf_f) > 1e-4
        assert np.all(np.isfinite(buf_f.data))


def test_wavetable_preset_roundtrip_and_osc2_path_gating(tmp_path: Path) -> None:
    wt = WavetableSynth(
        wavetable="saw",
        position=0.35,
        warp_mode="bend",
        warp_amount=0.4,
        unison_voices=4,
        osc2_wavetable="sqr",
        osc2_level=0.5,
        sub_level=0.25,
        filter_mode="lp24",
        filter_drive=0.2,
        mod_routes=[SynthModRoute(source="lfo1", target="position", amount=0.3)],
    )
    preset = wt.to_preset("wt_modern")
    rebuilt = build_instrument_from_preset(preset)
    assert isinstance(rebuilt, WavetableSynth)
    assert rebuilt.warp_mode == "bend"
    assert rebuilt.unison_voices == 4
    assert rebuilt.filter_mode == "lp24"
    assert len(rebuilt.mod_routes) == 1

    # Path-gating for osc2_wavetable
    wt_file = tmp_path / "ext_osc2.wt"
    wt_file.write_bytes(_make_wt_bytes())
    wt_ext = WavetableSynth(wavetable="saw", osc2_wavetable=wt_file, osc2_level=0.5)
    preset_ext = wt_ext.to_preset("wt_ext")
    with pytest.raises(ValueError, match="external or unknown"):
        build_instrument_from_preset(preset_ext)
    rebuilt_ext = build_instrument_from_preset(preset_ext, allow_external_paths=True)
    assert isinstance(rebuilt_ext, WavetableSynth)


def test_registry_includes_physical_and_spectral_synths() -> None:
    cat = get_instrument_registry().to_catalog()
    assert "PhysicalSynth" in cat
    assert "SpectralSynth" in cat
    assert len(cat["PhysicalSynth"]["presets"]) >= 10
    assert len(cat["SpectralSynth"]["presets"]) >= 8
