"""Comprehensive tests for InstrumentProtocol, InstrumentRegistry, and Preset round-trips."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from vibewhl import (
    SAMPLE_RATE,
    AudioBuffer,
    AutomationLane,
    CCEvent,
    DrumKit,
    FXChain,
    NoteEvent,
    PitchBendEvent,
    SampleInstrument,
    Session,
    SFZInstrument,
    SoundFont,
    Synth,
    Timeline,
)
from vibewhl.assembly.catalog import instrument_catalog
from vibewhl.assembly.presets import build_instrument_from_preset
from vibewhl.assembly.registry import InstrumentRegistry, get_instrument_registry
from vibewhl.assets import DEFAULT_SOUNDFONT, ensure_soundfont
from vibewhl.core.automation import AutomationPoint
from vibewhl.core.midi_fx import MidiFXChain
from vibewhl.core.presets import (
    Preset,
    build_midi_fx_chain_from_preset,
    load_preset,
    preset_from_instrument,
    preset_from_midi_fx_chain,
    save_preset,
)
from vibewhl.instruments.faust_sfx import SFX_PRESETS
from vibewhl.instruments.foley import FOLEY_PRESETS
from vibewhl.instruments.granular import GranularSynth
from vibewhl.instruments.parameterized_synths import (
    FM_PRESETS,
    ORGAN_PRESETS,
    SUBTRACTIVE_PRESETS,
    DrawbarOrgan,
    FMOperator,
    FMSynth,
    SubtractiveSynth,
    SynthModRoute,
)
from vibewhl.instruments.protocol import InstrumentProtocol, ParameterSpec
from vibewhl.instruments.sampler import BeatSlicer, MultiZoneSampler, SampleZone
from vibewhl.instruments.wavetable import WavetableSynth
from vibewhl.theory import TuningSystem
from vibewhl.theory.harmony import Key


def _write_test_wav(
    path: Path, freq: float = 261.625565, duration_s: float = 0.6
) -> Path:
    """Write a deterministic harmonic stereo WAV file for sampler / SFZ tests."""
    n = round(duration_s * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    env = np.minimum(1.0, t / 0.005) * np.exp(-2.5 * t)
    sig = (
        0.55 * np.sin(2.0 * np.pi * freq * t)
        + 0.25 * np.sin(2.0 * np.pi * 2.0 * freq * t)
        + 0.12 * np.sin(2.0 * np.pi * 3.0 * freq * t)
    ) * env
    stereo = np.stack([sig, sig * 0.95], axis=0).astype(np.float32)
    AudioBuffer(stereo).save_wav(path)
    return path


def _write_test_sfz(tmp_path: Path) -> Path:
    """Create a minimal deterministic SFZ instrument in tmp_path."""
    wav_path = _write_test_wav(tmp_path / "c4.wav", freq=261.625565, duration_s=0.8)
    sfz_path = tmp_path / "test_inst.sfz"
    sfz_path.write_text(
        "<group>\n"
        "ampeg_attack=0.005\n"
        "ampeg_release=0.15\n"
        "<region>\n"
        f"sample={wav_path.name}\n"
        "lokey=0\n"
        "hikey=127\n"
        "pitch_keycenter=60\n",
        encoding="utf-8",
    )
    return sfz_path


def _write_drum_wav(path: Path, freq: float = 110.0) -> Path:
    n = round(0.25 * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    sig = 0.7 * np.sin(2.0 * np.pi * freq * np.exp(-6.0 * t) * t) * np.exp(-12.0 * t)
    stereo = np.stack([sig, sig], axis=0).astype(np.float32)
    AudioBuffer(stereo).save_wav(path)
    return path


_ALL_TWELVE_INSTRUMENT_NAMES: tuple[str, ...] = (
    "Synth",
    "WavetableSynth",
    "SFZInstrument",
    "SoundFont",
    "DrumKit",
    "SampleInstrument",
    "BeatSlicer",
    "SubtractiveSynth",
    "FMSynth",
    "DrawbarOrgan",
    "GranularSynth",
    "MultiZoneSampler",
)


@pytest.fixture(scope="module")
def _protocol_matrix_assets(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("protocol_matrix_assets")
    _write_test_wav(root / "tone_c4.wav")
    _write_test_sfz(root)
    return root


def _make_instrument_by_name(name: str, asset_dir: Path) -> tuple[Any, list[NoteEvent]]:
    """Instantiate one of the 12 playable instruments with its test note list."""
    tone_wav = asset_dir / "tone_c4.wav"
    sfz_path = asset_dir / "test_inst.sfz"

    melodic_notes = [
        NoteEvent(
            pitch=60, start_beat=0.0, duration_beats=0.4, velocity=100, channel=0
        ),
        NoteEvent(pitch=64, start_beat=0.4, duration_beats=0.4, velocity=95, channel=0),
    ]
    drum_notes = [
        NoteEvent(
            pitch=36, start_beat=0.0, duration_beats=0.3, velocity=110, channel=9
        ),
        NoteEvent(
            pitch=38, start_beat=0.35, duration_beats=0.3, velocity=105, channel=9
        ),
    ]
    slice_notes = [
        NoteEvent(
            pitch=48, start_beat=0.0, duration_beats=0.35, velocity=110, channel=0
        ),
        NoteEvent(
            pitch=49, start_beat=0.4, duration_beats=0.35, velocity=105, channel=0
        ),
    ]

    factories: dict[str, tuple[Any, list[NoteEvent]]] = {
        "Synth": (Synth("supersaw"), melodic_notes),
        "WavetableSynth": (WavetableSynth(), melodic_notes),
        "SFZInstrument": (SFZInstrument(sfz_path), melodic_notes),
        "SoundFont": (SoundFont.default(), melodic_notes),
        "DrumKit": (DrumKit(), drum_notes),
        "SampleInstrument": (SampleInstrument(tone_wav, root_note=60), melodic_notes),
        "BeatSlicer": (BeatSlicer(tone_wav, num_slices=4), slice_notes),
        "SubtractiveSynth": (
            SubtractiveSynth.from_preset("acid_pluck"),
            melodic_notes,
        ),
        "FMSynth": (FMSynth.from_preset("epiano"), melodic_notes),
        "DrawbarOrgan": (DrawbarOrgan.from_preset("jazz_888"), melodic_notes),
        "GranularSynth": (
            GranularSynth(tone_wav, root_note=60, position=0.1, spray=0.05),
            melodic_notes,
        ),
        "MultiZoneSampler": (
            MultiZoneSampler([SampleZone(tone_wav, lokey=0, hikey=127, root_note=60)]),
            melodic_notes,
        ),
    }
    return factories[name]


# ---------------------------------------------------------------------------
# 1. InstrumentProtocol compliance matrix across all 12 playable engines
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", _ALL_TWELVE_INSTRUMENT_NAMES)
def test_instrument_protocol_matrix_all_twelve_instruments(
    name: str, _protocol_matrix_assets: Path
) -> None:
    tl = Timeline(bpm=120.0, beats_per_bar=4)
    duration_beats = 1.0
    expected_samples = tl.beats_to_samples(duration_beats)

    cc_events = [
        CCEvent(controller=64, value=127, beat=0.05, channel=0),
        CCEvent(controller=64, value=0, beat=0.8, channel=0),
        CCEvent(controller=11, value=100, beat=0.0, channel=0),
        CCEvent(controller=74, value=70, beat=0.25, channel=0),
    ]
    pitch_bends = [
        PitchBendEvent(semitones=0.0, beat=0.0, channel=0),
        PitchBendEvent(semitones=2.0, beat=0.2, channel=0),
        PitchBendEvent(semitones=-1.5, beat=0.6, channel=0),
    ]
    # Non-12-TET tuning (detuned by +50 cents across the scale)
    detuned = TuningSystem.from_cents(
        [i * 100.0 + 50.0 for i in range(1, 13)], name="detuned_50c"
    )

    assert len(_ALL_TWELVE_INSTRUMENT_NAMES) == 12
    inst, notes = _make_instrument_by_name(name, _protocol_matrix_assets)

    # 1. Runtime protocol check
    assert isinstance(inst, InstrumentProtocol), (
        f"{name} does not satisfy InstrumentProtocol"
    )

    # 2. Parameter metadata checks
    defaults = inst.parameter_defaults()
    specs = inst.parameter_specs()
    assert isinstance(defaults, dict) and len(defaults) > 0, (
        f"{name}: empty parameter_defaults()"
    )
    assert isinstance(specs, dict) and len(specs) > 0, (
        f"{name}: empty parameter_specs()"
    )
    assert set(defaults.keys()) == set(specs.keys()), (
        f"{name}: defaults/specs keys mismatch"
    )
    for pname, spec in specs.items():
        assert isinstance(spec, ParameterSpec), f"{name}.{pname} not ParameterSpec"
        assert np.isfinite(spec.default)
        if spec.min_value is not None and spec.max_value is not None:
            assert spec.min_value <= spec.max_value

    # Baseline render (SFZInstrument appends tail_seconds by default, so allow >= expected_samples)
    base = inst.render(notes, timeline=tl, duration_beats=duration_beats)
    assert base.shape[0] == 2 and base.shape[1] >= expected_samples, (
        f"{name}: bad base shape {base.shape}"
    )
    assert base.data.dtype == np.float32
    assert base.sample_rate == SAMPLE_RATE
    assert float(np.max(np.abs(base.data))) > 1e-4, f"{name}: silent base render"

    ch = notes[0].channel
    inst_cc = [
        CCEvent(controller=ev.controller, value=ev.value, beat=ev.beat, channel=ch)
        for ev in cc_events
    ]
    inst_pb = [
        PitchBendEvent(semitones=ev.semitones, beat=ev.beat, channel=ch)
        for ev in pitch_bends
    ]

    # 3. cc_events support
    cc_buf = inst.render(
        notes, timeline=tl, duration_beats=duration_beats, cc_events=inst_cc
    )
    assert cc_buf.shape[0] == 2 and cc_buf.shape[1] >= expected_samples
    assert cc_buf.data.dtype == np.float32
    assert float(np.max(np.abs(cc_buf.data))) > 1e-4, f"{name}: silent cc_events render"

    # 4. pitch_bends support
    pb_buf = inst.render(
        notes, timeline=tl, duration_beats=duration_beats, pitch_bends=inst_pb
    )
    assert pb_buf.shape == base.shape
    assert pb_buf.data.dtype == np.float32
    assert float(np.max(np.abs(pb_buf.data))) > 1e-4, (
        f"{name}: silent pitch_bends render"
    )
    assert not np.allclose(pb_buf.data, base.data, atol=1e-4), (
        f"{name}: pitch_bends had no effect"
    )

    # 5. tuning support
    tun_buf = inst.render(
        notes, timeline=tl, duration_beats=duration_beats, tuning=detuned
    )
    assert tun_buf.shape == base.shape
    assert tun_buf.data.dtype == np.float32
    assert float(np.max(np.abs(tun_buf.data))) > 1e-4, f"{name}: silent tuning render"
    assert not np.allclose(tun_buf.data, base.data, atol=1e-4), (
        f"{name}: tuning had no effect"
    )

    # 6. param_automation support
    if "gain" in defaults:
        auto_param = "gain"
        auto_curve = np.linspace(0.15, 0.45, expected_samples, dtype=np.float32)
    elif "cutoff_hz" in defaults:
        auto_param = "cutoff_hz"
        auto_curve = np.linspace(400.0, 2000.0, expected_samples, dtype=np.float32)
    elif "cutoff" in defaults:
        auto_param = "cutoff"
        auto_curve = np.linspace(400.0, 2000.0, expected_samples, dtype=np.float32)
    else:
        auto_param = "master_level"
        auto_curve = np.linspace(0.15, 0.45, expected_samples, dtype=np.float32)

    auto_buf = inst.render(
        notes,
        timeline=tl,
        duration_beats=duration_beats,
        param_automation={auto_param: auto_curve},
    )
    assert auto_buf.shape == base.shape
    assert auto_buf.data.dtype == np.float32
    assert float(np.max(np.abs(auto_buf.data))) > 1e-4, (
        f"{name}: silent param_automation render"
    )
    assert not np.allclose(auto_buf.data, base.data, atol=1e-4), (
        f"{name}: param_automation had no effect"
    )


# ---------------------------------------------------------------------------
# 2. SoundFont._render_meltysynth bank selection (CC0 & CC32 before 0xC0)
# ---------------------------------------------------------------------------


def test_soundfont_meltysynth_bank_selection_dispatches_cc0_and_cc32(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vibewhl.instruments._vendor import meltysynth as ms

    sf = SoundFont(ensure_soundfont(DEFAULT_SOUNDFONT), backend="meltysynth")
    tl = Timeline(bpm=120.0, beats_per_bar=4)
    notes = [
        NoteEvent(
            pitch=60, start_beat=0.0, duration_beats=0.5, velocity=100, channel=0
        ),
        NoteEvent(
            pitch=36, start_beat=0.0, duration_beats=0.5, velocity=110, channel=9
        ),
    ]

    recorded: list[tuple[int, int, int, int]] = []
    seen_synths: list[Any] = []
    orig_process = ms.Synthesizer.process_midi_message

    def spy_process(
        self: Any, channel: int, command: int, data1: int, data2: int
    ) -> None:
        if self not in seen_synths:
            seen_synths.append(self)
        recorded.append((channel, command, data1, data2))
        orig_process(self, channel, command, data1, data2)

    monkeypatch.setattr(ms.Synthesizer, "process_midi_message", spy_process)

    buf = sf.render(
        notes,
        timeline=tl,
        duration_beats=1.0,
        programs={0: 5, 9: 0},
        banks={0: 2, 9: 128},
    )
    assert buf.shape == (2, tl.beats_to_samples(1.0))
    assert buf.data.dtype == np.float32

    # Check channel 0: CC0 (bank_msb=2), CC32 (bank_lsb=0), then Program Change (5)
    ch0_msgs = [m for m in recorded if m[0] == 0 and m[1] in (0xB0, 0xC0)]
    idx_cc0 = ch0_msgs.index((0, 0xB0, 0, 2))
    idx_cc32 = ch0_msgs.index((0, 0xB0, 32, 0))
    idx_pc = ch0_msgs.index((0, 0xC0, 5, 0))
    assert idx_cc0 < idx_cc32 < idx_pc

    # Check channel 9: bank 128 -> CC0 value 0 (since meltysynth adds +128 on percussion ch 9)
    ch9_msgs = [m for m in recorded if m[0] == 9 and m[1] in (0xB0, 0xC0)]
    idx9_cc0 = ch9_msgs.index((9, 0xB0, 0, 0))
    idx9_cc32 = ch9_msgs.index((9, 0xB0, 32, 0))
    idx9_pc = ch9_msgs.index((9, 0xC0, 0, 0))
    assert idx9_cc0 < idx9_cc32 < idx9_pc

    # Verify synthesizer internal bank_number state matches requested banks
    assert len(seen_synths) == 1
    assert seen_synths[0]._channels[0].bank_number == 2
    assert seen_synths[0]._channels[9].bank_number == 128


def test_soundfont_meltysynth_and_fluidsynth_bank_parity() -> None:
    tl = Timeline(bpm=120.0, beats_per_bar=4)
    notes = [
        NoteEvent(
            pitch=60, start_beat=0.0, duration_beats=0.8, velocity=100, channel=0
        ),
        NoteEvent(
            pitch=36, start_beat=0.0, duration_beats=0.5, velocity=110, channel=9
        ),
    ]
    sf_melty = SoundFont(ensure_soundfont(DEFAULT_SOUNDFONT), backend="meltysynth")
    buf_melty = sf_melty.render(
        notes,
        timeline=tl,
        duration_beats=1.0,
        programs={0: 0, 9: 0},
        banks={0: 0, 9: 128},
    )
    assert buf_melty.shape == (2, tl.beats_to_samples(1.0))
    assert float(np.max(np.abs(buf_melty.data))) > 0.01

    try:
        sf_fluid = SoundFont(ensure_soundfont(DEFAULT_SOUNDFONT), backend="fluidsynth")
        buf_fluid = sf_fluid.render(
            notes,
            timeline=tl,
            duration_beats=1.0,
            programs={0: 0, 9: 0},
            banks={0: 0, 9: 128},
        )
    except RuntimeError:
        # FluidSynth shared library not installed in environment
        return
    assert buf_fluid.shape == buf_melty.shape
    assert float(np.max(np.abs(buf_fluid.data))) > 0.01


# ---------------------------------------------------------------------------
# 3. Session automation across WavetableSynth, SFZInstrument, SampleInstrument, Synth
# ---------------------------------------------------------------------------


def test_session_automates_all_protocol_instruments(tmp_path: Path) -> None:
    tone_wav = _write_test_wav(tmp_path / "sess_tone.wav")
    sfz_path = _write_test_sfz(tmp_path)

    notes = [
        NoteEvent(pitch=60, start_beat=0.0, duration_beats=3.5, velocity=100),
        NoteEvent(pitch=64, start_beat=4.0, duration_beats=3.5, velocity=100),
    ]

    def _run_session(with_automation: bool, out_name: str) -> dict[str, AudioBuffer]:
        session = Session(bpm=120.0, bars=2, title=out_name)
        session.add_instrument_track("wt", WavetableSynth(), pattern=notes)
        session.add_instrument_track("sfz", SFZInstrument(sfz_path), pattern=notes)
        session.add_instrument_track(
            "smp", SampleInstrument(tone_wav, root_note=60), pattern=notes
        )
        session.add_instrument_track("faust", Synth("supersaw"), pattern=notes)

        if with_automation:
            cutoff_lane = AutomationLane(
                [AutomationPoint(0.0, 300.0), AutomationPoint(8.0, 6000.0)]
            )
            gain_lane = AutomationLane(
                [AutomationPoint(0.0, 0.2), AutomationPoint(8.0, 1.0)]
            )
            session.add_automation("wt", "cutoff_hz", cutoff_lane)
            session.add_automation("sfz", "cutoff_hz", cutoff_lane)
            session.add_automation("smp", "gain", gain_lane)
            session.add_automation("faust", "cutoff", cutoff_lane)

        bundle = session.render(out_dir=tmp_path / out_name)
        return {
            name: AudioBuffer.load_wav(bundle.stems_dir / f"{name}.wav")
            for name in ("wt", "sfz", "smp", "faust")
        }

    dry_stems = _run_session(False, "sess_dry")
    auto_stems = _run_session(True, "sess_auto")

    for name in ("wt", "sfz", "smp", "faust"):
        assert float(np.max(np.abs(auto_stems[name].data))) > 1e-4, (
            f"{name}: silent automated stem"
        )
        assert not np.allclose(
            auto_stems[name].data, dry_stems[name].data, atol=1e-3
        ), f"{name}: Session automation produced no audible change"


# ---------------------------------------------------------------------------
# 4. Central InstrumentRegistry, omitted generators, SFX namespaces, param ranges
# ---------------------------------------------------------------------------


def test_instrument_registry_and_catalog_completeness() -> None:
    registry = get_instrument_registry()
    assert isinstance(registry, InstrumentRegistry)

    # All 12 underlying registries aggregated
    registries = registry.list_registries()
    expected_registries = {
        "faust_synths",
        "world_synths",
        "subtractive_presets",
        "fm_presets",
        "organ_presets",
        "faust_sfx",
        "foley",
        "drum_presets",
        "soundfonts",
        "sfz_banks",
        "starter_sfz",
        "sample_library",
    }
    assert expected_registries.issubset(set(registries.keys()))
    assert registries["subtractive_presets"] is SUBTRACTIVE_PRESETS
    assert registries["fm_presets"] is FM_PRESETS
    assert registries["organ_presets"] is ORGAN_PRESETS

    # Both InstrumentRegistry.to_catalog() and instrument_catalog() are JSON-serializable
    reg_catalog = registry.to_catalog()
    json.dumps(reg_catalog)
    catalog = instrument_catalog()
    json.dumps(catalog)
    for omitted_gen in (
        "render_drumsynth",
        "design_sound",
        "render_kicker",
        "render_sfxr",
        "sms_synth",
    ):
        assert omitted_gen in catalog, (
            f"{omitted_gen} missing from instrument_catalog()"
        )
        assert "description" in catalog[omitted_gen]
        assert "parameters" in catalog[omitted_gen]

    # Bare public presets + disambiguated qualified_presets across catalog entries
    sfx_entry = catalog["SFX"]
    foley_entry = catalog["Foley"]
    drum_entry = catalog["DrumKit"]
    sfxr_entry = catalog["render_sfxr"]
    design_entry = catalog["design_sound"]
    assert sfx_entry["namespace"] == "faust_sfx"
    assert foley_entry["namespace"] == "foley"
    for entry in (sfx_entry, foley_entry, drum_entry, sfxr_entry, design_entry):
        assert all(":" not in p for p in entry["presets"])
    assert all(p.startswith("faust_sfx:") for p in sfx_entry["qualified_presets"])
    assert all(p.startswith("foley:") for p in foley_entry["qualified_presets"])
    assert all(p.startswith("drum_kit:") for p in drum_entry["qualified_presets"])
    assert all(p.startswith("drum_kit:") for p in design_entry["qualified_presets"])
    assert all(p.startswith("sfxr:") for p in sfxr_entry["qualified_presets"])

    sfx_entries = registry.list_entries(category="sfx")
    assert "SFX" in sfx_entries and "render_sfxr" in sfx_entries

    # Every Faust SFX and Foley preset is exposed bare in presets and qualified in qualified_presets
    for k in SFX_PRESETS:
        assert k in sfx_entry["presets"]
        assert f"faust_sfx:{k}" in sfx_entry["qualified_presets"]
    for k in FOLEY_PRESETS:
        assert k in foley_entry["presets"]
        assert f"foley:{k}" in foley_entry["qualified_presets"]

    # Resolving namespaced SFX produces valid canonical AudioBuffers
    for ns_name, kwargs in [
        ("faust_sfx:laser", {"duration_seconds": 0.25}),
        ("drum_kit:b-fx-riser", {}),
        ("sfxr:laser", {"seed": 7}),
        ("foley:boing", {}),
    ]:
        buf = registry.resolve_sfx(ns_name, **kwargs)
        assert isinstance(buf, AudioBuffer)
        assert buf.shape[0] == 2
        assert buf.data.dtype == np.float32
        assert buf.sample_rate == SAMPLE_RATE
        assert float(np.max(np.abs(buf.data))) > 1e-4

    # Parameter ranges are populated from parameter_specs() for all 12 playable instruments
    for inst_name in (
        "Synth",
        "SubtractiveSynth",
        "FMSynth",
        "DrawbarOrgan",
        "WavetableSynth",
        "SFZInstrument",
        "SoundFont",
        "DrumKit",
        "SampleInstrument",
        "MultiZoneSampler",
        "GranularSynth",
        "BeatSlicer",
    ):
        assert inst_name in reg_catalog, (
            f"{inst_name} missing from InstrumentRegistry.to_catalog()"
        )
        assert inst_name in catalog, f"{inst_name} missing from instrument_catalog()"
        params = catalog[inst_name]["parameters"]
        assert isinstance(params, list) and len(params) > 0
        bounded_count = sum(1 for meta in params if meta.get("range") is not None)
        assert bounded_count > 0, (
            f"{inst_name}: no parameter ranges populated in catalog"
        )
        assert "parameter_specs" in catalog[inst_name]
        assert len(catalog[inst_name]["parameter_specs"]) > 0
        assert "parameter_specs" in reg_catalog[inst_name]
        assert len(reg_catalog[inst_name]["parameter_specs"]) > 0

    assert set(catalog["SubtractiveSynth"]["presets"]) == set(SUBTRACTIVE_PRESETS)
    assert set(catalog["FMSynth"]["presets"]) == set(FM_PRESETS)
    assert set(catalog["DrawbarOrgan"]["presets"]) == set(ORGAN_PRESETS)


# ---------------------------------------------------------------------------
# 5. Lossless Preset round-tripping for all 7 instruments + legacy compatibility
# ---------------------------------------------------------------------------


def test_lossless_preset_round_trip_all_seven_instruments(tmp_path: Path) -> None:
    tl = Timeline(bpm=120.0, beats_per_bar=4)
    tone_wav = _write_test_wav(tmp_path / "rt_tone.wav")
    kick_wav = _write_drum_wav(tmp_path / "rt_kick.wav", freq=90.0)
    kick_hard_wav = _write_drum_wav(tmp_path / "rt_kick_hard.wav", freq=130.0)
    hat_wav = _write_drum_wav(tmp_path / "rt_hat.wav", freq=800.0)
    sfz_path = _write_test_sfz(tmp_path)

    # 1. Synth (preserving oversample, num_voices, params)
    synth = Synth(
        "supersaw",
        params={"cutoff": 1450.0, "detune": 0.28},
        num_voices=12,
        oversample=2,
    )
    synth_p = synth.to_preset(name="synth_rt")
    save_preset(synth_p, tmp_path / "synth_rt.json")
    synth_rebuilt = build_instrument_from_preset(
        load_preset(tmp_path / "synth_rt.json")
    )
    assert isinstance(synth_rebuilt, Synth)
    assert synth_rebuilt.preset == "supersaw"
    assert synth_rebuilt.num_voices == 12
    assert synth_rebuilt.oversample == 2
    assert synth_rebuilt.params["cutoff"] == pytest.approx(1450.0)
    assert synth_rebuilt.params["detune"] == pytest.approx(0.28)

    # 2. WavetableSynth
    wt = WavetableSynth(
        wavetable="moog",
        wavetable_b="sqr",
        morph=0.42,
        unison_detune_cents=18.5,
        cutoff_hz=2400.0,
        resonance=0.85,
        env_amount=1200.0,
        attack_s=0.02,
        decay_s=0.3,
        sustain=0.65,
        release_s=0.25,
    )
    wt_p = preset_from_instrument(wt, name="wt_rt")
    save_preset(wt_p, tmp_path / "wt_rt.json")
    wt_rebuilt = build_instrument_from_preset(load_preset(tmp_path / "wt_rt.json"))
    assert isinstance(wt_rebuilt, WavetableSynth)
    assert wt_rebuilt.morph == pytest.approx(0.42)
    assert wt_rebuilt.unison_detune_cents == pytest.approx(18.5)
    assert wt_rebuilt.cutoff_hz == pytest.approx(2400.0)
    assert wt_rebuilt.resonance == pytest.approx(0.85)
    assert wt_rebuilt.env_amount == pytest.approx(1200.0)

    # 3. SFZInstrument
    sfz = SFZInstrument(
        sfz_path,
        gain=0.85,
        tail_seconds=0.75,
        active_keyswitch=24,
        release_override=0.22,
        enable_release_triggers=False,
        seed=42,
        cutoff_hz=3200.0,
        resonance_db=3.5,
    )
    sfz_p = sfz.to_preset(name="sfz_rt")
    save_preset(sfz_p, tmp_path / "sfz_rt.json")
    sfz_rebuilt = build_instrument_from_preset(
        load_preset(tmp_path / "sfz_rt.json"),
        allowed_root=tmp_path,
    )
    assert isinstance(sfz_rebuilt, SFZInstrument)
    assert sfz_rebuilt.sfz_path.resolve() == sfz_path.resolve()
    assert sfz_rebuilt.gain == pytest.approx(0.85)
    assert sfz_rebuilt.tail_seconds == pytest.approx(0.75)
    assert sfz_rebuilt.active_keyswitch == 24
    assert sfz_rebuilt.release_override == pytest.approx(0.22)
    assert sfz_rebuilt.enable_release_triggers is False
    assert sfz_rebuilt.seed == 42
    assert sfz_rebuilt.cutoff_hz == pytest.approx(3200.0)
    assert sfz_rebuilt.resonance_db == pytest.approx(3.5)

    # 4. SoundFont (programs, banks, gain, backend)
    sf = SoundFont(
        ensure_soundfont(DEFAULT_SOUNDFONT),
        backend="meltysynth",
        programs={0: 24, 1: 48},
        banks={0: 1, 9: 128},
        gain=0.75,
    )
    sf_p = sf.to_preset(name="sf_rt")
    save_preset(sf_p, tmp_path / "sf_rt.json")
    sf_rebuilt = build_instrument_from_preset(
        load_preset(tmp_path / "sf_rt.json"),
        allow_external_paths=True,
    )
    assert isinstance(sf_rebuilt, SoundFont)
    assert sf_rebuilt.backend == "meltysynth"
    assert sf_rebuilt.programs == {0: 24, 1: 48}
    assert sf_rebuilt.banks == {0: 1, 9: 128}
    assert sf_rebuilt.gain == pytest.approx(0.75)

    # 5. DrumKit (pad gain/pan/tune, velocity layers, round-robin, choke groups, FX)
    kit = DrumKit(choke_groups={1: {42, 46}}, choke_fade_ms=12.0)
    kit.set_pad(
        36,
        [
            (1, 80, str(kick_wav)),
            (81, 127, str(kick_hard_wav)),
        ],
        gain_db=-1.5,
        pan=-0.2,
        tune_semitones=1.5,
        fx=FXChain().highpass(35.0),
    )
    kit.set_pad(42, str(hat_wav), gain_db=-3.0, pan=0.25)
    kit.set_pad(46, "drums/hihat_opened01", gain_db=-2.0, pan=0.25)

    kit_p = kit.to_preset(name="kit_rt")
    save_preset(kit_p, tmp_path / "kit_rt.json")
    kit_rebuilt = build_instrument_from_preset(
        load_preset(tmp_path / "kit_rt.json"),
        allowed_root=tmp_path,
    )
    assert isinstance(kit_rebuilt, DrumKit)
    assert kit_rebuilt.choke_groups == {1: [42, 46]}
    assert kit_rebuilt.choke_fade_ms == pytest.approx(12.0)
    assert 36 in kit_rebuilt.pad_configs
    cfg36 = kit_rebuilt.pad_configs[36]
    assert len(cfg36.layers) == 2
    assert cfg36.layers[0].lovel == 1 and cfg36.layers[0].hivel == 80
    assert cfg36.layers[1].lovel == 81 and cfg36.layers[1].hivel == 127
    assert cfg36.gain_db == pytest.approx(-1.5)
    assert cfg36.pan == pytest.approx(-0.2)
    assert cfg36.tune_semitones == pytest.approx(1.5)
    assert cfg36.fx is not None and len(cfg36.fx.stages) == 1

    # Verify rebuilt DrumKit renders identically to original
    drum_notes = [
        NoteEvent(pitch=36, start_beat=0.0, duration_beats=0.3, velocity=60, channel=9),
        NoteEvent(
            pitch=36, start_beat=0.5, duration_beats=0.3, velocity=115, channel=9
        ),
        NoteEvent(
            pitch=46, start_beat=0.75, duration_beats=0.5, velocity=95, channel=9
        ),
        NoteEvent(pitch=42, start_beat=1.0, duration_beats=0.2, velocity=95, channel=9),
    ]
    orig_kit_buf = kit.render(drum_notes, timeline=tl, duration_beats=2.0)
    rebuilt_kit_buf = kit_rebuilt.render(drum_notes, timeline=tl, duration_beats=2.0)
    assert np.allclose(orig_kit_buf.data, rebuilt_kit_buf.data, atol=1e-5)

    # 6. SampleInstrument
    smp = SampleInstrument(
        tone_wav, root_note=62, start_frac=0.05, end_frac=0.9, reverse=True
    )
    smp_p = smp.to_preset(name="smp_rt")
    save_preset(smp_p, tmp_path / "smp_rt.json")
    smp_rebuilt = build_instrument_from_preset(
        load_preset(tmp_path / "smp_rt.json"),
        allowed_root=tmp_path,
    )
    assert isinstance(smp_rebuilt, SampleInstrument)
    assert smp_rebuilt.root_note == 62
    assert smp_rebuilt.start_frac == pytest.approx(0.05)
    assert smp_rebuilt.end_frac == pytest.approx(0.9)
    assert smp_rebuilt.reverse is True

    # 7. BeatSlicer
    slicer = BeatSlicer(tone_wav, num_slices=4, base_note=50, fade_ms=4.5)
    slicer_p = slicer.to_preset(name="slicer_rt")
    save_preset(slicer_p, tmp_path / "slicer_rt.json")
    slicer_rebuilt = build_instrument_from_preset(
        load_preset(tmp_path / "slicer_rt.json"),
        allowed_root=tmp_path,
    )
    assert isinstance(slicer_rebuilt, BeatSlicer)
    assert slicer_rebuilt.num_slices == 4
    assert slicer_rebuilt.base_note == 50
    assert slicer_rebuilt.fade_ms == pytest.approx(4.5)
    assert len(slicer_rebuilt.slices) == len(slicer.slices)


def test_legacy_preset_json_backward_compatibility(tmp_path: Path) -> None:
    """Older Preset JSON files without new fields must still load and instantiate cleanly."""
    legacy_drum_json = {
        "schema_version": 1,
        "kind": "drum_kit",
        "name": "legacy_kit",
        "instrument": "drum_kit",
        "params": {"pads": {"36": "kick_808", "38": "snare_808"}},
    }
    p_path = tmp_path / "legacy_kit.json"
    p_path.write_text(json.dumps(legacy_drum_json), encoding="utf-8")
    kit = build_instrument_from_preset(load_preset(p_path))
    assert isinstance(kit, DrumKit)
    assert 36 in kit.pads and 38 in kit.pads

    legacy_synth = Preset(
        kind="synth",
        name="legacy_synth",
        instrument="pluck",
        params={"cutoff": 1800.0},
    )
    synth = build_instrument_from_preset(legacy_synth)
    assert isinstance(synth, Synth)
    assert synth.preset == "pluck"
    assert synth.params["cutoff"] == pytest.approx(1800.0)


def test_synth_from_preset_blocks_custom_dsp_by_default() -> None:
    """Security: arbitrary Faust dsp_code in presets must be rejected unless allow_custom_dsp=True."""
    custom_dsp = (
        'import("stdfaust.lib");\n'
        'freq = hslider("freq", 440, 20, 20000, 1);\n'
        'gain = hslider("gain", 0.5, 0, 1, 0.01);\n'
        'gate = button("gate");\n'
        "process = os.osc(freq) * gain * gate <: _, _;\n"
    )
    preset = Preset(
        kind="synth",
        name="untrusted_dsp",
        instrument="custom",
        params={"dsp_code": custom_dsp},
    )
    with pytest.raises(ValueError, match="allow_custom_dsp"):
        Synth.from_preset(preset)
    with pytest.raises(ValueError, match="allow_custom_dsp"):
        build_instrument_from_preset(preset)

    allowed = Synth.from_preset(preset, allow_custom_dsp=True)
    assert isinstance(allowed, Synth)
    assert allowed.dsp_code == custom_dsp

    allowed_via_builder = build_instrument_from_preset(preset, allow_custom_dsp=True)
    assert isinstance(allowed_via_builder, Synth)
    assert allowed_via_builder.dsp_code == custom_dsp


def test_drumkit_from_preset_rejects_disallowed_fx_stage() -> None:
    """Security: DrumKit.from_preset must enforce FX_STAGE_REGISTRY allowlist (no arbitrary getattr)."""
    bad_preset = Preset(
        kind="drum_kit",
        name="bad_fx_kit",
        params={
            "pad_configs": {
                "36": {
                    "gain_db": 0.0,
                    "pan": 0.0,
                    "tune_semitones": 0.0,
                    "layers": [{"source": "b-kick-punchy", "lovel": 0, "hivel": 127}],
                    "fx": [{"type": "process", "params": {}}],
                }
            }
        },
    )
    with pytest.raises(ValueError):
        DrumKit.from_preset(bad_preset)


def test_instrument_catalog_triggers_zero_faust_jit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Security/perf: instrument_catalog() and Synth.default_parameter_specs() must never JIT-compile Faust."""
    import dawdreamer as daw

    def _forbid_render_engine(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(
            "instrument_catalog() must not instantiate DawDreamer RenderEngine"
        )

    monkeypatch.setattr(daw, "RenderEngine", _forbid_render_engine)
    specs = Synth.default_parameter_specs("supersaw")
    assert "cutoff" in specs
    assert "cutoff" in SubtractiveSynth.default_parameter_specs()
    assert "mod_index" in FMSynth.default_parameter_specs()
    assert "rotary_speed" in DrawbarOrgan.default_parameter_specs()
    cat = instrument_catalog()
    assert "Synth" in cat
    assert "SubtractiveSynth" in cat
    assert "FMSynth" in cat
    assert "DrawbarOrgan" in cat


def test_instrument_presets_block_external_paths_by_default(tmp_path: Path) -> None:
    """Security: all six file-backed preset loaders reject external filesystem paths by default."""
    canary_wav = tmp_path / "canary.wav"
    _write_test_wav(canary_wav, freq=440.0, duration_s=0.1)

    canary_sfz = tmp_path / "canary.sfz"
    canary_sfz.write_text(
        f"<region> sample={canary_wav.name} lokey=0 hikey=127 pitch_keycenter=60\n",
        encoding="utf-8",
    )
    canary_sf2 = ensure_soundfont(DEFAULT_SOUNDFONT)

    cases: list[tuple[str, dict[str, Any], Any]] = [
        (
            "sampler",
            {
                "name": "t",
                "kind": "sampler",
                "instrument": str(canary_wav),
                "params": {},
            },
            SampleInstrument,
        ),
        (
            "sampler_fallback",
            {"name": "t", "kind": "sampler", "params": {"path": str(canary_wav)}},
            SampleInstrument,
        ),
        (
            "beat_slicer",
            {
                "name": "t",
                "kind": "beat_slicer",
                "instrument": str(canary_wav),
                "params": {"num_slices": 2},
            },
            BeatSlicer,
        ),
        (
            "beat_slicer_fallback",
            {
                "name": "t",
                "kind": "beat_slicer",
                "params": {"source": str(canary_wav), "num_slices": 2},
            },
            BeatSlicer,
        ),
        (
            "drum_kit_pads",
            {
                "name": "t",
                "kind": "drum_kit",
                "pads": {"36": str(canary_wav)},
                "params": {},
            },
            DrumKit,
        ),
        (
            "drum_kit_pad_configs",
            {
                "name": "t",
                "kind": "drum_kit",
                "params": {
                    "pad_configs": {
                        "36": {
                            "layers": [
                                {"source": str(canary_wav), "lovel": 0, "hivel": 127}
                            ]
                        }
                    }
                },
            },
            DrumKit,
        ),
        (
            "wavetable_a",
            {
                "name": "t",
                "kind": "wavetable",
                "instrument": str(canary_wav),
                "params": {},
            },
            WavetableSynth,
        ),
        (
            "wavetable_b",
            {
                "name": "t",
                "kind": "wavetable",
                "instrument": "moog",
                "params": {"wavetable_b": str(canary_wav)},
            },
            WavetableSynth,
        ),
        (
            "sfz",
            {"name": "t", "kind": "sfz", "instrument": str(canary_sfz), "params": {}},
            SFZInstrument,
        ),
        (
            "sfz_fallback",
            {"name": "t", "kind": "sfz", "params": {"sfz_path": str(canary_sfz)}},
            SFZInstrument,
        ),
        (
            "soundfont",
            {
                "name": "t",
                "kind": "soundfont",
                "instrument": str(canary_sf2),
                "params": {},
            },
            SoundFont,
        ),
        (
            "soundfont_fallback",
            {"name": "t", "kind": "soundfont", "params": {"sf2_path": str(canary_sf2)}},
            SoundFont,
        ),
    ]

    for label, payload, cls in cases:
        p_file = tmp_path / f"{label}.json"
        p_file.write_text(json.dumps(payload), encoding="utf-8")
        preset = load_preset(p_file)
        with pytest.raises(ValueError, match="allowed_root.*allow_external_paths"):
            build_instrument_from_preset(preset)
        with pytest.raises(ValueError, match="allowed_root.*allow_external_paths"):
            cls.from_preset(preset)


def test_instrument_presets_do_not_leak_file_existence(tmp_path: Path) -> None:
    """Security: existing vs non-existing paths both raise ValueError when external paths are disallowed."""
    existing = tmp_path / "exists.wav"
    _write_test_wav(existing, freq=220.0, duration_s=0.05)
    missing = tmp_path / "does_not_exist.wav"

    for target in (existing, missing):
        for preset in (
            Preset(name="s", kind="sampler", instrument=str(target)),
            Preset(
                name="b",
                kind="beat_slicer",
                instrument=str(target),
                params={"num_slices": 2},
            ),
            Preset(name="d", kind="drum_kit", pads={36: str(target)}),
            Preset(
                name="w",
                kind="wavetable",
                instrument="moog",
                params={"wavetable_b": str(target)},
            ),
            Preset(name="z", kind="sfz", instrument=str(target)),
            Preset(name="f", kind="soundfont", instrument=str(target)),
            Preset(name="g", kind="granular", instrument=str(target)),
            Preset(
                name="mz",
                kind="multi_zone_sampler",
                instrument="multi_zone_sampler",
                params={"zones": [{"source": str(target), "root_note": 60}]},
            ),
        ):
            with pytest.raises(ValueError, match="allow_external_paths"):
                build_instrument_from_preset(preset)


def test_instrument_presets_allowed_root_containment_and_symlink_escape(
    tmp_path: Path,
) -> None:
    """Security: allowed_root permits in-root files (and bundled IDs) and blocks traversal/symlinks."""
    project_dir = tmp_path / "project"
    outside_dir = tmp_path / "outside"
    project_dir.mkdir()
    outside_dir.mkdir()

    in_wav = project_dir / "tone.wav"
    out_wav = outside_dir / "secret.wav"
    _write_test_wav(in_wav, freq=440.0, duration_s=0.1)
    _write_test_wav(out_wav, freq=880.0, duration_s=0.1)

    symlink_wav = project_dir / "escape.wav"
    symlink_wav.symlink_to(out_wav)
    traversal_str = str(project_dir / ".." / "outside" / "secret.wav")

    # In-root files succeed with allowed_root=project_dir
    smp = build_instrument_from_preset(
        Preset(name="s", kind="sampler", instrument=str(in_wav)),
        allowed_root=project_dir,
    )
    assert isinstance(smp, SampleInstrument)

    wt = build_instrument_from_preset(
        Preset(
            name="w",
            kind="wavetable",
            instrument=str(in_wav),
            params={"wavetable_b": "sqr"},
        ),
        allowed_root=project_dir,
    )
    assert isinstance(wt, WavetableSynth)

    gran_in = build_instrument_from_preset(
        Preset(name="g_in", kind="granular", instrument=str(in_wav)),
        allowed_root=project_dir,
    )
    assert isinstance(gran_in, GranularSynth)

    mz_in = build_instrument_from_preset(
        Preset(
            name="mz_in",
            kind="multi_zone_sampler",
            instrument="multi_zone_sampler",
            params={"zones": [{"source": str(in_wav), "root_note": 60}]},
        ),
        allowed_root=project_dir,
    )
    assert isinstance(mz_in, MultiZoneSampler)

    # allow_external_paths=True succeeds for trusted presets
    gran_ext = GranularSynth.from_preset(
        Preset(name="g_ext", kind="granular", instrument=str(out_wav)),
        allow_external_paths=True,
    )
    assert isinstance(gran_ext, GranularSynth)
    mz_ext = MultiZoneSampler.from_preset(
        Preset(
            name="mz_ext",
            kind="multi_zone_sampler",
            instrument="multi_zone_sampler",
            params={"zones": [{"source": str(out_wav), "root_note": 60}]},
        ),
        allow_external_paths=True,
    )
    assert isinstance(mz_ext, MultiZoneSampler)

    # Traversal and symlink escapes outside allowed_root are rejected with ValueError
    for bad_path in (str(out_wav), traversal_str, str(symlink_wav)):
        for preset in (
            Preset(name="s", kind="sampler", instrument=bad_path),
            Preset(
                name="b",
                kind="beat_slicer",
                instrument=bad_path,
                params={"num_slices": 2},
            ),
            Preset(name="d", kind="drum_kit", pads={36: bad_path}),
            Preset(
                name="w",
                kind="wavetable",
                instrument="moog",
                params={"wavetable_b": bad_path},
            ),
            Preset(name="z", kind="sfz", instrument=bad_path),
            Preset(name="f", kind="soundfont", instrument=bad_path),
            Preset(name="g", kind="granular", instrument=bad_path),
            Preset(
                name="mz",
                kind="multi_zone_sampler",
                instrument="multi_zone_sampler",
                params={"zones": [{"source": bad_path, "root_note": 60}]},
            ),
            Preset(
                name="rack_nested_g",
                kind="instrument_rack",
                layers=[
                    {
                        "name": "g_layer",
                        "instrument": {
                            "name": "g_sub",
                            "kind": "granular",
                            "instrument": bad_path,
                        },
                    },
                ],
            ),
            Preset(
                name="rack_nested_mz",
                kind="instrument_rack",
                layers=[
                    {
                        "name": "mz_layer",
                        "instrument": {
                            "name": "mz_sub",
                            "kind": "multi_zone_sampler",
                            "instrument": "multi_zone_sampler",
                            "params": {
                                "zones": [{"source": bad_path, "root_note": 60}]
                            },
                        },
                    },
                ],
            ),
        ):
            with pytest.raises(ValueError, match="allowed_root"):
                build_instrument_from_preset(preset, allowed_root=project_dir)

    # SFZInstrument.from_preset passes root_dir=allowed_root so nested sample=/#include stay confined
    sub_dir = project_dir / "nested"
    sub_dir.mkdir()
    ok_sfz = sub_dir / "ok.sfz"
    ok_sfz.write_text(
        "<region> sample=../tone.wav lokey=0 hikey=127 pitch_keycenter=60\n",
        encoding="utf-8",
    )
    sfz_ok = build_instrument_from_preset(
        Preset(name="sfz_ok", kind="sfz", instrument=str(ok_sfz)),
        allowed_root=project_dir,
    )
    assert isinstance(sfz_ok, SFZInstrument)
    assert sfz_ok.root_dir == project_dir.resolve()

    escape_sfz = sub_dir / "escape.sfz"
    escape_sfz.write_text(
        "<region> sample=../../outside/secret.wav lokey=0 hikey=127 pitch_keycenter=60\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="escapes allowed root"):
        build_instrument_from_preset(
            Preset(name="sfz_esc", kind="sfz", instrument=str(escape_sfz)),
            allowed_root=project_dir,
        )


def test_instrument_presets_allow_external_paths_and_bundled_without_cwd_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Trusted allow_external_paths=True works; bundled/registry IDs work without CWD probing."""
    local_wav = tmp_path / "local.wav"
    _write_test_wav(local_wav, freq=330.0, duration_s=0.1)
    local_sfz = tmp_path / "local.sfz"
    local_sfz.write_text(
        f"<region> sample={local_wav.name} lokey=0 hikey=127 pitch_keycenter=60\n",
        encoding="utf-8",
    )

    assert isinstance(
        build_instrument_from_preset(
            Preset(name="s", kind="sampler", instrument=str(local_wav)),
            allow_external_paths=True,
        ),
        SampleInstrument,
    )
    assert isinstance(
        build_instrument_from_preset(
            Preset(
                name="b",
                kind="beat_slicer",
                instrument=str(local_wav),
                params={"num_slices": 2},
            ),
            allow_external_paths=True,
        ),
        BeatSlicer,
    )
    assert isinstance(
        build_instrument_from_preset(
            Preset(name="d", kind="drum_kit", pads={36: str(local_wav)}),
            allow_external_paths=True,
        ),
        DrumKit,
    )
    assert isinstance(
        build_instrument_from_preset(
            Preset(
                name="w",
                kind="wavetable",
                instrument=str(local_wav),
                params={"wavetable_b": str(local_wav)},
            ),
            allow_external_paths=True,
        ),
        WavetableSynth,
    )
    assert isinstance(
        build_instrument_from_preset(
            Preset(name="z", kind="sfz", instrument=str(local_sfz)),
            allow_external_paths=True,
        ),
        SFZInstrument,
    )

    # Bundled/registry identifiers work by default (no opt-in needed)
    assert isinstance(
        build_instrument_from_preset(
            Preset(name="sfz_p", kind="sfz", instrument="piano")
        ),
        SFZInstrument,
    )
    assert isinstance(
        build_instrument_from_preset(
            Preset(
                name="sf_reg",
                kind="soundfont",
                instrument=DEFAULT_SOUNDFONT,
                params={"backend": "meltysynth"},
            )
        ),
        SoundFont,
    )

    # Bundled IDs must NOT probe/read a shadowing file in CWD when external paths are disallowed
    shadow_dir = tmp_path / "cwd_shadow"
    (shadow_dir / "drums").mkdir(parents=True)
    (shadow_dir / "drums" / "kick01").write_bytes(b"NOT_A_VALID_WAV_FILE")
    (shadow_dir / "shapes").mkdir(parents=True)
    (shadow_dir / "shapes" / "additive.wav").write_bytes(b"NOT_A_VALID_WAV_FILE")
    monkeypatch.chdir(shadow_dir)

    assert isinstance(
        build_instrument_from_preset(
            Preset(name="s_b", kind="sampler", instrument="drums/kick01")
        ),
        SampleInstrument,
    )
    assert isinstance(
        build_instrument_from_preset(
            Preset(
                name="b_b",
                kind="beat_slicer",
                instrument="drums/kick01",
                params={"num_slices": 2},
            )
        ),
        BeatSlicer,
    )
    assert isinstance(
        build_instrument_from_preset(
            Preset(name="d_b", kind="drum_kit", pads={36: "drums/kick01"})
        ),
        DrumKit,
    )
    assert isinstance(
        build_instrument_from_preset(
            Preset(
                name="w_b",
                kind="wavetable",
                instrument="moog",
                params={"wavetable_b": "shapes/additive.wav"},
            )
        ),
        WavetableSynth,
    )


# ---------------------------------------------------------------------------
# 6. Automation validation & lossless presets for the 5 new engines + MidiFXChain
# ---------------------------------------------------------------------------


def test_multizone_and_granular_param_automation_validation(tmp_path: Path) -> None:
    tl = Timeline(bpm=120.0)
    tone_wav = _write_test_wav(tmp_path / "auto_tone.wav")
    notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=100)]

    mz = MultiZoneSampler([SampleZone(tone_wav, lokey=0, hikey=127, root_note=60)])
    base_mz = mz.render(notes, timeline=tl, duration_beats=1.5)
    half_mz = mz.render(
        notes, timeline=tl, duration_beats=1.5, param_automation={"gain": 0.5}
    )
    assert np.allclose(half_mz.data, base_mz.data * 0.5, atol=1e-5)
    with pytest.raises(ValueError, match="has no automatable parameter"):
        mz.render(
            notes,
            timeline=tl,
            duration_beats=1.5,
            param_automation={"nonexistent": 0.5},
        )

    gran = GranularSynth(tone_wav, root_note=60, position=0.1, seed=11)
    base_g = gran.render(notes, timeline=tl, duration_beats=1.5)
    alias_g = gran.render(
        notes,
        timeline=tl,
        duration_beats=1.5,
        param_automation={"scan_position": 0.65, "cutoff": 700.0},
    )
    assert alias_g.shape == base_g.shape
    assert not np.allclose(alias_g.data, base_g.data, atol=1e-4)
    with pytest.raises(ValueError, match="has no automatable parameter"):
        gran.render(
            notes, timeline=tl, duration_beats=1.5, param_automation={"bad_param": 1.0}
        )


def test_lossless_preset_round_trip_five_new_engines(tmp_path: Path) -> None:
    tl = Timeline(bpm=120.0)
    tone_wav = _write_test_wav(tmp_path / "new_engine_tone.wav")
    notes = [
        NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.8, velocity=105),
        NoteEvent(pitch=64, start_beat=0.4, duration_beats=0.8, velocity=95),
    ]

    # 1. SubtractiveSynth (declarative, no dsp_code, preserves mod_routes & topology)
    sub = SubtractiveSynth(
        preset="acid_pluck",
        osc1_waveform="pwm",
        filter_mode="lp24",
        cutoff=1350.0,
        resonance=0.55,
        unison_voices=3,
        mod_routes=[SynthModRoute("lfo1", "cutoff", 0.35, via="cc1")],
        num_voices=8,
        oversample=2,
    )
    sub_p = preset_from_instrument(sub, name="sub_rt", tags=["lead"])
    assert sub_p.kind == "subtractive_synth"
    assert "dsp_code" not in sub_p.params
    save_preset(sub_p, tmp_path / "sub_rt.json")
    sub_rebuilt = build_instrument_from_preset(load_preset(tmp_path / "sub_rt.json"))
    assert type(sub_rebuilt) is SubtractiveSynth
    assert sub_rebuilt.topology_key == sub.topology_key
    assert sub_rebuilt.mod_routes == sub.mod_routes
    assert sub_rebuilt.num_voices == 8
    assert sub_rebuilt.oversample == 2
    assert sub_rebuilt.params["cutoff"] == pytest.approx(1350.0)
    assert np.allclose(
        sub.render(notes, timeline=tl, duration_beats=1.5).data,
        sub_rebuilt.render(notes, timeline=tl, duration_beats=1.5).data,
        atol=1e-4,
    )

    # Backward-compatible string starter preset call with overrides
    sub_str = SubtractiveSynth.from_preset("acid_pluck", cutoff=1200.0)
    assert type(sub_str) is SubtractiveSynth
    assert sub_str.params["cutoff"] == pytest.approx(1200.0)

    # 2. FMSynth (declarative, no dsp_code, preserves algorithm, operators, mod_routes)
    fm = FMSynth(
        algorithm=5,
        op1=FMOperator(
            ratio=1.0, level=0.9, attack=0.004, decay=0.4, sustain=0.5, release=0.2
        ),
        op2=FMOperator(
            ratio=3.0,
            detune_cents=4.0,
            level=0.65,
            attack=0.002,
            decay=0.2,
            sustain=0.1,
            release=0.15,
        ),
        feedback=0.32,
        mod_index=2.1,
        mod_routes=[SynthModRoute("lfo1", "mod_index", 0.25)],
        num_voices=10,
        oversample=2,
    )
    fm_p = preset_from_instrument(fm, name="fm_rt")
    assert fm_p.kind == "fm_synth"
    assert "dsp_code" not in fm_p.params
    save_preset(fm_p, tmp_path / "fm_rt.json")
    fm_rebuilt = build_instrument_from_preset(load_preset(tmp_path / "fm_rt.json"))
    assert type(fm_rebuilt) is FMSynth
    assert fm_rebuilt.algorithm == 5
    assert fm_rebuilt.topology_key == fm.topology_key
    assert fm_rebuilt.operators == fm.operators
    assert fm_rebuilt.mod_routes == fm.mod_routes
    assert fm_rebuilt.num_voices == 10
    assert fm_rebuilt.oversample == 2
    assert np.allclose(
        fm.render(notes, timeline=tl, duration_beats=1.5).data,
        fm_rebuilt.render(notes, timeline=tl, duration_beats=1.5).data,
        atol=1e-4,
    )

    fm_str = FMSynth.from_preset("epiano", mod_index=2.2)
    assert type(fm_str) is FMSynth
    assert fm_str.params["mod_index"] == pytest.approx(2.2)

    # 3. DrawbarOrgan (declarative, no dsp_code, preserves drawbars, percussion, vibrato, rotary)
    organ = DrawbarOrgan(
        preset="jazz_888",
        drawbars=(8.0, 6.0, 8.0, 4.0, 0.0, 2.0, 0.0, 0.0, 1.0),
        percussion_harmonic=3,
        vibrato_mode="vibrato",
        rotary_speed=4.2,
        drive=1.8,
        num_voices=8,
    )
    organ_p = preset_from_instrument(organ, name="organ_rt")
    assert organ_p.kind == "drawbar_organ"
    assert "dsp_code" not in organ_p.params
    save_preset(organ_p, tmp_path / "organ_rt.json")
    organ_rebuilt = build_instrument_from_preset(
        load_preset(tmp_path / "organ_rt.json")
    )
    assert type(organ_rebuilt) is DrawbarOrgan
    assert organ_rebuilt.drawbars == organ.drawbars
    assert organ_rebuilt.percussion_harmonic == 3
    assert organ_rebuilt.vibrato_mode == "vibrato"
    assert organ_rebuilt.params["rotary_speed"] == pytest.approx(4.2)
    assert np.allclose(
        organ.render(notes, timeline=tl, duration_beats=1.5).data,
        organ_rebuilt.render(notes, timeline=tl, duration_beats=1.5).data,
        atol=1e-4,
    )

    organ_str = DrawbarOrgan.from_preset("jazz_888", rotary_speed=5.5)
    assert type(organ_str) is DrawbarOrgan
    assert organ_str.params["rotary_speed"] == pytest.approx(5.5)

    # 4. GranularSynth (preserves source path and all granular/filter/ADSR params)
    gran = GranularSynth(
        tone_wav,
        root_note=62,
        grain_ms=48.0,
        density=22.0,
        position=0.25,
        scan_rate=0.1,
        spray=0.08,
        pitch_jitter=0.15,
        window="tukey",
        stereo_spread=0.6,
        cutoff_hz=2800.0,
        resonance_db=2.0,
        seed=99,
    )
    gran_p = preset_from_instrument(gran, name="gran_rt")
    assert gran_p.kind == "granular"
    save_preset(gran_p, tmp_path / "gran_rt.json")
    gran_rebuilt = build_instrument_from_preset(
        load_preset(tmp_path / "gran_rt.json"), allowed_root=tmp_path
    )
    assert type(gran_rebuilt) is GranularSynth
    assert gran_rebuilt.source == str(tone_wav)
    assert gran_rebuilt.root_note == 62
    assert gran_rebuilt.window == "tukey"
    assert gran_rebuilt.cutoff_hz == pytest.approx(2800.0)
    assert gran_rebuilt.seed == 99
    assert np.allclose(
        gran.render(notes, timeline=tl, duration_beats=1.5).data,
        gran_rebuilt.render(notes, timeline=tl, duration_beats=1.5).data,
        atol=1e-5,
    )

    # 5. MultiZoneSampler (preserves zones, RR groups, filter/ADSR params)
    mz = MultiZoneSampler(
        [
            SampleZone(
                tone_wav,
                lokey=0,
                hikey=61,
                root_note=60,
                lovel=0,
                hivel=127,
                gain_db=-1.0,
                pan=-0.15,
            ),
            SampleZone(
                tone_wav,
                lokey=62,
                hikey=127,
                root_note=60,
                lovel=0,
                hivel=127,
                rr_group=1,
                tune_cents=5.0,
            ),
        ],
        attack_s=0.01,
        decay_s=0.2,
        sustain=0.75,
        release_s=0.18,
        cutoff_hz=3500.0,
        resonance_db=1.5,
    )
    mz_p = preset_from_instrument(mz, name="mz_rt")
    assert mz_p.kind == "multi_zone_sampler"
    save_preset(mz_p, tmp_path / "mz_rt.json")
    mz_rebuilt = build_instrument_from_preset(
        load_preset(tmp_path / "mz_rt.json"), allowed_root=tmp_path
    )
    assert type(mz_rebuilt) is MultiZoneSampler
    assert len(mz_rebuilt.zones) == 2
    assert mz_rebuilt.zones[0].gain_db == pytest.approx(-1.0)
    assert mz_rebuilt.zones[1].rr_group == 1
    assert mz_rebuilt.cutoff_hz == pytest.approx(3500.0)
    assert np.allclose(
        mz.render(notes, timeline=tl, duration_beats=1.5).data,
        mz_rebuilt.render(notes, timeline=tl, duration_beats=1.5).data,
        atol=1e-5,
    )


def test_in_memory_buffer_preset_guards() -> None:
    in_mem = AudioBuffer.silence(SAMPLE_RATE // 4)
    with pytest.raises(ValueError, match="in-memory AudioBuffer"):
        GranularSynth(in_mem).to_preset()
    with pytest.raises(ValueError, match="in-memory AudioBuffer"):
        MultiZoneSampler([SampleZone(in_mem)]).to_preset()


def test_midi_fx_chain_preset_round_trip_and_guards(tmp_path: Path) -> None:
    chain = (
        MidiFXChain(seed=17)
        .chord_generator(quality="min7", strum_beats=0.05, name="chords")
        .scale_quantizer(key=Key("D", "dorian"), direction="nearest", name="quant")
        .arpeggiator(
            rate_beats=0.25, mode="up_down", octaves=2, seed=42, name="arp_main"
        )
        .velocity_processor(scale=0.9, offset=5, name="vel_shape")
        .note_length(scale=0.85, min_beats=0.1, name="len_trim")
        .random_probability(
            probability=0.9,
            velocity_jitter=4,
            pitch_offsets=(0, 12),
            seed=7,
            name="prob",
        )
        .humanizer(
            timing_beats=0.01, velocity_range=6, enabled=False, seed=13, name="hum_off"
        )
        .note_chop(step_beats=0.25, gate=0.8, enabled=False, name="chop_off")
        .note_flam(
            offset_beats=0.03, grace_velocity_scale=0.6, enabled=False, name="flam_off"
        )
    )
    preset = preset_from_midi_fx_chain(
        chain, name="studio_midi_fx", tags=["arp", "dorian"]
    )
    assert preset.kind == "midi_fx_chain"
    save_preset(preset, tmp_path / "midi_fx_rt.json")
    rebuilt = build_midi_fx_chain_from_preset(load_preset(tmp_path / "midi_fx_rt.json"))

    assert isinstance(rebuilt, MidiFXChain)
    assert rebuilt.seed == 17
    assert len(rebuilt.stages) == len(chain.stages)
    for orig_st, new_st in zip(chain.stages, rebuilt.stages, strict=True):
        assert new_st.method_name == orig_st.method_name
        assert new_st.name == orig_st.name
        assert new_st.enabled == orig_st.enabled
        assert new_st.seed == orig_st.seed

    in_notes = [
        NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=100),
        NoteEvent(pitch=63, start_beat=1.0, duration_beats=1.0, velocity=95),
    ]
    assert rebuilt.process_notes(in_notes) == chain.process_notes(in_notes)

    # Custom callables are rejected on serialization
    custom_chain = MidiFXChain().add_stage(lambda notes: notes, name="custom_fn")
    with pytest.raises(ValueError, match="unregistered or custom"):
        preset_from_midi_fx_chain(custom_chain)

    # Unknown or disallowed stage names are rejected on deserialization
    bad_preset = Preset(
        name="bad_midi_fx",
        kind="midi_fx_chain",
        params={"seed": 0, "stages": [{"type": "process", "params": {}}]},
    )
    with pytest.raises(ValueError, match="Unknown or disallowed MidiFXChain stage"):
        build_midi_fx_chain_from_preset(bad_preset)


def test_drumkit_lazy_pads_preserved_on_metadata_validate_render_and_export(
    tmp_path: Path,
) -> None:
    """Task 6: DrumKit metadata queries, Session.validate, to_preset, DAWproject export, and partial render skip unused lazy pad synthesis."""
    kit = DrumKit()
    assert len(kit._pad_configs) == 0
    assert len(kit._lazy_default_pads) == 14

    assert kit.multiout_targets() == ()
    assert kit.multiout_sends() == {}
    assert len(kit._pad_configs) == 0
    assert len(kit._lazy_default_pads) == 14

    # to_preset() without materializing matches materialized to_preset() field-for-field
    lazy_preset_json = kit.to_preset(name="lazy_kit").model_dump(mode="json")
    assert len(kit._pad_configs) == 0
    assert len(kit._lazy_default_pads) == 14

    mat_kit = DrumKit()
    mat_kit._materialize_all_pads()
    mat_preset_json = mat_kit.to_preset(name="lazy_kit").model_dump(mode="json")
    assert lazy_preset_json == mat_preset_json

    # Round-trip from_preset works cleanly
    rebuilt = DrumKit.from_preset(kit.to_preset(name="lazy_kit"))
    assert len(rebuilt._pad_configs) == 14

    # Session.validate() and DAWproject export preserve lazy pads
    sess = Session(bpm=120.0, bars=1, title="lazy_drums")
    groove = [
        NoteEvent(
            pitch=36, start_beat=0.0, duration_beats=0.25, velocity=110, channel=9
        ),
        NoteEvent(
            pitch=38, start_beat=1.0, duration_beats=0.25, velocity=100, channel=9
        ),
        NoteEvent(
            pitch=42, start_beat=0.5, duration_beats=0.125, velocity=90, channel=9
        ),
    ]
    sess.add_instrument_track("drums", kit, pattern=groove)
    sess.validate()
    assert len(kit._pad_configs) == 0
    assert len(kit._lazy_default_pads) == 14

    dawproj = tmp_path / "lazy_drums.dawproject"
    sess.export_dawproject(dawproj)
    assert dawproj.exists()
    assert len(kit._pad_configs) == 0
    assert len(kit._lazy_default_pads) == 14

    # Partial 3-pad render materializes ONLY the 3 triggered pads
    sess.render(tmp_path / "render_lazy", bypass_mastering=True)
    assert set(kit._pad_configs.keys()) == {36, 38, 42}
    assert len(kit._lazy_default_pads) == 11

    # Custom output_bus / sends on selected pad reported while untouched pads stay lazy
    from vibewhl.instruments.drum_kit import DrumPad, DrumPadLayer

    custom_kit = DrumKit()
    custom_kit.set_pad(
        36,
        DrumPad(
            layers=[
                DrumPadLayer(buffer=AudioBuffer.silence(256), source="b-kick-punchy")
            ],
            output_bus="kick_bus",
            sends={"drum_room": -12.0},
        ),
    )
    assert custom_kit.multiout_targets() == ("kick_bus",)
    assert custom_kit.multiout_sends() == {"kick_bus": {"drum_room": -12.0}}
    assert len(custom_kit._pad_configs) == 1
    assert len(custom_kit._lazy_default_pads) == 13


def test_sfz_untrusted_preset_blocks_ffmpeg_by_default_and_bounds_decode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Task 7: Untrusted SFZ presets cannot enable allow_ffmpeg without caller opt-in, and ffmpeg decoding is timeout/size bounded."""
    import sys

    from vibewhl.core.errors import DSPExecutionError
    from vibewhl.instruments.rack import InstrumentRack
    from vibewhl.instruments.sfz import _decode_sfz_sample_with_ffmpeg

    sfz_file = _write_test_sfz(tmp_path)
    preset_file = tmp_path / "untrusted_sfz.json"
    preset_file.write_text(
        json.dumps(
            {
                "name": "untrusted-sfz-test",
                "kind": "sfz",
                "params": {"sfz_path": str(sfz_file), "allow_ffmpeg": True},
            }
        ),
        encoding="utf-8",
    )
    preset = load_preset(preset_file)

    # Default caller (allow_ffmpeg=False) forces inst.allow_ffmpeg = False
    inst = build_instrument_from_preset(preset, allowed_root=tmp_path)
    assert isinstance(inst, SFZInstrument)
    assert inst.allow_ffmpeg is False
    out = inst.render(
        [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.25, velocity=100)]
    )
    assert out.num_samples > 0

    # Explicit caller opt-in enables allow_ffmpeg when preset requests it
    inst_opt_in = build_instrument_from_preset(
        preset, allowed_root=tmp_path, allow_ffmpeg=True
    )
    assert isinstance(inst_opt_in, SFZInstrument)
    assert inst_opt_in.allow_ffmpeg is True

    # Nested InstrumentRack also blocks allow_ffmpeg by default and forwards explicit opt-in
    rack_preset = Preset(
        name="rack_with_sfz",
        kind="instrument_rack",
        layers=[{"name": "sfz_layer", "instrument": preset.model_dump(mode="json")}],
    )
    rack_default = InstrumentRack.from_preset(rack_preset, allowed_root=tmp_path)
    assert isinstance(rack_default.layers[0].instrument, SFZInstrument)
    assert rack_default.layers[0].instrument.allow_ffmpeg is False

    rack_opt_in = InstrumentRack.from_preset(
        rack_preset, allowed_root=tmp_path, allow_ffmpeg=True
    )
    assert isinstance(rack_opt_in.layers[0].instrument, SFZInstrument)
    assert rack_opt_in.layers[0].instrument.allow_ffmpeg is True

    # Bounded ffmpeg decode: oversized output is terminated and raises DSPExecutionError
    fake_flood = tmp_path / "fake_flood.py"
    fake_flood.write_text(
        "import sys\nsys.stdout.buffer.write(b'\\x00' * (256 * 1024))\nsys.stdout.buffer.flush()\n",
        encoding="utf-8",
    )
    orig_popen = __import__("subprocess").Popen

    def _flood_popen(*_args: Any, **kwargs: Any) -> Any:
        return orig_popen([sys.executable, str(fake_flood)], **kwargs)

    monkeypatch.setattr("vibewhl.instruments.sfz.subprocess.Popen", _flood_popen)
    with pytest.raises(DSPExecutionError, match="maximum size limit"):
        _decode_sfz_sample_with_ffmpeg(
            "ffmpeg",
            "file:test.m4a",
            tmp_path / "test.m4a",
            timeout_s=5.0,
            max_decoded_bytes=16 * 1024,
        )

    # Bounded ffmpeg decode: stalled process is killed on timeout and raises DSPExecutionError
    fake_hang = tmp_path / "fake_hang.py"
    fake_hang.write_text("import time\ntime.sleep(30)\n", encoding="utf-8")

    def _hang_popen(*_args: Any, **kwargs: Any) -> Any:
        return orig_popen([sys.executable, str(fake_hang)], **kwargs)

    monkeypatch.setattr("vibewhl.instruments.sfz.subprocess.Popen", _hang_popen)
    with pytest.raises(DSPExecutionError, match="timed out"):
        _decode_sfz_sample_with_ffmpeg(
            "ffmpeg",
            "file:test.m4a",
            tmp_path / "test.m4a",
            timeout_s=0.15,
            max_decoded_bytes=64 * 1024,
        )
