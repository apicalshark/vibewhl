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
    AutomationPoint,
    BeatSlicer,
    CCEvent,
    DrumKit,
    FXChain,
    InstrumentProtocol,
    InstrumentRegistry,
    NoteEvent,
    ParameterSpec,
    PitchBendEvent,
    Preset,
    SampleInstrument,
    Session,
    SFZInstrument,
    SoundFont,
    Synth,
    Timeline,
    TuningSystem,
    WavetableSynth,
    build_instrument_from_preset,
    get_instrument_registry,
    instrument_catalog,
    load_preset,
    preset_from_instrument,
    save_preset,
)
from vibewhl.assets import DEFAULT_SOUNDFONT, ensure_soundfont
from vibewhl.core.midi_fx import MidiFXChain
from vibewhl.core.presets import (
    build_midi_fx_chain_from_preset,
    preset_from_midi_fx_chain,
)
from vibewhl.instruments.faust_sfx import SFX_PRESETS
from vibewhl.instruments.foley import FOLEY_PRESETS
from vibewhl.instruments.granular import GranularSynth
from vibewhl.instruments.parameterized_synths import (
    DrawbarOrgan,
    FMOperator,
    FMSynth,
    SubtractiveSynth,
    SynthModRoute,
)
from vibewhl.instruments.sampler import MultiZoneSampler, SampleZone
from vibewhl.theory import Key


def _write_test_wav(path: Path, freq: float = 261.625565, duration_s: float = 0.6) -> Path:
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


def _make_all_instruments(tmp_path: Path) -> list[tuple[str, Any, list[NoteEvent]]]:
    """Instantiate all 7 playable instruments with appropriate test note lists."""
    tone_wav = _write_test_wav(tmp_path / "tone_c4.wav")
    sfz_path = _write_test_sfz(tmp_path)

    melodic_notes = [
        NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.8, velocity=100, channel=0),
        NoteEvent(pitch=64, start_beat=0.8, duration_beats=0.8, velocity=95, channel=0),
    ]
    drum_notes = [
        NoteEvent(pitch=36, start_beat=0.0, duration_beats=0.4, velocity=110, channel=9),
        NoteEvent(pitch=38, start_beat=0.5, duration_beats=0.4, velocity=105, channel=9),
    ]
    slice_notes = [
        NoteEvent(pitch=48, start_beat=0.0, duration_beats=0.5, velocity=110, channel=0),
        NoteEvent(pitch=49, start_beat=0.5, duration_beats=0.5, velocity=105, channel=0),
    ]

    return [
        ("Synth", Synth("supersaw"), melodic_notes),
        ("WavetableSynth", WavetableSynth(), melodic_notes),
        ("SFZInstrument", SFZInstrument(sfz_path), melodic_notes),
        ("SoundFont", SoundFont.default(), melodic_notes),
        ("DrumKit", DrumKit(), drum_notes),
        ("SampleInstrument", SampleInstrument(tone_wav, root_note=60), melodic_notes),
        ("BeatSlicer", BeatSlicer(tone_wav, num_slices=4), slice_notes),
    ]


# ---------------------------------------------------------------------------
# 1. InstrumentProtocol 35/35 compliance matrix across all 7 playable engines
# ---------------------------------------------------------------------------


def test_instrument_protocol_matrix_all_seven_instruments(tmp_path: Path) -> None:
    tl = Timeline(bpm=120.0, beats_per_bar=4)
    duration_beats = 2.0
    expected_samples = tl.beats_to_samples(duration_beats)

    cc_events = [
        CCEvent(controller=64, value=127, beat=0.1, channel=0),
        CCEvent(controller=64, value=0, beat=1.6, channel=0),
        CCEvent(controller=11, value=100, beat=0.0, channel=0),
        CCEvent(controller=74, value=70, beat=0.5, channel=0),
    ]
    pitch_bends = [
        PitchBendEvent(semitones=0.0, beat=0.0, channel=0),
        PitchBendEvent(semitones=2.0, beat=0.4, channel=0),
        PitchBendEvent(semitones=-1.5, beat=1.2, channel=0),
    ]
    # Non-12-TET tuning (detuned by +50 cents across the scale)
    detuned = TuningSystem.from_cents([i * 100.0 + 50.0 for i in range(1, 13)], name="detuned_50c")

    instruments = _make_all_instruments(tmp_path)
    assert len(instruments) == 7

    for name, inst, notes in instruments:
        # 1. Runtime protocol check
        assert isinstance(inst, InstrumentProtocol), f"{name} does not satisfy InstrumentProtocol"

        # 2. Parameter metadata checks
        defaults = inst.parameter_defaults()
        specs = inst.parameter_specs()
        assert isinstance(defaults, dict) and len(defaults) > 0, f"{name}: empty parameter_defaults()"
        assert isinstance(specs, dict) and len(specs) > 0, f"{name}: empty parameter_specs()"
        assert set(defaults.keys()) == set(specs.keys()), f"{name}: defaults/specs keys mismatch"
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
        cc_buf = inst.render(notes, timeline=tl, duration_beats=duration_beats, cc_events=inst_cc)
        assert cc_buf.shape[0] == 2 and cc_buf.shape[1] >= expected_samples
        assert cc_buf.data.dtype == np.float32
        assert float(np.max(np.abs(cc_buf.data))) > 1e-4, f"{name}: silent cc_events render"

        # 4. pitch_bends support
        pb_buf = inst.render(notes, timeline=tl, duration_beats=duration_beats, pitch_bends=inst_pb)
        assert pb_buf.shape == base.shape
        assert pb_buf.data.dtype == np.float32
        assert float(np.max(np.abs(pb_buf.data))) > 1e-4, f"{name}: silent pitch_bends render"
        assert not np.allclose(pb_buf.data, base.data, atol=1e-4), f"{name}: pitch_bends had no effect"

        # 5. tuning support
        tun_buf = inst.render(notes, timeline=tl, duration_beats=duration_beats, tuning=detuned)
        assert tun_buf.shape == base.shape
        assert tun_buf.data.dtype == np.float32
        assert float(np.max(np.abs(tun_buf.data))) > 1e-4, f"{name}: silent tuning render"
        assert not np.allclose(tun_buf.data, base.data, atol=1e-4), f"{name}: tuning had no effect"

        # 6. param_automation support
        if "gain" in defaults:
            auto_param = "gain"
            auto_curve = np.linspace(0.15, 0.45, expected_samples, dtype=np.float32)
        elif "cutoff_hz" in defaults:
            auto_param = "cutoff_hz"
            auto_curve = np.linspace(400.0, 2000.0, expected_samples, dtype=np.float32)
        else:
            auto_param = "cutoff"
            auto_curve = np.linspace(400.0, 2000.0, expected_samples, dtype=np.float32)

        auto_buf = inst.render(
            notes,
            timeline=tl,
            duration_beats=duration_beats,
            param_automation={auto_param: auto_curve},
        )
        assert auto_buf.shape == base.shape
        assert auto_buf.data.dtype == np.float32
        assert float(np.max(np.abs(auto_buf.data))) > 1e-4, f"{name}: silent param_automation render"
        assert not np.allclose(auto_buf.data, base.data, atol=1e-4), f"{name}: param_automation had no effect"


# ---------------------------------------------------------------------------
# 2. SoundFont._render_meltysynth bank selection (CC0 & CC32 before 0xC0)
# ---------------------------------------------------------------------------


def test_soundfont_meltysynth_bank_selection_dispatches_cc0_and_cc32(monkeypatch: pytest.MonkeyPatch) -> None:
    from vibewhl.instruments._vendor import meltysynth as ms

    sf = SoundFont(ensure_soundfont(DEFAULT_SOUNDFONT), backend="meltysynth")
    tl = Timeline(bpm=120.0, beats_per_bar=4)
    notes = [
        NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=100, channel=0),
        NoteEvent(pitch=36, start_beat=0.0, duration_beats=0.5, velocity=110, channel=9),
    ]

    recorded: list[tuple[int, int, int, int]] = []
    seen_synths: list[Any] = []
    orig_process = ms.Synthesizer.process_midi_message

    def spy_process(self: Any, channel: int, command: int, data1: int, data2: int) -> None:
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
        NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.8, velocity=100, channel=0),
        NoteEvent(pitch=36, start_beat=0.0, duration_beats=0.5, velocity=110, channel=9),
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
        session.add_instrument_track("smp", SampleInstrument(tone_wav, root_note=60), pattern=notes)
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
        assert float(np.max(np.abs(auto_stems[name].data))) > 1e-4, f"{name}: silent automated stem"
        assert not np.allclose(auto_stems[name].data, dry_stems[name].data, atol=1e-3), (
            f"{name}: Session automation produced no audible change"
        )


# ---------------------------------------------------------------------------
# 4. Central InstrumentRegistry, omitted generators, SFX namespaces, param ranges
# ---------------------------------------------------------------------------


def test_instrument_registry_and_catalog_completeness() -> None:
    registry = get_instrument_registry()
    assert isinstance(registry, InstrumentRegistry)

    # All 9 underlying registries aggregated
    registries = registry.list_registries()
    expected_registries = {
        "faust_synths",
        "world_synths",
        "faust_sfx",
        "foley",
        "drum_presets",
        "soundfonts",
        "sfz_banks",
        "starter_sfz",
        "sample_library",
    }
    assert expected_registries.issubset(set(registries.keys()))

    # Catalog includes all 5 previously omitted generators
    catalog = instrument_catalog()
    for omitted_gen in (
        "render_drumsynth",
        "design_sound",
        "render_kicker",
        "render_sfxr",
        "sms_synth",
    ):
        assert omitted_gen in catalog, f"{omitted_gen} missing from instrument_catalog()"
        assert "description" in catalog[omitted_gen]
        assert "parameters" in catalog[omitted_gen]

    # Disambiguated SFX namespaces exist across catalog entries and registry.list_sfx_names()
    sfx_entry = catalog["SFX"]
    foley_entry = catalog["Foley"]
    drum_entry = catalog["DrumKit"]
    sfxr_entry = catalog["render_sfxr"]
    assert sfx_entry["namespace"] == "faust_sfx"
    assert foley_entry["namespace"] == "foley"
    assert all(p.startswith("faust_sfx:") for p in sfx_entry["presets"])
    assert all(p.startswith("foley:") for p in foley_entry["presets"])
    assert any(p.startswith("drum_kit:") for p in drum_entry["presets"])
    assert all(p.startswith("sfxr:") for p in sfxr_entry["presets"])

    sfx_entries = registry.list_entries(category="sfx")
    assert "SFX" in sfx_entries and "render_sfxr" in sfx_entries

    # Every Faust SFX and Foley preset is uniquely addressed under its namespace
    for k in SFX_PRESETS:
        assert f"faust_sfx:{k}" in sfx_entry["presets"]
    for k in FOLEY_PRESETS:
        assert f"foley:{k}" in foley_entry["presets"]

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

    # Parameter ranges are populated from parameter_specs() for playable instruments
    for inst_name in (
        "Synth",
        "WavetableSynth",
        "SFZInstrument",
        "SoundFont",
        "DrumKit",
        "SampleInstrument",
        "BeatSlicer",
    ):
        assert inst_name in catalog
        params = catalog[inst_name]["parameters"]
        assert isinstance(params, list) and len(params) > 0
        bounded_count = sum(
            1
            for meta in params
            if meta.get("range") is not None
        )
        assert bounded_count > 0, f"{inst_name}: no parameter ranges populated in catalog"
        assert "parameter_specs" in catalog[inst_name]
        assert len(catalog[inst_name]["parameter_specs"]) > 0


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
    synth = Synth("supersaw", params={"cutoff": 1450.0, "detune": 0.28}, num_voices=12, oversample=2)
    synth_p = synth.to_preset(name="synth_rt")
    save_preset(synth_p, tmp_path / "synth_rt.json")
    synth_rebuilt = build_instrument_from_preset(load_preset(tmp_path / "synth_rt.json"))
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
    sfz_rebuilt = build_instrument_from_preset(load_preset(tmp_path / "sfz_rt.json"))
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
    sf_rebuilt = build_instrument_from_preset(load_preset(tmp_path / "sf_rt.json"))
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
    kit_rebuilt = build_instrument_from_preset(load_preset(tmp_path / "kit_rt.json"))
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
        NoteEvent(pitch=36, start_beat=0.5, duration_beats=0.3, velocity=115, channel=9),
        NoteEvent(pitch=46, start_beat=0.75, duration_beats=0.5, velocity=95, channel=9),
        NoteEvent(pitch=42, start_beat=1.0, duration_beats=0.2, velocity=95, channel=9),
    ]
    orig_kit_buf = kit.render(drum_notes, timeline=tl, duration_beats=2.0)
    rebuilt_kit_buf = kit_rebuilt.render(drum_notes, timeline=tl, duration_beats=2.0)
    assert np.allclose(orig_kit_buf.data, rebuilt_kit_buf.data, atol=1e-5)

    # 6. SampleInstrument
    smp = SampleInstrument(tone_wav, root_note=62, start_frac=0.05, end_frac=0.9, reverse=True)
    smp_p = smp.to_preset(name="smp_rt")
    save_preset(smp_p, tmp_path / "smp_rt.json")
    smp_rebuilt = build_instrument_from_preset(load_preset(tmp_path / "smp_rt.json"))
    assert isinstance(smp_rebuilt, SampleInstrument)
    assert smp_rebuilt.root_note == 62
    assert smp_rebuilt.start_frac == pytest.approx(0.05)
    assert smp_rebuilt.end_frac == pytest.approx(0.9)
    assert smp_rebuilt.reverse is True

    # 7. BeatSlicer
    slicer = BeatSlicer(tone_wav, num_slices=4, base_note=50, fade_ms=4.5)
    slicer_p = slicer.to_preset(name="slicer_rt")
    save_preset(slicer_p, tmp_path / "slicer_rt.json")
    slicer_rebuilt = build_instrument_from_preset(load_preset(tmp_path / "slicer_rt.json"))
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


def test_instrument_catalog_triggers_zero_faust_jit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Security/perf: instrument_catalog() and Synth.default_parameter_specs() must never JIT-compile Faust."""
    import dawdreamer as daw

    def _forbid_render_engine(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("instrument_catalog() must not instantiate DawDreamer RenderEngine")

    monkeypatch.setattr(daw, "RenderEngine", _forbid_render_engine)
    specs = Synth.default_parameter_specs("supersaw")
    assert "cutoff" in specs
    cat = instrument_catalog()
    assert "Synth" in cat


def test_structured_preset_roundtrip_new_instruments_and_midi_fx(tmp_path: Path) -> None:
    """Lossless JSON Preset round-trip for SubtractiveSynth, FMSynth, DrawbarOrgan, GranularSynth, MultiZoneSampler, and MidiFXChain."""
    tl = Timeline(bpm=120.0)
    tone_wav = _write_test_wav(tmp_path / "tone_c4.wav", freq=261.625565, duration_s=0.6)
    hi_wav = _write_test_wav(tmp_path / "tone_c5.wav", freq=523.251131, duration_s=0.6)
    test_notes = [
        NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=100),
        NoteEvent(pitch=64, start_beat=0.5, duration_beats=0.5, velocity=85),
    ]

    # 1. SubtractiveSynth (topology, sliders, SynthModRoute, no dsp_code)
    sub = SubtractiveSynth(
        preset="analog_bass",
        osc1_waveform="pwm",
        osc2_waveform="tri",
        sub_waveform="square",
        sub_octave=-2,
        noise_type="pink",
        noise_level=0.12,
        unison_voices=3,
        filter_mode="bp12",
        cutoff=1150.0,
        resonance=0.44,
        lfo1_waveform="saw",
        lfo2_waveform="square",
        mod_routes=[
            SynthModRoute("lfo1", "cutoff", 0.35, via="cc1"),
            SynthModRoute("velocity", "pw", 0.2),
        ],
        num_voices=8,
        oversample=2,
    )
    sub_p = preset_from_instrument(sub, name="sub_rt", tags=["bass", "subtractive"])
    assert sub_p.kind == "subtractive_synth"
    assert "dsp_code" not in sub_p.params
    assert all(isinstance(r, dict) for r in sub_p.params["mod_routes"])
    save_preset(sub_p, tmp_path / "sub_rt.json")
    sub_rebuilt = build_instrument_from_preset(load_preset(tmp_path / "sub_rt.json"))
    assert isinstance(sub_rebuilt, SubtractiveSynth)
    assert sub_rebuilt.topology_key == sub.topology_key
    assert sub_rebuilt.mod_routes == sub.mod_routes
    assert sub_rebuilt.num_voices == 8
    assert sub_rebuilt.oversample == 2
    assert sub_rebuilt.params == pytest.approx(sub.params)

    # 2. FMSynth (algorithm, 4 FMOperators, mod_routes, no dsp_code)
    fm = FMSynth(
        preset="epiano",
        algorithm=3,
        op1=FMOperator(ratio=1.0, detune_cents=2.5, level=0.9, velocity_sens=0.6, attack=0.004, decay=0.7, sustain=0.25, release=0.3),
        op2=FMOperator(ratio=3.5, detune_cents=-3.0, level=0.55, velocity_sens=0.8, attack=0.002, decay=0.2, sustain=0.1, release=0.12),
        op3=FMOperator(ratio=2.0, level=0.4, velocity_sens=0.7, attack=0.003, decay=0.3, sustain=0.15, release=0.2),
        op4=FMOperator(ratio=1.0, level=0.5, velocity_sens=0.85, attack=0.002, decay=0.25, sustain=0.1, release=0.15, feedback=0.3),
        feedback=0.42,
        mod_index=2.35,
        stereo_spread=0.5,
        lfo1_waveform="tri",
        lfo2_waveform="sine",
        mod_routes=[SynthModRoute("lfo2", "op2_level", 0.18)],
        num_voices=10,
        oversample=2,
    )
    fm_p = fm.to_preset(name="fm_rt", tags=["fm", "keys"])
    assert fm_p.kind == "fm_synth"
    assert "dsp_code" not in fm_p.params
    assert all(isinstance(fm_p.params[f"op{i}"], dict) for i in (1, 2, 3, 4))
    assert all(isinstance(r, dict) for r in fm_p.params["mod_routes"])
    save_preset(fm_p, tmp_path / "fm_rt.json")
    fm_rebuilt = build_instrument_from_preset(load_preset(tmp_path / "fm_rt.json"))
    assert isinstance(fm_rebuilt, FMSynth)
    assert fm_rebuilt.algorithm == 3
    assert fm_rebuilt.operators == fm.operators
    assert fm_rebuilt.topology_key == fm.topology_key
    assert fm_rebuilt.mod_routes == fm.mod_routes
    assert fm_rebuilt.num_voices == 10
    assert fm_rebuilt.oversample == 2
    assert fm_rebuilt.params == pytest.approx(fm.params)

    # 3. DrawbarOrgan (drawbars, percussion_harmonic, vibrato_mode, no dsp_code)
    organ = DrawbarOrgan(
        preset="gospel_full",
        drawbars=(8.0, 6.0, 8.0, 4.0, 2.0, 5.0, 1.0, 3.0, 7.0),
        key_click=0.42,
        percussion_harmonic=3,
        percussion_level=0.55,
        percussion_decay=0.21,
        vibrato_mode="vibrato",
        vibrato_depth=0.48,
        vibrato_rate=6.2,
        rotary_speed=5.5,
        rotary_depth=0.7,
        drive=2.4,
        attack=0.007,
        release=0.06,
        master_level=0.62,
        num_voices=9,
        oversample=2,
    )
    organ_p = organ.to_preset(name="organ_rt", tags=["organ"])
    assert organ_p.kind == "drawbar_organ"
    assert "dsp_code" not in organ_p.params
    save_preset(organ_p, tmp_path / "organ_rt.json")
    organ_rebuilt = build_instrument_from_preset(load_preset(tmp_path / "organ_rt.json"))
    assert isinstance(organ_rebuilt, DrawbarOrgan)
    assert organ_rebuilt.drawbars == pytest.approx(organ.drawbars)
    assert organ_rebuilt.percussion_harmonic == 3
    assert organ_rebuilt.vibrato_mode == "vibrato"
    assert organ_rebuilt.topology_key == organ.topology_key
    assert organ_rebuilt.num_voices == 9
    assert organ_rebuilt.oversample == 2
    assert organ_rebuilt.params == pytest.approx(organ.params)

    # 4. GranularSynth (all granular, filter, ADSR, seed, and render equivalence)
    gran = GranularSynth(
        tone_wav,
        root_note=62,
        grain_ms=55.0,
        density=22.0,
        position=0.25,
        scan_rate=0.15,
        spray=0.08,
        pitch_jitter=0.12,
        window="gaussian",
        stereo_spread=0.45,
        filter_type="hpf_2p",
        cutoff_hz=320.0,
        resonance_db=2.5,
        attack_s=0.03,
        decay_s=0.12,
        sustain=0.7,
        release_s=0.18,
        seed=99,
    )
    gran_p = preset_from_instrument(gran, name="gran_rt", tags=["granular"])
    assert gran_p.kind == "granular"
    save_preset(gran_p, tmp_path / "gran_rt.json")
    gran_rebuilt = build_instrument_from_preset(load_preset(tmp_path / "gran_rt.json"))
    assert isinstance(gran_rebuilt, GranularSynth)
    assert gran_rebuilt.source == str(tone_wav)
    assert gran_rebuilt.root_note == 62
    assert gran_rebuilt.grain_ms == pytest.approx(55.0)
    assert gran_rebuilt.density == pytest.approx(22.0)
    assert gran_rebuilt.position == pytest.approx(0.25)
    assert gran_rebuilt.scan_rate == pytest.approx(0.15)
    assert gran_rebuilt.spray == pytest.approx(0.08)
    assert gran_rebuilt.pitch_jitter == pytest.approx(0.12)
    assert gran_rebuilt.window == "gaussian"
    assert gran_rebuilt.stereo_spread == pytest.approx(0.45)
    assert gran_rebuilt.filter_type == "hpf_2p"
    assert gran_rebuilt.cutoff_hz == pytest.approx(320.0)
    assert gran_rebuilt.resonance_db == pytest.approx(2.5)
    assert gran_rebuilt.seed == 99
    assert np.allclose(
        gran.render(test_notes, timeline=tl, duration_beats=1.5).data,
        gran_rebuilt.render(test_notes, timeline=tl, duration_beats=1.5).data,
        atol=1e-5,
    )

    # 5. MultiZoneSampler (filter, ADSR, zones, and render equivalence)
    mzs = MultiZoneSampler(
        [
            SampleZone(
                tone_wav,
                lokey=0,
                hikey=63,
                root_note=60,
                lovel=1,
                hivel=127,
                rr_group=1,
                loop=True,
                loop_start=100,
                loop_end=4000,
                loop_crossfade_ms=12.0,
                gain_db=-1.5,
                pan=-0.2,
                tune_cents=5.0,
                attack_s=0.01,
                release_s=0.15,
            ),
            SampleZone(
                hi_wav,
                lokey=64,
                hikey=127,
                root_note=72,
                lovel=1,
                hivel=127,
                one_shot=True,
                start_frac=0.05,
                end_frac=0.95,
                reverse=True,
                pan=0.25,
            ),
        ],
        attack_s=0.008,
        decay_s=0.2,
        sustain=0.8,
        release_s=0.25,
        filter_type="lpf_2p",
        cutoff_hz=2800.0,
        resonance_db=3.0,
        flt_env_amount=0.4,
        flt_attack_s=0.02,
        flt_decay_s=0.3,
        flt_sustain=0.5,
        flt_release_s=0.35,
    )
    mzs_p = preset_from_instrument(mzs, name="mzs_rt", tags=["multisample"])
    assert mzs_p.kind == "multi_zone_sampler"
    save_preset(mzs_p, tmp_path / "mzs_rt.json")
    mzs_rebuilt = build_instrument_from_preset(load_preset(tmp_path / "mzs_rt.json"))
    assert isinstance(mzs_rebuilt, MultiZoneSampler)
    assert len(mzs_rebuilt.zones) == 2
    assert mzs_rebuilt.cutoff_hz == pytest.approx(2800.0)
    assert mzs_rebuilt.resonance_db == pytest.approx(3.0)
    assert mzs_rebuilt.flt_env_amount == pytest.approx(0.4)
    assert mzs_rebuilt.flt_attack_s == pytest.approx(0.02)
    assert mzs_rebuilt.zones[0].rr_group == 1
    assert mzs_rebuilt.zones[0].loop is True
    assert mzs_rebuilt.zones[1].reverse is True
    assert np.allclose(
        mzs.render(test_notes, timeline=tl, duration_beats=1.5).data,
        mzs_rebuilt.render(test_notes, timeline=tl, duration_beats=1.5).data,
        atol=1e-5,
    )

    # 6. MidiFXChain (chain seed, Key object, tuples, disabled stage, stage seed, behavioral equivalence)
    mfx = (
        MidiFXChain(seed=77)
        .chord_generator(intervals=(0, 4, 7), velocity_scale=0.9, strum_beats=0.02, name="triad")
        .scale_quantizer(key=Key("D", "dorian"), direction="up")
        .arpeggiator(rate_beats=0.25, mode="up_down", octaves=2, gate=0.8, seed=123)
        .velocity_processor(scale=0.95, offset=5, min_velocity=20, max_velocity=120, enabled=False)
        .random_probability(probability=0.9, velocity_jitter=4, pitch_offsets=(-12, 0, 12), seed=456)
        .humanizer(timing_beats=0.01, velocity_range=6, seed=789)
    )
    mfx_p = preset_from_midi_fx_chain(mfx, name="mfx_rt", tags=["midi", "arp"])
    assert mfx_p.kind == "midi_fx_chain"
    save_preset(mfx_p, tmp_path / "mfx_rt.json")
    mfx_rebuilt = build_midi_fx_chain_from_preset(load_preset(tmp_path / "mfx_rt.json"))
    assert isinstance(mfx_rebuilt, MidiFXChain)
    assert mfx_rebuilt.seed == 77
    assert len(mfx_rebuilt.stages) == len(mfx.stages)
    assert mfx_rebuilt.stages[0].name == "triad"
    assert mfx_rebuilt.stages[2].seed == 123
    assert mfx_rebuilt.stages[3].enabled is False
    assert mfx_rebuilt.process_notes(test_notes) == mfx.process_notes(test_notes)


def test_parameterized_synth_starter_string_from_preset_backward_compat() -> None:
    """Starter string lookups and **overrides must keep working on all parameterized synths."""
    sub = SubtractiveSynth.from_preset("analog_bass", cutoff=920.0, num_voices=6)
    assert isinstance(sub, SubtractiveSynth)
    assert sub.params["cutoff"] == pytest.approx(920.0)
    assert sub.num_voices == 6

    fm = FMSynth.from_preset("epiano", mod_index=2.4, oversample=2)
    assert isinstance(fm, FMSynth)
    assert fm.params["mod_index"] == pytest.approx(2.4)
    assert fm.oversample == 2

    organ = DrawbarOrgan.from_preset("jazz_888", drive=2.1, rotary_speed=5.2)
    assert isinstance(organ, DrawbarOrgan)
    assert organ.params["drive"] == pytest.approx(2.1)
    assert organ.params["rotary_speed"] == pytest.approx(5.2)

    # Overrides also work when loading from a Preset object
    sub_rebuilt = SubtractiveSynth.from_preset(sub.to_preset(), cutoff=1500.0)
    assert sub_rebuilt.params["cutoff"] == pytest.approx(1500.0)


def test_preset_rejects_in_memory_buffers_custom_midi_fx_and_dsp_code() -> None:
    """Security & edge cases: reject in-memory AudioBuffer sources, custom MIDI FX stages, and raw dsp_code."""
    buf = AudioBuffer.silence(4800)

    # GranularSynth from in-memory AudioBuffer
    with pytest.raises(ValueError, match="in-memory AudioBuffer"):
        GranularSynth(buf).to_preset()

    # MultiZoneSampler with an in-memory AudioBuffer zone
    with pytest.raises(ValueError, match="in-memory AudioBuffer"):
        MultiZoneSampler([SampleZone(buf)]).to_preset()

    # MidiFXChain with custom callable stage on save
    custom_mfx = MidiFXChain().add_stage(lambda notes: notes, name="my_lambda")
    with pytest.raises(ValueError, match="unregistered or custom"):
        custom_mfx.to_preset()
    with pytest.raises(ValueError, match="unregistered or custom"):
        preset_from_midi_fx_chain(custom_mfx)

    # MidiFXChain allowlist check on load
    for bad_stage in ("process", "add_stage", "_add_builtin", "nonexistent_stage"):
        bad_mfx_preset = Preset(
            name="bad_mfx",
            kind="midi_fx_chain",
            params={"seed": 0, "stages": [{"method_name": bad_stage, "params": {}}]},
        )
        with pytest.raises(ValueError, match="Unknown or disallowed MidiFXChain stage"):
            MidiFXChain.from_preset(bad_mfx_preset)
        with pytest.raises(ValueError, match="Unknown or disallowed MidiFXChain stage"):
            build_midi_fx_chain_from_preset(bad_mfx_preset)

    # Unexpected stage parameter rejected on load
    bad_param_mfx = Preset(
        name="bad_param_mfx",
        kind="midi_fx_chain",
        params={
            "seed": 0,
            "stages": [{"method_name": "arpeggiator", "params": {"bogus_kw": 1}}],
        },
    )
    with pytest.raises(ValueError, match="Unexpected parameter"):
        build_midi_fx_chain_from_preset(bad_param_mfx)

    # Structured parameterized synth presets reject raw dsp_code
    for kind, cls in (
        ("subtractive_synth", SubtractiveSynth),
        ("fm_synth", FMSynth),
        ("drawbar_organ", DrawbarOrgan),
    ):
        bad_dsp = Preset(name="bad_dsp", kind=kind, params={"dsp_code": "process = _, _;"})
        with pytest.raises(ValueError, match="dsp_code"):
            cls.from_preset(bad_dsp)

