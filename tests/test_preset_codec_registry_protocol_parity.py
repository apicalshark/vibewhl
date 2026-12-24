"""Tests for declarative preset codec registry, FX rack round-trips, and InstrumentProtocol parity."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from vibewhl import (
    SAMPLE_RATE,
    AudioBuffer,
    CCEvent,
    FXChain,
    NoteEvent,
    Pattern,
    PitchBendEvent,
    Session,
    Synth,
    Timeline,
)
from vibewhl.assembly.presets import build_instrument_from_preset
from vibewhl.core.presets import (
    Preset,
    load_preset,
    pattern_from_preset,
    preset_from_instrument,
    preset_from_pattern,
    save_preset,
)
from vibewhl.core.timeline import NoteExpression
from vibewhl.fx.modular import FrequencySplitFX, MidSideFX
from vibewhl.fx.presets import build_fx_chain_from_preset, preset_from_fx_chain
from vibewhl.instruments.granular import GranularSynth
from vibewhl.instruments.parameterized_synths import (
    DrawbarOrgan,
    FMOperator,
    FMSynth,
    SubtractiveSynth,
    SynthModRoute,
)
from vibewhl.instruments.protocol import InstrumentProtocol
from vibewhl.instruments.sampler import MultiZoneSampler, SampleZone


def _make_test_stereo_buffer(duration_s: float = 0.4) -> AudioBuffer:
    n = round(duration_s * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    left = (
        0.4 * np.sin(2.0 * np.pi * 110.0 * t)
        + 0.25 * np.sin(2.0 * np.pi * 880.0 * t)
        + 0.15 * np.sin(2.0 * np.pi * 4200.0 * t)
    )
    right = (
        0.35 * np.sin(2.0 * np.pi * 110.0 * t + 0.3)
        + 0.25 * np.sin(2.0 * np.pi * 1320.0 * t)
        + 0.12 * np.sin(2.0 * np.pi * 5100.0 * t)
    )
    return AudioBuffer(np.stack([left, right], axis=0).astype(np.float32))


def _write_test_wav(
    path: Path, freq: float = 261.625565, duration_s: float = 0.5
) -> Path:
    n = round(duration_s * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    env = np.minimum(1.0, t / 0.005) * np.exp(-2.0 * t)
    sig = (
        0.55 * np.sin(2.0 * np.pi * freq * t)
        + 0.25 * np.sin(2.0 * np.pi * 2.0 * freq * t)
    ) * env
    stereo = np.stack([sig, sig * 0.92], axis=0).astype(np.float32)
    AudioBuffer(stereo).save_wav(path)
    return path


# ---------------------------------------------------------------------------
# 1. FX racks: declarative nested-branch codec & eager branch validation
# ---------------------------------------------------------------------------


def test_fx_rack_frequency_split_and_mid_side_roundtrip_zero_drift(
    tmp_path: Path,
) -> None:
    audio = _make_test_stereo_buffer()

    # 1a. FrequencySplitFX rack
    split_chain = FXChain().frequency_split(
        [220.0, 2400.0],
        [
            FXChain().gain(2.0),
            None,
            FXChain().highpass(1500.0).gain(-1.5),
        ],
        weights=[1.0, 0.85, 0.9],
        mutes=[False, False, False],
        solos=[False, False, False],
        linear_phase=False,
        mix=0.85,
    )
    split_preset = preset_from_fx_chain(split_chain, name="multiband_rack")
    split_path = save_preset(split_preset, tmp_path / "multiband_rack.json")
    rebuilt_split = build_fx_chain_from_preset(load_preset(split_path))

    ref_split = split_chain.process(audio)
    got_split = rebuilt_split.process(audio)
    assert float(np.max(np.abs(ref_split.data - got_split.data))) == 0.0

    # 1b. MidSideFX rack
    ms_chain = FXChain().mid_side(
        mid_chain=FXChain().lowpass(3500.0).gain(-1.0),
        side_chain=FXChain().highpass(250.0).gain(1.5),
        mid_gain_db=-0.5,
        side_gain_db=1.25,
        mix=0.8,
    )
    ms_preset = preset_from_fx_chain(ms_chain, name="mid_side_rack")
    ms_path = save_preset(ms_preset, tmp_path / "mid_side_rack.json")
    rebuilt_ms = build_fx_chain_from_preset(load_preset(ms_path))

    ref_ms = ms_chain.process(audio)
    got_ms = rebuilt_ms.process(audio)
    assert float(np.max(np.abs(ref_ms.data - got_ms.data))) == 0.0

    # 1c. Deeply nested racks (mid_side -> frequency_split -> parallel)
    nested_chain = FXChain().mid_side(
        mid_chain=FXChain().frequency_split(
            [320.0],
            [
                FXChain().gain(1.5),
                FXChain().parallel(
                    [FXChain().gain(-2.0), None],
                    weights=[0.6, 0.4],
                ),
            ],
            linear_phase=True,
        ),
        side_chain=FXChain().highpass(400.0),
        mid_gain_db=0.5,
        side_gain_db=-1.0,
    )
    nested_preset = preset_from_fx_chain(nested_chain, name="nested_rack")
    nested_path = save_preset(nested_preset, tmp_path / "nested_rack.json")
    rebuilt_nested = build_fx_chain_from_preset(load_preset(nested_path))

    ref_nested = nested_chain.process(audio)
    got_nested = rebuilt_nested.process(audio)
    assert float(np.max(np.abs(ref_nested.data - got_nested.data))) == 0.0


def test_fx_rack_eager_branch_validation_raises_type_error() -> None:
    with pytest.raises(TypeError, match="not processible"):
        FrequencySplitFX([250.0], [[], None])

    with pytest.raises(TypeError, match="not processible"):
        FrequencySplitFX([250.0], [None, "invalid_branch"])

    with pytest.raises(TypeError, match="not processible"):
        MidSideFX(mid_chain=[], side_chain=None)

    with pytest.raises(TypeError, match="not processible"):
        MidSideFX(mid_chain=None, side_chain=123)


# ---------------------------------------------------------------------------
# 2. Phase 4C parameterized synths: SubtractiveSynth, FMSynth, DrawbarOrgan
# ---------------------------------------------------------------------------


def test_parameterized_synths_roundtrip_without_dsp_code(tmp_path: Path) -> None:
    tl = Timeline(bpm=120.0)
    notes = [
        NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=100),
        NoteEvent(pitch=64, start_beat=0.5, duration_beats=0.5, velocity=90),
    ]

    # 2a. SubtractiveSynth
    sub = SubtractiveSynth(
        osc1_waveform="pwm",
        osc2_waveform="tri",
        osc1_level=0.8,
        osc2_level=0.4,
        osc2_semitones=7.0,
        osc1_pw=0.32,
        sub_waveform="sine",
        sub_level=0.35,
        sub_octave=-2,
        noise_level=0.05,
        noise_type="pink",
        unison_voices=3,
        unison_detune_cents=12.5,
        unison_spread=0.7,
        filter_mode="bp12",
        cutoff=1450.0,
        resonance=0.38,
        lfo1_rate=4.2,
        lfo1_waveform="saw",
        lfo2_rate=0.6,
        lfo2_waveform="square",
        mod_routes=[
            SynthModRoute("lfo1", "cutoff", 0.28, via="cc1"),
            SynthModRoute("velocity", "pw", 0.15),
        ],
        num_voices=8,
        oversample=2,
    )
    sub_preset = preset_from_instrument(sub, name="custom_sub")
    assert sub_preset.kind == "subtractive_synth"
    sub_path = save_preset(sub_preset, tmp_path / "custom_sub.json")
    assert "dsp_code" not in sub_path.read_text(encoding="utf-8")

    reloaded_sub = build_instrument_from_preset(
        load_preset(sub_path), allow_custom_dsp=False
    )
    assert type(reloaded_sub) is SubtractiveSynth
    assert reloaded_sub.topology_key == sub.topology_key
    assert reloaded_sub.mod_routes == sub.mod_routes
    assert reloaded_sub.num_voices == 8
    assert reloaded_sub.oversample == 2
    assert reloaded_sub.params == pytest.approx(sub.params)

    ref_sub_audio = sub.render(notes, timeline=tl, duration_beats=1.5)
    got_sub_audio = reloaded_sub.render(notes, timeline=tl, duration_beats=1.5)
    assert float(np.max(np.abs(ref_sub_audio.data - got_sub_audio.data))) < 1e-4

    # 2b. FMSynth
    fm = FMSynth(
        algorithm=5,
        op1=FMOperator(
            ratio=1.0,
            level=0.88,
            velocity_sens=0.6,
            attack=0.004,
            decay=0.4,
            sustain=0.3,
            release=0.25,
        ),
        op2=FMOperator(
            ratio=7.0,
            detune_cents=3.5,
            level=0.42,
            velocity_sens=0.85,
            attack=0.002,
            decay=0.12,
            sustain=0.05,
            release=0.1,
        ),
        op3=FMOperator(
            ratio=1.0,
            detune_cents=-4.0,
            level=0.72,
            velocity_sens=0.5,
            attack=0.005,
            decay=0.5,
            sustain=0.35,
            release=0.3,
        ),
        op4=FMOperator(
            ratio=2.0,
            level=0.5,
            velocity_sens=0.75,
            attack=0.002,
            decay=0.2,
            sustain=0.15,
            release=0.15,
            feedback=0.22,
        ),
        feedback=0.31,
        mod_index=2.25,
        stereo_spread=0.45,
        lfo1_rate=3.8,
        lfo1_waveform="tri",
        lfo2_rate=0.5,
        lfo2_waveform="sine",
        mod_routes=[SynthModRoute("lfo1", "pitch", 0.02, via="cc1")],
        num_voices=6,
        oversample=2,
    )
    fm_preset = preset_from_instrument(fm, name="custom_fm")
    assert fm_preset.kind == "fm_synth"
    fm_path = save_preset(fm_preset, tmp_path / "custom_fm.json")
    assert "dsp_code" not in fm_path.read_text(encoding="utf-8")

    reloaded_fm = build_instrument_from_preset(
        load_preset(fm_path), allow_custom_dsp=False
    )
    assert type(reloaded_fm) is FMSynth
    assert reloaded_fm.algorithm == 5
    assert reloaded_fm.topology_key == fm.topology_key
    assert reloaded_fm.operators == fm.operators
    assert reloaded_fm.mod_routes == fm.mod_routes
    assert reloaded_fm.num_voices == 6
    assert reloaded_fm.oversample == 2
    assert reloaded_fm.params == pytest.approx(fm.params)

    ref_fm_audio = fm.render(notes, timeline=tl, duration_beats=1.5)
    got_fm_audio = reloaded_fm.render(notes, timeline=tl, duration_beats=1.5)
    assert float(np.max(np.abs(ref_fm_audio.data - got_fm_audio.data))) == 0.0

    # 2c. DrawbarOrgan
    organ = DrawbarOrgan(
        drawbars=(8.0, 6.0, 8.0, 4.0, 2.0, 0.0, 0.0, 3.0, 5.0),
        key_click=0.32,
        percussion_harmonic=3,
        percussion_level=0.55,
        percussion_decay=0.14,
        vibrato_mode="vibrato",
        vibrato_depth=0.4,
        vibrato_rate=6.2,
        rotary_speed=4.5,
        rotary_depth=0.6,
        drive=1.8,
        attack=0.006,
        release=0.05,
        master_level=0.6,
        num_voices=10,
        oversample=1,
    )
    organ_preset = preset_from_instrument(organ, name="custom_organ")
    assert organ_preset.kind == "drawbar_organ"
    organ_path = save_preset(organ_preset, tmp_path / "custom_organ.json")
    assert "dsp_code" not in organ_path.read_text(encoding="utf-8")

    reloaded_organ = build_instrument_from_preset(
        load_preset(organ_path), allow_custom_dsp=False
    )
    assert type(reloaded_organ) is DrawbarOrgan
    assert reloaded_organ.drawbars == organ.drawbars
    assert reloaded_organ.percussion_harmonic == 3
    assert reloaded_organ.vibrato_mode == "vibrato"
    assert reloaded_organ.topology_key == organ.topology_key
    assert reloaded_organ.num_voices == 10
    assert reloaded_organ.params == pytest.approx(organ.params)


def test_curated_starter_presets_and_custom_dsp_guardrail(tmp_path: Path) -> None:
    sub = SubtractiveSynth.from_preset("analog_bass")
    fm = FMSynth.from_preset("epiano")
    organ = DrawbarOrgan.from_preset("ballad_soft")

    assert type(sub) is SubtractiveSynth
    assert type(fm) is FMSynth
    assert type(organ) is DrawbarOrgan

    for inst, expected_cls in (
        (sub, SubtractiveSynth),
        (fm, FMSynth),
        (organ, DrawbarOrgan),
    ):
        p = preset_from_instrument(inst)
        path = save_preset(p, tmp_path / f"{expected_cls.__name__}.json")
        assert "dsp_code" not in path.read_text(encoding="utf-8")
        reloaded = build_instrument_from_preset(
            load_preset(path), allow_custom_dsp=False
        )
        assert type(reloaded) is expected_cls

    # Untrusted raw Faust dsp_code in kind="synth" is still rejected by default
    untrusted = Preset(
        name="untrusted_synth",
        kind="synth",
        instrument="custom",
        params={"dsp_code": 'import("stdfaust.lib"); process = 0, 0; effect = _, _;'},
    )
    with pytest.raises(ValueError, match="allow_custom_dsp=True"):
        build_instrument_from_preset(untrusted)
    with pytest.raises(ValueError, match="allow_custom_dsp=True"):
        Synth.from_preset(untrusted)


# ---------------------------------------------------------------------------
# 3. GranularSynth & MultiZoneSampler presets + InstrumentProtocol / Session parity
# ---------------------------------------------------------------------------


def test_granular_synth_roundtrip_and_protocol_parity(tmp_path: Path) -> None:
    wav_path = _write_test_wav(tmp_path / "grain_src.wav", freq=220.0)
    tl = Timeline(bpm=120.0)
    notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.8, velocity=100)]

    # File-backed GranularSynth
    gran = GranularSynth(
        wav_path,
        root_note=62,
        grain_ms=48.0,
        density=22.0,
        position=0.25,
        scan_rate=0.15,
        spray=0.08,
        pitch_jitter=0.1,
        window="tukey",
        stereo_spread=0.5,
        filter_type="lpf_2p",
        cutoff_hz=3200.0,
        resonance_db=3.0,
        attack_s=0.03,
        decay_s=0.12,
        sustain=0.75,
        release_s=0.2,
        seed=99,
    )
    assert isinstance(gran, InstrumentProtocol)
    assert {
        "position",
        "grain_ms",
        "density",
        "spray",
        "stereo_spread",
        "cutoff_hz",
    }.issubset(gran.parameter_specs().keys())
    assert set(gran.parameter_defaults().keys()) == set(gran.parameter_specs().keys())

    # Session.list_targets() exposes all 6 automatable parameters
    sess = Session(bpm=120.0)
    sess.add_track("gran", gran)
    gran_targets = {
        t["param"] for t in sess.list_targets(owner="gran") if t["category"] == "synth"
    }
    assert {
        "position",
        "grain_ms",
        "density",
        "spray",
        "stereo_spread",
        "cutoff_hz",
    }.issubset(gran_targets)

    p = preset_from_instrument(gran, name="my_grain")
    assert p.kind == "granular"
    saved = save_preset(p, tmp_path / "my_grain.json")
    reloaded = build_instrument_from_preset(
        load_preset(saved), allow_custom_dsp=False, allowed_root=tmp_path
    )
    assert type(reloaded) is GranularSynth
    assert reloaded.source == str(wav_path)
    assert reloaded.root_note == 62
    assert reloaded.grain_ms == pytest.approx(48.0)
    assert reloaded.density == pytest.approx(22.0)
    assert reloaded.position == pytest.approx(0.25)
    assert reloaded.scan_rate == pytest.approx(0.15)
    assert reloaded.spray == pytest.approx(0.08)
    assert reloaded.pitch_jitter == pytest.approx(0.1)
    assert reloaded.window == "tukey"
    assert reloaded.stereo_spread == pytest.approx(0.5)
    assert reloaded.cutoff_hz == pytest.approx(3200.0)
    assert reloaded.resonance_db == pytest.approx(3.0)
    assert reloaded.seed == 99

    ref_buf = gran.render(notes, timeline=tl, duration_beats=1.2)
    got_buf = reloaded.render(notes, timeline=tl, duration_beats=1.2)
    assert float(np.max(np.abs(ref_buf.data - got_buf.data))) == 0.0

    # Bundled sample key GranularSynth
    bundled_gran = GranularSynth("drums/kick04", grain_ms=30.0, density=14.0, seed=7)
    bundled_path = save_preset(
        preset_from_instrument(bundled_gran), tmp_path / "bundled_gran.json"
    )
    reloaded_bundled = build_instrument_from_preset(load_preset(bundled_path))
    assert type(reloaded_bundled) is GranularSynth
    assert reloaded_bundled.source == "drums/kick04"

    # In-memory AudioBuffer source raises ValueError on to_preset()
    in_mem_gran = GranularSynth(_make_test_stereo_buffer())
    with pytest.raises(ValueError, match="in-memory AudioBuffer"):
        in_mem_gran.to_preset()


def test_multizone_sampler_roundtrip_and_session_targets(tmp_path: Path) -> None:
    low_wav = _write_test_wav(tmp_path / "low_c3.wav", freq=130.81278)
    high_wav = _write_test_wav(tmp_path / "high_c5.wav", freq=523.25113)
    tl = Timeline(bpm=120.0)
    notes = [
        NoteEvent(pitch=48, start_beat=0.0, duration_beats=0.5, velocity=100),
        NoteEvent(pitch=72, start_beat=0.5, duration_beats=0.5, velocity=95),
    ]

    mz = MultiZoneSampler(
        zones=[
            SampleZone(
                source=low_wav,
                lokey=0,
                hikey=59,
                root_note=48,
                lovel=0,
                hivel=127,
                rr_group=1,
                loop=True,
                loop_start=100,
                loop_end=4000,
                loop_crossfade_ms=12.0,
                gain_db=-1.5,
                pan=-0.2,
                tune_cents=4.0,
                attack_s=0.01,
                release_s=0.18,
            ),
            SampleZone(
                source="drums/kick04",
                lokey=60,
                hikey=127,
                root_note=72,
                lovel=1,
                hivel=127,
                one_shot=True,
                gain_db=1.0,
                pan=0.25,
            ),
            SampleZone(
                source=high_wav,
                lokey=60,
                hikey=127,
                root_note=72,
                lovel=1,
                hivel=127,
                start_frac=0.05,
                end_frac=0.95,
                reverse=True,
            ),
        ],
        attack_s=0.008,
        decay_s=0.18,
        sustain=0.8,
        release_s=0.22,
        filter_type="lpf_2p",
        cutoff_hz=4800.0,
        resonance_db=2.5,
        flt_env_amount=0.2,
        flt_attack_s=0.01,
        flt_decay_s=0.12,
        flt_sustain=0.5,
        flt_release_s=0.15,
    )
    assert isinstance(mz, InstrumentProtocol)
    assert {"gain", "cutoff_hz"}.issubset(mz.parameter_specs().keys())
    assert {"gain", "cutoff_hz"}.issubset(mz.parameter_defaults().keys())

    # Session.list_targets() exposes gain and cutoff_hz
    sess = Session(bpm=120.0)
    sess.add_track("mz", mz)
    mz_targets = {
        t["param"] for t in sess.list_targets(owner="mz") if t["category"] == "synth"
    }
    assert {"gain", "cutoff_hz"}.issubset(mz_targets)

    # param_automation works for gain and cutoff_hz
    base_buf = mz.render(notes, timeline=tl, duration_beats=1.2)
    auto_buf = mz.render(
        notes,
        timeline=tl,
        duration_beats=1.2,
        param_automation={"gain": 0.4, "cutoff_hz": 700.0},
    )
    assert not np.allclose(base_buf.data, auto_buf.data, atol=1e-4)

    p = preset_from_instrument(mz, name="my_multizone")
    assert p.kind == "multi_zone_sampler"
    saved = save_preset(p, tmp_path / "my_multizone.json")
    reloaded = build_instrument_from_preset(
        load_preset(saved), allow_custom_dsp=False, allowed_root=tmp_path
    )
    assert type(reloaded) is MultiZoneSampler
    assert len(reloaded.zones) == 3
    assert reloaded.zones[0].lokey == 0
    assert reloaded.zones[0].hikey == 59
    assert reloaded.zones[0].rr_group == 1
    assert reloaded.zones[0].loop is True
    assert reloaded.zones[0].loop_start == 100
    assert reloaded.zones[0].loop_end == 4000
    assert reloaded.zones[1].source == "drums/kick04"
    assert reloaded.zones[1].one_shot is True
    assert reloaded.zones[2].reverse is True
    assert reloaded.cutoff_hz == pytest.approx(4800.0)
    assert reloaded.resonance_db == pytest.approx(2.5)

    got_buf = reloaded.render(notes, timeline=tl, duration_beats=1.2)
    assert float(np.max(np.abs(base_buf.data - got_buf.data))) == 0.0

    # In-memory AudioBuffer zone raises ValueError on to_preset()
    in_mem_mz = MultiZoneSampler(zones=[SampleZone(source=_make_test_stereo_buffer())])
    with pytest.raises(ValueError, match="in-memory AudioBuffer"):
        in_mem_mz.to_preset()


# ---------------------------------------------------------------------------
# 4. Multi-track Pattern presets + legacy single-track compatibility
# ---------------------------------------------------------------------------


def test_multitrack_pattern_preset_roundtrip_and_legacy_compat(tmp_path: Path) -> None:
    expr = NoteExpression(
        timbre=[(0.0, 0.3), (1.0, 0.9)],
        pressure=[(0.0, 0.5), (1.0, 0.8)],
        pitch_offset=[(0.0, 0.0), (1.0, 0.25)],
    )
    pat = Pattern(
        name="groove_kit",
        notes=[
            NoteEvent(
                pitch=60,
                start_beat=0.0,
                duration_beats=1.0,
                velocity=95,
                expression=expr,
            )
        ],
        tracks={
            "kick": [
                NoteEvent(pitch=36, start_beat=0.0, duration_beats=0.5, velocity=115),
                NoteEvent(pitch=36, start_beat=2.0, duration_beats=0.5, velocity=110),
            ],
            "snare": [
                NoteEvent(
                    pitch=38,
                    start_beat=1.0,
                    duration_beats=0.5,
                    velocity=105,
                    pan=0.15,
                    expression=expr,
                ),
                NoteEvent(
                    pitch=38,
                    start_beat=3.0,
                    duration_beats=0.5,
                    velocity=100,
                    chance=0.85,
                ),
            ],
        },
        cc_events=[CCEvent(controller=74, value=80, beat=1.5)],
        pitch_bends=[PitchBendEvent(semitones=1.5, beat=0.5)],
        length_beats=4.0,
    )

    p = preset_from_pattern(pat)
    saved = save_preset(p, tmp_path / "groove_kit.json")
    reloaded = pattern_from_preset(load_preset(saved))

    assert reloaded.name == "groove_kit"
    assert reloaded.length_beats == 4.0
    assert len(reloaded.notes) == 1
    assert reloaded.notes[0].expression == expr
    assert set(reloaded.tracks.keys()) == {"kick", "snare"}
    assert len(reloaded.tracks["kick"]) == 2
    assert len(reloaded.tracks["snare"]) == 2
    assert reloaded.tracks["snare"][0].pan == pytest.approx(0.15)
    assert reloaded.tracks["snare"][0].expression == expr
    assert reloaded.tracks["snare"][1].chance == pytest.approx(0.85)
    assert len(reloaded.cc_events) == 1
    assert len(reloaded.pitch_bends) == 1

    # Legacy single-track pattern JSON without "tracks" key loads cleanly
    legacy_payload = {
        "name": "legacy_clip",
        "kind": "pattern",
        "notes": [
            {"pitch": 60, "start_beat": 0.0, "duration_beats": 1.0, "velocity": 100}
        ],
    }
    legacy_path = tmp_path / "legacy_clip.json"
    legacy_path.write_text(json.dumps(legacy_payload), encoding="utf-8")
    legacy_pat = pattern_from_preset(load_preset(legacy_path))
    assert legacy_pat.name == "legacy_clip"
    assert len(legacy_pat.notes) == 1
    assert legacy_pat.tracks == {}
