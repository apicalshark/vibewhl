"""Tests for Session.inspect() additive detail fields and Session.list_targets()."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from vibewhl.core.buffer import AudioBuffer
from vibewhl.core.meter import MeterChange, MeterMap
from vibewhl.core.midi_fx import MidiFXChain
from vibewhl.core.modulation import (
    LFO,
    ADSRModulator,
    EnvelopeFollower,
    MacroKnob,
    StepModulator,
)
from vibewhl.core.pattern import Pattern
from vibewhl.core.playlist import PatternClip, clip_summary
from vibewhl.core.session import SendRoute, Session
from vibewhl.core.timeline import NoteEvent
from vibewhl.fx.chain import FXChain, FXStage, ParallelFX
from vibewhl.fx.racks import FrequencySplitFX, MidSideFX
from vibewhl.instruments.faust_synths import Synth
from vibewhl.instruments.granular import GranularSynth
from vibewhl.instruments.parameterized_synths import (
    DrawbarOrgan,
    FMSynth,
    SubtractiveSynth,
    SynthModRoute,
)
from vibewhl.instruments.protocol import ExpressiveInstrumentMixin, ParameterSpec
from vibewhl.instruments.sampler import MultiZoneSampler, SampleZone
from vibewhl.instruments.wavetable import WavetableSynth
from vibewhl.theory.tuning import TuningSystem


def _silence(seconds: float = 0.25) -> AudioBuffer:
    return AudioBuffer.silence(round(seconds * 48000))


def test_session_meter_map_and_tuning_system_inspect_and_timeline() -> None:
    meter_map = MeterMap(
        changes=[
            MeterChange(bar=0, numerator=4, denominator=4),
            MeterChange(bar=2, numerator=7, denominator=8),
        ]
    )
    tuning = TuningSystem.preset("just_intonation")
    session = Session(
        bpm=120.0,
        bars=4.0,
        meter_map=meter_map,
        tuning_system=tuning,
    )

    tl = session.timeline
    assert tl.meter_map == meter_map
    # 2 bars of 4/4 (8 beats) + 2 bars of 7/8 (7 beats) = 15 beats at 120 BPM = 7.5s
    assert tl.bars_to_seconds(4.0) == pytest.approx(7.5)

    info = session.inspect()
    assert info["meter_map"]["beats_per_bar"] == 4
    assert len(info["meter_map"]["changes"]) == 2
    assert info["meter_map"]["changes"][0]["bar"] == 0
    assert info["meter_map"]["changes"][0]["numerator"] == 4
    assert info["meter_map"]["changes"][0]["denominator"] == 4
    assert info["meter_map"]["changes"][1]["bar"] == 2
    assert info["meter_map"]["changes"][1]["numerator"] == 7
    assert info["meter_map"]["changes"][1]["denominator"] == 8
    assert info["meter_map"]["changes"][1]["label"] == "7/8"
    assert info["meter_map"]["changes"][1]["accent_grouping"] == [2, 2, 3]

    ts_info = info["tuning_system"]
    assert ts_info["name"] == "just_intonation"
    assert ts_info["status"] == "configured"
    assert ts_info["steps_per_period"] == 12
    assert ts_info["period_cents"] == pytest.approx(1200.0)
    assert len(ts_info["cents"]) == 12
    assert ts_info["reference_hz"] == pytest.approx(440.0)

    # Strict JSON serializability (no NaN / Inf / raw arrays)
    encoded = json.dumps(info, allow_nan=False)
    assert isinstance(encoded, str)


def test_session_default_tuning_and_meter_fallback() -> None:
    session = Session(bpm=120.0, bars=2.0)
    info = session.inspect()
    assert info["tuning_system"] == {"name": "12-TET", "status": "default"}
    assert info["meter_map"] == {"beats_per_bar": 4, "changes": []}
    assert "targets" not in info


def test_inspect_fx_stage_details_bypass_mix_params_and_parallel_fx() -> None:
    lead_fx = (
        FXChain().highpass(120.0).lowpass(4800.0).delay(0.25, feedback=0.4, mix=0.35)
    )
    lead_fx[0].set_enabled(False)
    lead_fx[1].set_mix(0.6)
    lead_fx[1].set_param("cutoff", 3200.0)

    branch_a = FXChain().distortion(12.0)
    branch_b = FXChain().reverb(room_size=0.7, wet_level=0.5)
    branch_b[0].set_enabled(False)
    bus_fx = FXChain()._add_parallel_stage(
        [None, branch_a, branch_b],
        weights=[0.5, 0.3, 0.2],
        enabled=True,
        mix=0.75,
    )

    master_fx = FXChain().gain(-1.5)
    post_fx = FXChain().gain(0.0)
    post_fx[0].set_enabled(False)

    session = Session(
        bpm=120.0,
        bars=1.0,
        master_fx=master_fx,
        post_master_fx=post_fx,
    )
    session.add_bus("music", fx=bus_fx)
    session.add_track("lead", _silence(), bus="music", fx=lead_fx)

    info = session.inspect()
    # Backward compatibility: fx_stages remains list[str]
    assert info["tracks"]["lead"]["fx_stages"] == ["highpass", "lowpass", "delay"]
    assert info["buses"]["music"]["fx_stages"] == ["parallel"]
    assert info["master_fx_stages"] == ["gain"]
    assert info["post_master_fx_stages"] == ["gain"]

    lead_details = info["tracks"]["lead"]["fx_stage_details"]
    assert len(lead_details) == 3
    assert lead_details[0]["index"] == 0
    assert lead_details[0]["name"] == "highpass"
    assert lead_details[0]["enabled"] is False
    assert lead_details[0]["mix"] == pytest.approx(1.0)
    assert lead_details[0]["params"]["cutoff_hz"] == pytest.approx(120.0)

    assert lead_details[1]["index"] == 1
    assert lead_details[1]["enabled"] is True
    assert lead_details[1]["mix"] == pytest.approx(0.6)
    assert lead_details[1]["params"]["cutoff_hz"] == pytest.approx(3200.0)

    bus_details = info["buses"]["music"]["fx_stage_details"]
    assert len(bus_details) == 1
    par = bus_details[0]
    assert par["name"] == "parallel"
    assert par["method_name"] == "parallel"
    assert par["enabled"] is True
    assert par["mix"] == pytest.approx(0.75)
    assert par["weights"] == [
        pytest.approx(0.5),
        pytest.approx(0.3),
        pytest.approx(0.2),
    ]
    assert "chains" not in par["params"]
    assert len(par["branches"]) == 3
    assert par["branches"][0]["type"] == "dry"
    assert par["branches"][0]["stages"] == []
    assert par["branches"][1]["type"] == "FXChain"
    assert par["branches"][1]["stages"][0]["name"] == "distortion"
    assert par["branches"][2]["type"] == "FXChain"
    assert par["branches"][2]["stages"][0]["name"] == "reverb"
    assert par["branches"][2]["stages"][0]["enabled"] is False

    assert info["master_fx_stage_details"][0]["params"]["gain_db"] == pytest.approx(
        -1.5
    )
    assert info["post_master_fx_stage_details"][0]["enabled"] is False

    # inspect_text surfaces bypass markers concisely
    text = session.inspect_text()
    assert "highpass(bypassed)" in text
    assert "gain(bypassed)" in text
    # Non-bypassed stages do not carry bypass marker
    assert "lowpass(bypassed)" not in text

    json.dumps(info, allow_nan=False)


def test_inspect_instrument_details_synth_wavetable_and_none() -> None:
    synth = Synth(
        "supersaw",
        params={"cutoff": 1850.0, "detune": 0.02},
        num_voices=8,
        oversample=2,
    )
    wt = WavetableSynth(
        "moog",
        wavetable_b="saw",
        morph=0.35,
        cutoff_hz=2600.0,
        resonance=2.5,
        env_amount=0.4,
    )

    session = Session(bpm=120.0, bars=1.0)
    session.add_instrument_track("lead", synth)
    session.add_instrument_track("pad", wt)
    session.add_track("audio_only", _silence())

    info = session.inspect()
    # Backward compatibility: instrument remains class name string or None
    assert info["tracks"]["lead"]["instrument"] == "Synth"
    assert info["tracks"]["pad"]["instrument"] == "WavetableSynth"
    assert info["tracks"]["audio_only"]["instrument"] is None
    assert info["tracks"]["audio_only"]["instrument_details"] is None

    lead_inst = info["tracks"]["lead"]["instrument_details"]
    assert lead_inst["class"] == "Synth"
    assert lead_inst["preset"] == "supersaw"
    assert lead_inst["num_voices"] == 8
    assert lead_inst["oversample"] == 2
    assert lead_inst["params"]["cutoff"] == pytest.approx(1850.0)
    assert lead_inst["params"]["detune"] == pytest.approx(0.02)

    # Also verify a Synth with no param overrides still surfaces compiled defaults
    default_synth = Synth("reese_bass")
    session.add_instrument_track("bass", default_synth)
    bass_inst = session.inspect()["tracks"]["bass"]["instrument_details"]
    assert bass_inst["preset"] == "reese_bass"
    assert bass_inst["params"]["cutoff"] == pytest.approx(750.0)
    assert bass_inst["params"]["res"] == pytest.approx(0.35)

    pad_inst = info["tracks"]["pad"]["instrument_details"]
    assert pad_inst["class"] == "WavetableSynth"
    assert pad_inst["wavetable"] == "moog"
    assert pad_inst["wavetable_b"] == "saw"
    assert pad_inst["morph"] == pytest.approx(0.35)
    assert pad_inst["params"]["cutoff_hz"] == pytest.approx(2600.0)
    assert pad_inst["params"]["resonance"] == pytest.approx(2.5)
    assert pad_inst["params"]["env_amount"] == pytest.approx(0.4)

    json.dumps(info, allow_nan=False)


def test_list_targets_resolves_every_canonical_and_alias_target() -> None:
    lead_fx = FXChain().lowpass(3500.0).delay(0.25, feedback=0.3, mix=0.4)
    bus_fx = FXChain().compressor(threshold_db=-18.0, ratio=4.0)
    master_fx = FXChain().gain(-0.5)

    session = Session(bpm=120.0, bars=1.0, master_fx=master_fx)
    session.add_aux("hall", fx=bus_fx)
    session.add_bus("drums", fx=FXChain().highpass(40.0), sends={"hall": -6.0})
    session.add_instrument_track(
        "lead",
        Synth("supersaw", params={"cutoff": 2200.0}),
        fx=lead_fx,
        sends={"hall": SendRoute("hall", -4.5, pre_fader=True)},
        trim_db=-1.0,
        fader_db=-2.0,
        pan=0.25,
        width=1.2,
    )
    # Name collision: track and bus both named "drums"
    session.add_track("drums", _silence(), bus="drums")

    targets = session.list_targets()
    assert len(targets) > 0
    # Default call omits aliases
    assert all("aliases" not in item for item in targets)

    target_map = {item["target"]: item for item in targets}

    # Check expected categories are present
    assert "lead.gain_db" in target_map
    assert target_map["lead.gain_db"]["base"] == pytest.approx(-1.0)
    assert "lead.fader_db" in target_map
    assert target_map["lead.fader_db"]["base"] == pytest.approx(-2.0)
    assert "lead.pan" in target_map
    assert "lead.width" in target_map
    assert "lead.send:hall" in target_map
    assert target_map["lead.send:hall"]["base"] == pytest.approx(-4.5)
    assert "lead.fx:0.cutoff_hz" in target_map
    assert target_map["lead.fx:0.cutoff_hz"]["base"] == pytest.approx(3500.0)
    assert "lead.synth:cutoff" in target_map
    assert target_map["lead.synth:cutoff"]["base"] == pytest.approx(2200.0)

    assert "bus:hall.gain_db" in target_map
    assert (
        "bus:hall.fader_db" in target_map
    )  # unified fader_db on both Track and Bus (PR #57/#91)
    assert "bus:drums.send:hall" in target_map
    assert "bus:drums.fx:0.cutoff_hz" in target_map
    assert "master.fx:0.gain_db" in target_map
    assert target_map["master.fx:0.gain_db"]["base"] == pytest.approx(-0.5)

    # Every canonical target must resolve cleanly in _resolve_target()
    for item in targets:
        owner_kind, owner, category, extra = session._resolve_target(item["target"])
        assert owner_kind == item["owner_kind"]
        assert owner == item["owner"]
        assert category == item["category"]
        base = session._target_base(owner_kind, owner, category, extra)
        assert base == pytest.approx(item["base"])

    # With include_aliases=True, verify aliases and that every target_alias resolves too
    targets_with_aliases = session.list_targets(include_aliases=True)
    alias_map = {item["target"]: item for item in targets_with_aliases}
    assert "cutoff" in alias_map["lead.fx:0.cutoff_hz"]["aliases"]
    assert "freq" in alias_map["lead.fx:0.cutoff_hz"]["aliases"]
    assert "volume" in alias_map["lead.fader_db"]["aliases"]
    assert "fader" in alias_map["lead.fader_db"]["aliases"]
    assert "stereo_width" in alias_map["lead.width"]["aliases"]

    for item in targets_with_aliases:
        for alias_target in item["target_aliases"]:
            owner_kind, owner, category, _ = session._resolve_target(alias_target)
            assert owner_kind == item["owner_kind"]
            assert owner == item["owner"]
            assert category == item["category"]

    # Owner filtering
    lead_only = session.list_targets(owner="lead")
    assert lead_only and all(
        t["owner"] == "lead" and t["owner_kind"] == "track" for t in lead_only
    )

    bus_drums_only = session.list_targets(owner="bus:drums")
    assert bus_drums_only and all(
        t["owner"] == "drums" and t["owner_kind"] == "bus" for t in bus_drums_only
    )

    aux_hall_only = session.list_targets(owner="aux:hall")
    assert aux_hall_only and all(
        t["owner"] == "hall" and t["owner_kind"] == "bus" for t in aux_hall_only
    )

    master_only = session.list_targets(owner="master")
    assert [t["target"] for t in master_only] == [
        "master.gain_db",
        "master.width",
        "master.fx:0.gain_db",
    ]

    assert session.list_targets(owner="does_not_exist") == []

    # Embedded targets via inspect(include_targets=True)
    info_with_targets = session.inspect(include_targets=True)
    assert info_with_targets["targets"] == targets
    json.dumps(info_with_targets, allow_nan=False)
    json.dumps(targets_with_aliases, allow_nan=False)


def test_inspect_json_safe_handles_nan_inf_and_numpy_arrays() -> None:
    chain = FXChain()
    chain._stages.append(
        FXStage(
            processor=lambda b: b,
            is_plugin=False,
            name="custom_dsp",
            enabled=True,
            mix=1.0,
            params={
                "bad_nan": float("nan"),
                "bad_inf": float("inf"),
                "ir_array": np.zeros((2, 16), dtype=np.float32),
                "ok_val": np.float32(0.5),
            },
        )
    )
    # Also test a nested ParallelFX inside a ParallelFX
    nested_par = ParallelFX([None, FXChain().gain(-3.0)], weights=[0.5, 0.5])
    chain._stages.append(
        FXStage(
            processor=ParallelFX([nested_par], weights=[1.0]),
            is_plugin=False,
            name="outer_parallel",
            enabled=True,
            mix=1.0,
        )
    )

    class CustomInst:
        def __init__(self) -> None:
            self.preset = "my_preset"
            self.params: dict[str, Any] = {
                "cutoff": np.float64(1200.0),
                "nan_param": float("nan"),
                "table": np.ones(8, dtype=np.float32),
            }

        def render(self, notes, **kwargs):
            return _silence()

    session = Session(bpm=120.0, bars=1.0)
    session.add_instrument_track("x", CustomInst(), fx=chain)

    info = session.inspect(include_targets=True)
    # Must serialize with allow_nan=False (raises ValueError if any NaN/Inf/ndarray leaked)
    dumped = json.dumps(info, allow_nan=False)
    parsed = json.loads(dumped)

    stage0 = parsed["tracks"]["x"]["fx_stage_details"][0]
    assert stage0["params"]["bad_nan"] is None
    assert stage0["params"]["bad_inf"] is None
    assert stage0["params"]["ir_array"] == {
        "type": "ndarray",
        "shape": [2, 16],
        "dtype": "float32",
    }
    assert stage0["params"]["ok_val"] == pytest.approx(0.5)

    stage1 = parsed["tracks"]["x"]["fx_stage_details"][1]
    assert stage1["branches"][0]["type"] == "ParallelFX"
    assert stage1["branches"][0]["branches"][1]["stages"][0]["name"] == "gain"

    # Non-finite stage params must not appear in list_targets()
    fx_targets = [t for t in parsed["targets"] if t["category"] == "fx"]
    assert [t["param"] for t in fx_targets] == ["ok_val"]


def test_session_tuning_and_tuning_system_audio_diff_render_and_preview(
    tmp_path: Path,
) -> None:
    tuning = TuningSystem.preset("24-TET")
    sine_cycle = np.sin(
        2.0 * np.pi * np.arange(2048, dtype=np.float32) / 2048.0
    ).astype(np.float32)
    notes = [
        NoteEvent(pitch=64, start_beat=0.0, duration_beats=2.0, velocity=110),
        NoteEvent(pitch=66, start_beat=4.0, duration_beats=2.0, velocity=110),
    ]

    def _make_engine() -> WavetableSynth:
        return WavetableSynth(sine_cycle, attack_s=0.005, release_s=0.02)

    sess_12tet = Session(bpm=120.0, bars=2.0, title="12tet")
    sess_12tet.add_track("tone", instrument=_make_engine(), pattern=notes)

    sess_tuning = Session(bpm=120.0, bars=2.0, tuning=tuning, title="19edo_tuning")
    sess_tuning.add_track("tone", instrument=_make_engine(), pattern=notes)

    with pytest.warns(DeprecationWarning, match="tuning"):
        sess_alias = Session(
            bpm=120.0, bars=2.0, tuning_system=tuning, title="19edo_alias"
        )
    sess_alias.add_track("tone", instrument=_make_engine(), pattern=notes)

    assert sess_alias.tuning is tuning
    assert (
        sess_alias.inspect()["tuning_system"] == sess_tuning.inspect()["tuning_system"]
    )

    b_12tet = sess_12tet.render(tmp_path / "r_12tet")
    b_tuning = sess_tuning.render(tmp_path / "r_tuning")
    b_alias = sess_alias.render(tmp_path / "r_alias")

    diff_tuning_vs_12tet = float(np.max(np.abs(b_tuning.mix.data - b_12tet.mix.data)))
    diff_alias_vs_12tet = float(np.max(np.abs(b_alias.mix.data - b_12tet.mix.data)))
    assert diff_tuning_vs_12tet > 0.1
    assert diff_alias_vs_12tet > 0.1
    assert np.allclose(b_alias.mix.data, b_tuning.mix.data, atol=1e-6)

    p_12tet = sess_12tet.render_preview(bars=(0.0, 1.0))
    p_tuning = sess_tuning.render_preview(bars=(0.0, 1.0))
    p_alias = sess_alias.render_preview(bars=(0.0, 1.0))

    preview_diff_tuning = float(
        np.max(np.abs(p_tuning.audio.data - p_12tet.audio.data))
    )
    preview_diff_alias = float(np.max(np.abs(p_alias.audio.data - p_12tet.audio.data)))
    assert preview_diff_tuning > 0.1
    assert preview_diff_alias > 0.1
    assert np.allclose(p_alias.audio.data, p_tuning.audio.data, atol=1e-6)


def test_inspect_expands_frequency_split_and_mid_side_racks_without_placeholders() -> (
    None
):
    low_chain = FXChain().highpass(35.0)
    mid_chain = FXChain().distortion(8.0)
    mid_chain[0].set_enabled(False)
    high_chain = FXChain().lowpass(12000.0)

    ms_mid = FXChain().compressor(threshold_db=-16.0, ratio=3.0)
    ms_side = FXChain().highpass(220.0).gain(1.5)
    ms_side[1].set_enabled(False)

    rack_fx = (
        FXChain()
        .frequency_split(
            crossovers=[150.0, 3500.0],
            chains=[low_chain, mid_chain, high_chain],
            weights=[1.0, 0.9, 1.1],
            mutes=[False, False, True],
            solos=[False, False, False],
            linear_phase=True,
            mix=0.85,
        )
        .mid_side(
            mid_chain=ms_mid,
            side_chain=ms_side,
            mid_gain_db=0.5,
            side_gain_db=-1.5,
            mix=0.9,
        )
    )

    # Also test a MidSideFX nested inside a FrequencySplitFX band
    nested_ms = MidSideFX(FXChain().gain(-2.0), None, side_gain_db=-3.0)
    nested_split = FrequencySplitFX([300.0], [None, nested_ms])
    bus_fx = FXChain().add_stage(nested_split, name="nested_split")

    session = Session(bpm=120.0, bars=1.0)
    session.add_bus("mix", fx=bus_fx)
    session.add_track("synth", _silence(), bus="mix", fx=rack_fx)

    info = session.inspect()
    encoded = json.dumps(info, allow_nan=False)
    parsed = json.loads(encoded)

    stages = parsed["tracks"]["synth"]["fx_stage_details"]
    assert len(stages) == 2

    split_stage = stages[0]
    assert split_stage["name"] == "frequency_split"
    assert split_stage["type"] == "FrequencySplitFX"
    assert split_stage["mix"] == pytest.approx(0.85)
    assert split_stage["crossovers"] == [pytest.approx(150.0), pytest.approx(3500.0)]
    assert split_stage["linear_phase"] is True
    assert "chains" not in split_stage["params"]
    assert len(split_stage["bands"]) == 3
    assert split_stage["bands"][0]["low_hz"] is None
    assert split_stage["bands"][0]["high_hz"] == pytest.approx(150.0)
    assert split_stage["bands"][0]["stages"][0]["name"] == "highpass"
    assert split_stage["bands"][0]["stages"][0]["params"]["cutoff_hz"] == pytest.approx(
        35.0
    )
    assert split_stage["bands"][1]["stages"][0]["name"] == "distortion"
    assert split_stage["bands"][1]["stages"][0]["enabled"] is False
    assert split_stage["bands"][2]["mute"] is True
    assert split_stage["bands"][2]["stages"][0]["name"] == "lowpass"

    ms_stage = stages[1]
    assert ms_stage["name"] == "mid_side"
    assert ms_stage["type"] == "MidSideFX"
    assert ms_stage["mid_gain_db"] == pytest.approx(0.5)
    assert ms_stage["side_gain_db"] == pytest.approx(-1.5)
    assert "mid_chain" not in ms_stage["params"]
    assert "side_chain" not in ms_stage["params"]
    assert ms_stage["mid_chain"]["stages"][0]["name"] == "compressor"
    assert ms_stage["side_chain"]["stages"][0]["name"] == "highpass"
    assert ms_stage["side_chain"]["stages"][1]["name"] == "gain"
    assert ms_stage["side_chain"]["stages"][1]["enabled"] is False

    # Verify nested rack expansion
    nested_stage = parsed["buses"]["mix"]["fx_stage_details"][0]
    assert nested_stage["bands"][0]["type"] == "dry"
    assert nested_stage["bands"][1]["type"] == "MidSideFX"
    assert nested_stage["bands"][1]["mid_chain"]["stages"][0]["name"] == "gain"
    assert nested_stage["bands"][1]["side_chain"]["type"] == "dry"


def test_inspect_and_clip_summary_and_inspect_text_expose_midi_fx_details() -> None:
    track_mfx = (
        MidiFXChain()
        .velocity_processor(scale=0.85)
        .humanizer(timing_beats=0.02, seed=7)
    )
    track_mfx.set_enabled(0, False)

    clip_mfx = (
        MidiFXChain()
        .note_length(scale=0.5)
        .random_probability(probability=0.9, seed=11)
    )
    clip_mfx.set_enabled(1, False)

    pat = Pattern(
        name="riff",
        notes=[NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=100)],
        length_beats=4.0,
    )
    clip = PatternClip(pattern=pat, start_beat=0.0, midi_fx=clip_mfx)

    session = Session(bpm=120.0, bars=1.0)
    session.add_instrument_track("keys", Synth("supersaw"), midi_fx=track_mfx)
    session.add_clip("keys", clip)

    summary = clip_summary(clip, session.timeline)
    assert summary["midi_fx_stages"] == ["note_length", "random_probability"]
    assert summary["midi_fx_stage_details"] == clip_mfx.inspect()
    assert summary["midi_fx_stage_details"][0]["enabled"] is True
    assert summary["midi_fx_stage_details"][1]["enabled"] is False
    assert summary["midi_fx_stage_details"][1]["seed"] == 11

    info = session.inspect()
    track_info = info["tracks"]["keys"]
    assert track_info["midi_fx_stages"] == ["velocity_processor", "humanizer"]
    assert track_info["midi_fx_stage_details"] == track_mfx.inspect()
    assert track_info["midi_fx_stage_details"][0]["enabled"] is False
    assert track_info["midi_fx_stage_details"][1]["seed"] == 7
    assert track_info["clips"][0]["midi_fx_stage_details"][0]["name"] == "note_length"
    assert track_info["clips"][0]["midi_fx_stage_details"][1]["enabled"] is False

    text = session.inspect_text()
    assert "midi_fx=['velocity_processor(bypassed)', 'humanizer']" in text
    json.dumps(info, allow_nan=False)


def test_inspect_instrument_details_for_granular_sampler_and_parameterized_synths() -> (
    None
):
    buf = _silence(0.2)
    granular = GranularSynth(
        buf,
        root_note=64,
        grain_ms=80.0,
        density=24.0,
        position=0.25,
        scan_rate=0.1,
        spray=0.15,
        pitch_jitter=0.2,
        window="gaussian",
        stereo_spread=0.6,
        filter_type="lpf_2p",
        cutoff_hz=3200.0,
        resonance_db=3.5,
        seed=99,
    )
    sampler = MultiZoneSampler(
        zones=[
            SampleZone(
                buf, lokey=36, hikey=59, root_note=48, lovel=1, hivel=127, loop=True
            ),
            SampleZone(
                buf,
                lokey=60,
                hikey=84,
                root_note=72,
                lovel=64,
                hivel=127,
                one_shot=True,
            ),
        ],
        filter_type="hpf_2p",
        cutoff_hz=450.0,
        resonance_db=2.0,
        flt_env_amount=0.5,
    )
    sub = SubtractiveSynth(
        osc1_waveform="saw",
        osc2_waveform="pwm",
        filter_mode="lp24",
        unison_voices=3,
        lfo1_waveform="tri",
        mod_routes=[SynthModRoute("lfo1", "cutoff", 0.3, via="cc1")],
    )
    fm = FMSynth(
        algorithm=5,
        lfo2_waveform="square",
        mod_routes=[SynthModRoute("velocity", "mod_index", 0.4)],
    )
    organ = DrawbarOrgan(
        drawbars=(8.0, 6.0, 8.0, 4.0, 0.0, 0.0, 0.0, 0.0, 2.0),
        percussion_harmonic=3,
        vibrato_mode="vibrato",
    )

    session = Session(bpm=120.0, bars=1.0)
    session.add_instrument_track("gran", granular)
    session.add_instrument_track("samp", sampler)
    session.add_instrument_track("sub", sub)
    session.add_instrument_track("fm", fm)
    session.add_instrument_track("org", organ)

    info = session.inspect()
    json.dumps(info, allow_nan=False)

    g_det = info["tracks"]["gran"]["instrument_details"]
    assert g_det["class"] == "GranularSynth"
    assert g_det["grain_ms"] == pytest.approx(80.0)
    assert g_det["density"] == pytest.approx(24.0)
    assert g_det["position"] == pytest.approx(0.25)
    assert g_det["window"] == "gaussian"
    assert g_det["stereo_spread"] == pytest.approx(0.6)
    assert g_det["filter_type"] == "lpf_2p"
    assert g_det["cutoff_hz"] == pytest.approx(3200.0)
    assert g_det["resonance_db"] == pytest.approx(3.5)

    s_det = info["tracks"]["samp"]["instrument_details"]
    assert s_det["class"] == "MultiZoneSampler"
    assert s_det["num_zones"] == 2
    assert len(s_det["zones"]) == 2
    assert s_det["zones"][0]["lokey"] == 36
    assert s_det["zones"][0]["hikey"] == 59
    assert s_det["zones"][0]["loop"] is True
    assert s_det["zones"][1]["one_shot"] is True
    assert s_det["filter_type"] == "hpf_2p"
    assert s_det["cutoff_hz"] == pytest.approx(450.0)
    assert s_det["flt_env_amount"] == pytest.approx(0.5)

    sub_det = info["tracks"]["sub"]["instrument_details"]
    assert sub_det["class"] == "SubtractiveSynth"
    assert sub_det["osc1_waveform"] == "saw"
    assert sub_det["osc2_waveform"] == "pwm"
    assert sub_det["filter_mode"] == "lp24"
    assert sub_det["unison_voices"] == 3
    assert sub_det["lfo1_waveform"] == "tri"
    assert sub_det["mod_routes"] == [
        {"index": 0, "source": "lfo1", "target": "cutoff", "amount": 0.3, "via": "cc1"}
    ]

    fm_det = info["tracks"]["fm"]["instrument_details"]
    assert fm_det["class"] == "FMSynth"
    assert fm_det["algorithm"] == 5
    assert fm_det["algorithm_name"] == "dual_pairs"
    assert fm_det["lfo2_waveform"] == "square"
    assert len(fm_det["operators"]) == 4
    assert fm_det["mod_routes"] == [
        {
            "index": 0,
            "source": "velocity",
            "target": "mod_index",
            "amount": 0.4,
            "via": None,
        }
    ]

    org_det = info["tracks"]["org"]["instrument_details"]
    assert org_det["class"] == "DrawbarOrgan"
    assert org_det["drawbars"] == [8.0, 6.0, 8.0, 4.0, 0.0, 0.0, 0.0, 0.0, 2.0]
    assert org_det["percussion_harmonic"] == 3
    assert org_det["vibrato_mode"] == "vibrato"


def test_list_targets_covers_master_post_master_modulators_and_new_synths_contract() -> (
    None
):
    buf = _silence(0.2)
    granular = GranularSynth(
        buf, grain_ms=50.0, density=20.0, position=0.3, cutoff_hz=4000.0
    )
    sampler = MultiZoneSampler([SampleZone(buf)], cutoff_hz=2800.0)

    session = Session(
        bpm=120.0,
        bars=1.0,
        master_gain_db=-1.25,
        master_width=1.15,
        master_fx=FXChain().gain(-0.5),
        post_master_fx=FXChain().lowpass(14000.0),
    )
    session.add_instrument_track("gran", granular)
    session.add_instrument_track("samp", sampler)

    session.add_modulator("lfo1", LFO(rate_hz=2.5, phase=0.25, depth=0.8))
    session.add_modulator(
        "env1", EnvelopeFollower(sensitivity_db=3.0, depth=0.6, offset=0.1)
    )
    session.add_modulator("adsr1", ADSRModulator(depth=0.9))
    session.add_modulator("step1", StepModulator([0.0, 1.0], depth=0.7))
    session.add_modulator("macro1", MacroKnob("macro1", value=0.4))

    targets = session.list_targets()
    target_map = {item["target"]: item for item in targets}

    # Master strip & post-master FX
    assert target_map["master.gain_db"]["base"] == pytest.approx(-1.25)
    assert target_map["master.width"]["base"] == pytest.approx(1.15)
    assert target_map["master.fx:0.gain_db"]["base"] == pytest.approx(-0.5)
    assert target_map["post_master_fx:0.cutoff_hz"]["base"] == pytest.approx(14000.0)

    # Modulators
    assert target_map["mod:lfo1.rate_hz"]["base"] == pytest.approx(2.5)
    assert target_map["mod:lfo1.phase"]["base"] == pytest.approx(0.25)
    assert target_map["mod:lfo1.depth"]["base"] == pytest.approx(0.8)
    assert target_map["mod:env1.sensitivity_db"]["base"] == pytest.approx(3.0)
    assert target_map["mod:env1.depth"]["base"] == pytest.approx(0.6)
    assert target_map["mod:env1.offset"]["base"] == pytest.approx(0.1)
    assert target_map["mod:adsr1.depth"]["base"] == pytest.approx(0.9)
    assert target_map["mod:step1.depth"]["base"] == pytest.approx(0.7)
    assert target_map["mod:macro1.value"]["base"] == pytest.approx(0.4)

    # GranularSynth & MultiZoneSampler synth targets
    for param in (
        "position",
        "grain_ms",
        "density",
        "spray",
        "stereo_spread",
        "cutoff_hz",
    ):
        assert f"gran.synth:{param}" in target_map
    assert target_map["gran.synth:grain_ms"]["base"] == pytest.approx(50.0)
    assert target_map["gran.synth:cutoff_hz"]["base"] == pytest.approx(4000.0)

    assert target_map["samp.synth:gain"]["base"] == pytest.approx(1.0)
    assert target_map["samp.synth:cutoff_hz"]["base"] == pytest.approx(2800.0)

    # Contract test: every emitted canonical target resolves and returns a finite baseline
    for item in targets:
        owner_kind, owner, category, extra = session._resolve_target(item["target"])
        assert owner_kind == item["owner_kind"]
        assert owner == item["owner"]
        assert category == item["category"]
        base = session._target_base(owner_kind, owner, category, extra)
        assert math.isfinite(base)
        assert base == pytest.approx(item["base"])

    # Every alias target resolves too
    for item in session.list_targets(include_aliases=True):
        for alias_target in item["target_aliases"]:
            owner_kind, owner, category, extra = session._resolve_target(alias_target)
            assert owner_kind == item["owner_kind"]
            assert owner == item["owner"]
            assert category == item["category"]
            base = session._target_base(owner_kind, owner, category, extra)
            assert math.isfinite(base)

    # Owner filtering for post_master, post_master_fx, mod, and mod:<name>
    pm1 = session.list_targets(owner="post_master")
    pm2 = session.list_targets(owner="post_master_fx")
    assert pm1 == pm2
    assert [t["target"] for t in pm1] == ["post_master_fx:0.cutoff_hz"]

    all_mods = session.list_targets(owner="mod")
    assert all_mods and all(t["owner_kind"] == "mod" for t in all_mods)
    assert {t["owner"] for t in all_mods} == {
        "lfo1",
        "env1",
        "adsr1",
        "step1",
        "macro1",
    }

    lfo_only = session.list_targets(owner="mod:lfo1")
    assert [t["target"] for t in lfo_only] == [
        "mod:lfo1.rate_hz",
        "mod:lfo1.phase",
        "mod:lfo1.depth",
    ]
    assert session.list_targets(owner="mod:nonexistent") == []


def test_custom_rack_and_custom_instrument_protocols_auto_discovered() -> None:
    class CustomRack:
        def __init__(self, subchain: FXChain) -> None:
            self.subchain = subchain
            self.enabled = True
            self.mix = 0.5

        def process(self, buf: AudioBuffer) -> AudioBuffer:
            return self.subchain.process(buf)

        def inspect(self) -> dict[str, Any]:
            return {
                "type": "CustomRack",
                "enabled": self.enabled,
                "mix": self.mix,
                "custom_tag": "my_rack_v1",
                "sub_stages": [
                    {"name": st.name, "enabled": st.enabled}
                    for st in self.subchain._stages
                ],
            }

    class CustomInstrument(ExpressiveInstrumentMixin):
        def __init__(self) -> None:
            self.mode = "spectral"

        def parameter_specs(self) -> dict[str, ParameterSpec]:
            return {
                "shimmer": ParameterSpec("shimmer", 0.42, min_value=0.0, max_value=1.0),
                "tilt": ParameterSpec("tilt", -0.15, min_value=-1.0, max_value=1.0),
            }

        def inspect(self) -> dict[str, Any]:
            return {"mode": self.mode, "harmonic_count": 16}

        def render(self, notes, **kwargs) -> AudioBuffer:
            return _silence()

    rack = CustomRack(FXChain().gain(-3.0))
    fx = FXChain().add_stage(rack, name="custom_rack", mix=0.8)

    session = Session(bpm=120.0, bars=1.0)
    session.add_instrument_track("custom", CustomInstrument(), fx=fx)

    info = session.inspect(include_targets=True)
    json.dumps(info, allow_nan=False)

    stage_det = info["tracks"]["custom"]["fx_stage_details"][0]
    assert stage_det["name"] == "custom_rack"
    assert stage_det["type"] == "CustomRack"
    assert stage_det["custom_tag"] == "my_rack_v1"
    assert stage_det["mix"] == pytest.approx(0.4)
    assert stage_det["sub_stages"] == [{"name": "gain", "enabled": True}]

    inst_det = info["tracks"]["custom"]["instrument_details"]
    assert inst_det["class"] == "CustomInstrument"
    assert inst_det["mode"] == "spectral"
    assert inst_det["harmonic_count"] == 16
    assert inst_det["params"]["shimmer"] == pytest.approx(0.42)
    assert inst_det["params"]["tilt"] == pytest.approx(-0.15)

    target_map = {t["target"]: t for t in info["targets"]}
    assert target_map["custom.synth:shimmer"]["base"] == pytest.approx(0.42)
    assert target_map["custom.synth:tilt"]["base"] == pytest.approx(-0.15)
    for key in ("custom.synth:shimmer", "custom.synth:tilt"):
        ok, ow, cat, ex = session._resolve_target(key)
        assert session._target_base(ok, ow, cat, ex) == pytest.approx(
            target_map[key]["base"]
        )
