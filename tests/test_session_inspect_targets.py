"""Tests for Session.inspect() additive detail fields and Session.list_targets()."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from vibewhl.core.buffer import AudioBuffer
from vibewhl.core.meter import MeterChange, MeterMap
from vibewhl.core.session import SendRoute, Session
from vibewhl.core.timeline import NoteEvent
from vibewhl.fx.chain import FXChain, FXStage, ParallelFX
from vibewhl.instruments.faust_synths import Synth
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
    lead_fx = FXChain().highpass(120.0).lowpass(4800.0).delay(0.25, feedback=0.4, mix=0.35)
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
    assert par["weights"] == [pytest.approx(0.5), pytest.approx(0.3), pytest.approx(0.2)]
    assert "chains" not in par["params"]
    assert len(par["branches"]) == 3
    assert par["branches"][0]["type"] == "dry"
    assert par["branches"][0]["stages"] == []
    assert par["branches"][1]["type"] == "FXChain"
    assert par["branches"][1]["stages"][0]["name"] == "distortion"
    assert par["branches"][2]["type"] == "FXChain"
    assert par["branches"][2]["stages"][0]["name"] == "reverb"
    assert par["branches"][2]["stages"][0]["enabled"] is False

    assert info["master_fx_stage_details"][0]["params"]["gain_db"] == pytest.approx(-1.5)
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
        gain_db=-1.0,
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
    assert "bus:hall.fader_db" in target_map  # unified fader_db on both Track and Bus (PR #57/#91)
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
    assert lead_only and all(t["owner"] == "lead" and t["owner_kind"] == "track" for t in lead_only)

    bus_drums_only = session.list_targets(owner="bus:drums")
    assert bus_drums_only and all(
        t["owner"] == "drums" and t["owner_kind"] == "bus" for t in bus_drums_only
    )

    aux_hall_only = session.list_targets(owner="aux:hall")
    assert aux_hall_only and all(
        t["owner"] == "hall" and t["owner_kind"] == "bus" for t in aux_hall_only
    )

    master_only = session.list_targets(owner="master")
    assert len(master_only) == 1
    assert master_only[0]["target"] == "master.fx:0.gain_db"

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
    assert stage0["params"]["ir_array"] == {"type": "ndarray", "shape": [2, 16], "dtype": "float32"}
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
    assert sess_alias.inspect()["tuning_system"] == sess_tuning.inspect()["tuning_system"]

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

    preview_diff_tuning = float(np.max(np.abs(p_tuning.audio.data - p_12tet.audio.data)))
    preview_diff_alias = float(np.max(np.abs(p_alias.audio.data - p_12tet.audio.data)))
    assert preview_diff_tuning > 0.1
    assert preview_diff_alias > 0.1
    assert np.allclose(p_alias.audio.data, p_tuning.audio.data, atol=1e-6)

