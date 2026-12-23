"""Tests for co-located Param specs, static Faust extraction, capabilities, and catalog completeness."""

from __future__ import annotations

import json

import dawdreamer as daw
import pytest
from typer.testing import CliRunner

from vibewhl import SFX, Synth, effect_catalog, instrument_catalog
from vibewhl.cli import app as cli_app
from vibewhl.core.catalog import parse_faust_hsliders
from vibewhl.instruments.faust_sfx import SFX_PRESETS
from vibewhl.instruments.faust_synths import SYNTH_PRESETS
from vibewhl.instruments.faust_world import WORLD_SYNTH_PRESETS


def test_catalogs_are_json_serializable_deterministic_and_zero_faust_compile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _forbid_render_engine(*args, **kwargs):
        raise AssertionError(
            "Catalog generation must not invoke dawdreamer.RenderEngine"
        )

    monkeypatch.setattr(daw, "RenderEngine", _forbid_render_engine)

    ic1 = instrument_catalog()
    ic2 = instrument_catalog()
    ec1 = effect_catalog()
    ec2 = effect_catalog()

    assert ic1 == ic2
    assert ec1 == ec2
    # Must round-trip cleanly as JSON.
    assert json.loads(json.dumps(ic1)) == ic1
    assert json.loads(json.dumps(ec1)) == ec1


def test_instrument_catalog_capabilities_world_tags_and_procedural_generators() -> None:
    ic = instrument_catalog()

    built_in_engines = (
        "Synth",
        "SoundFont",
        "SFZInstrument",
        "DrumKit",
        "SampleInstrument",
        "BeatSlicer",
        "WavetableSynth",
        "SFX",
        "Foley",
        "StudioBundle",
    )
    cap_keys = {"cc_events", "pitch_bends", "tuning", "param_automation", "timeline"}
    for engine in built_in_engines:
        assert engine in ic
        caps = ic[engine]["capabilities"]
        assert set(caps) == cap_keys
        assert all(isinstance(v, bool) for v in caps.values())

    assert ic["Synth"]["capabilities"] == {
        "cc_events": True,
        "pitch_bends": True,
        "tuning": True,
        "param_automation": True,
        "timeline": True,
    }
    assert ic["SoundFont"]["capabilities"] == {
        "cc_events": True,
        "pitch_bends": True,
        "tuning": True,
        "param_automation": True,
        "timeline": True,
    }
    assert ic["SFZInstrument"]["capabilities"] == {
        "cc_events": True,
        "pitch_bends": True,
        "tuning": True,
        "param_automation": True,
        "timeline": True,
    }
    assert ic["WavetableSynth"]["capabilities"] == {
        "cc_events": True,
        "pitch_bends": True,
        "tuning": True,
        "param_automation": True,
        "timeline": True,
    }
    assert ic["SFX"]["capabilities"] == {
        "cc_events": False,
        "pitch_bends": False,
        "tuning": False,
        "param_automation": False,
        "timeline": False,
    }

    # World synth tags
    assert "world" in ic["Synth"]["tags"]
    world_results = instrument_catalog("world")
    assert "Synth" in world_results
    preset_tags = ic["Synth"]["preset_tags"]
    assert set(preset_tags) == set(WORLD_SYNTH_PRESETS)
    assert len(preset_tags) == 24
    assert all("world" in tags for tags in preset_tags.values())

    # Procedural percussion/sound generators registered
    for name in ("render_drumsynth", "render_kicker", "render_sfxr", "design_sound"):
        assert name in ic
        assert ic[name]["kind"] == "instrument"
        assert ic[name]["render_parameters"]
        assert ic[name]["description"]
        assert set(ic[name]["capabilities"]) == cap_keys


def test_effect_catalog_descriptions_ranges_no_duplication_and_subsystems() -> None:
    ec = effect_catalog()

    pedalboard_stages = (
        "highpass",
        "lowpass",
        "peak_eq",
        "low_shelf",
        "high_shelf",
        "compressor",
        "chorus",
        "delay",
        "reverb",
        "distortion",
        "gain",
        "pitch_shift",
    )
    for stage in pedalboard_stages:
        assert stage in ec
        assert ec[stage]["description"].strip(), f"{stage} missing description"

    # Zero empty descriptions and zero duplicated render_parameters across the catalog.
    for name, entry in ec.items():
        assert entry["description"].strip(), f"{name} has empty description"
        assert entry["render_parameters"] == [], (
            f"{name} should not duplicate parameters into render_parameters"
        )

    # Omitted public subsystems registered
    for name in (
        "CHANNEL_CHAIN_PRESETS",
        "get_channel_chain",
        "goal_knob",
        "de_harsh_eq",
        "ducked_dark_echo",
        "future_bass_wobble",
        "multiband_sidechain_duck",
        "windowed_fx",
    ):
        assert name in ec, f"{name} missing from effect_catalog()"
        assert ec[name]["parameters"], f"{name} missing parameters"

    assert len(ec["CHANNEL_CHAIN_PRESETS"]["presets"]) == 12
    assert len(ec["goal_knob"]["presets"]) == 9

    # Spot-check verified ranges, units, descriptions, and clean annotations.
    comp = {p["name"]: p for p in ec["compressor"]["parameters"]}
    assert comp["threshold_db"]["unit"] == "dB"
    assert comp["threshold_db"]["range"] == [-60.0, 0.0]
    assert comp["threshold_db"]["annotation"] == "float"
    assert comp["ratio"]["range"] == [1.0, 20.0]
    assert comp["ratio"]["unit"] == "ratio"

    reverb = {p["name"]: p for p in ec["reverb"]["parameters"]}
    assert reverb["room_size"]["range"] == [0.0, 1.0]
    assert reverb["width"]["range"] == [0.0, 1.0]

    pitch = {p["name"]: p for p in ec["pitch_shift"]["parameters"]}
    assert pitch["semitones"]["range"] == [-24.0, 24.0]
    assert pitch["semitones"]["unit"] == "semitones"

    knob = {p["name"]: p for p in ec["goal_knob"]["parameters"]}
    assert knob["amount"]["range"] == [0.0, 1.0]
    assert set(knob["name"]["choices"]) == set(ec["goal_knob"]["presets"])


def test_static_faust_parser_parity_with_dawdreamer_all_presets() -> None:
    ic = instrument_catalog()
    synth_pp = ic["Synth"]["preset_parameters"]
    sfx_pp = ic["SFX"]["preset_parameters"]

    assert set(synth_pp) == set(SYNTH_PRESETS)
    assert set(sfx_pp) == set(SFX_PRESETS)

    synth_non_empty = [p for p, params in synth_pp.items() if params]
    assert len(synth_non_empty) == 74
    assert sum(len(params) for params in synth_pp.values()) == 117
    assert sum(len(params) for params in sfx_pp.values()) == 18

    for preset in sorted(SYNTH_PRESETS):
        compiled = Synth(preset).parameter_specs()
        static = synth_pp[preset]
        assert set(static) == set(compiled), f"Synth preset '{preset}' keys mismatch"
        for param_name, spec in static.items():
            for field in ("default", "min", "max", "step"):
                assert spec[field] == pytest.approx(
                    compiled[param_name][field], rel=1e-5, abs=1e-5
                )

    for preset in sorted(SFX_PRESETS):
        compiled = SFX.parameter_specs(preset)
        static = sfx_pp[preset]
        assert set(static) == set(compiled), f"SFX preset '{preset}' keys mismatch"
        for param_name, spec in static.items():
            for field in ("default", "min", "max", "step"):
                assert spec[field] == pytest.approx(
                    compiled[param_name][field], rel=1e-5, abs=1e-5
                )


def test_synth_and_sfx_parameter_specs_custom_dsp_and_backward_compat() -> None:
    custom_synth_dsp = """
    declare name "custom_test";
    import("stdfaust.lib");
    freq = hslider("freq", 440.0, 20.0, 20000.0, 0.01);
    gain = hslider("gain", 0.5, 0.0, 1.0, 0.01);
    gate = button("gate");
    // hslider("commented_out", 1.0, 0.0, 2.0, 0.1);
    bright = hslider("bright", 0.4, 0.0, 1.0, 0.02);
    process = os.osc(freq) * gain * gate * bright <: _, _;
    effect = _, _;
    """
    parsed = parse_faust_hsliders(custom_synth_dsp, exclude={"freq", "gain", "gate"})
    assert list(parsed) == ["bright"]
    assert parsed["bright"] == {"default": 0.4, "min": 0.0, "max": 1.0, "step": 0.02}

    synth = Synth(dsp_code=custom_synth_dsp)
    specs = synth.parameter_specs()
    assert set(specs) == {"bright"}
    assert specs["bright"]["default"] == pytest.approx(0.4, abs=1e-5)
    assert specs["bright"]["min"] == pytest.approx(0.0, abs=1e-5)
    assert specs["bright"]["max"] == pytest.approx(1.0, abs=1e-5)
    assert specs["bright"]["step"] == pytest.approx(0.02, abs=1e-5)

    defaults = synth.parameter_defaults()
    assert defaults == {"bright": specs["bright"]["default"]}
    assert synth.parameter_names == ["bright"]

    custom_sfx_dsp = """
    declare name "custom_sfx";
    import("stdfaust.lib");
    dur = hslider("duration", 1.5, 0.1, 10.0, 0.1);
    pitch = hslider("pitch", 300.0, 50.0, 2000.0, 5.0);
    process = os.osc(pitch) * (ba.time < dur * ma.SR) <: _, _;
    """
    sfx_specs = SFX.parameter_specs(dsp_code=custom_sfx_dsp)
    assert set(sfx_specs) == {"duration", "pitch"}
    assert sfx_specs["pitch"]["default"] == pytest.approx(300.0, abs=1e-4)
    assert sfx_specs["pitch"]["min"] == pytest.approx(50.0, abs=1e-4)
    assert sfx_specs["pitch"]["max"] == pytest.approx(2000.0, abs=1e-4)
    assert sfx_specs["pitch"]["step"] == pytest.approx(5.0, abs=1e-4)


def test_cli_catalog_command_works() -> None:
    runner = CliRunner()
    res = runner.invoke(cli_app, ["catalog"])
    assert res.exit_code == 0
    assert "Instruments (" in res.output
    assert "Effects (" in res.output
    assert "render_kicker" in res.output
    assert "goal_knob" in res.output

    res_world = runner.invoke(cli_app, ["catalog", "world"])
    assert res_world.exit_code == 0
    assert "Synth" in res_world.output
