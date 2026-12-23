"""Tests for co-located Param specs, static Faust extraction, capabilities, and catalog completeness."""

from __future__ import annotations

import json

import dawdreamer as daw
import pytest
from typer.testing import CliRunner

from vibewhl import SFX, Synth, effect_catalog, instrument_catalog
from vibewhl.cli import app as cli_app
from vibewhl.core import export_catalog, midi_fx_catalog
from vibewhl.core.catalog import parse_faust_hsliders
from vibewhl.core.dither import DitherMode
from vibewhl.core.export import ExportFormat
from vibewhl.core.midi_fx import ArpMode, QuantizeDirection
from vibewhl.instruments.faust_sfx import SFX_PRESETS
from vibewhl.instruments.faust_synths import SYNTH_PRESETS
from vibewhl.instruments.faust_world import WORLD_SYNTH_PRESETS
from vibewhl.theory.harmony import CHORD_INTERVALS


def test_catalogs_are_json_serializable_deterministic_and_zero_faust_compile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _forbid_render_engine(*args, **kwargs):
        raise AssertionError("Catalog generation must not invoke dawdreamer.RenderEngine")

    monkeypatch.setattr(daw, "RenderEngine", _forbid_render_engine)

    ic1 = instrument_catalog()
    ic2 = instrument_catalog()
    ec1 = effect_catalog()
    ec2 = effect_catalog()
    mc1 = midi_fx_catalog()
    mc2 = midi_fx_catalog()
    xc1 = export_catalog()
    xc2 = export_catalog()

    assert ic1 == ic2
    assert ec1 == ec2
    assert mc1 == mc2
    assert xc1 == xc2
    # Must round-trip cleanly as JSON.
    assert json.loads(json.dumps(ic1)) == ic1
    assert json.loads(json.dumps(ec1)) == ec1
    assert json.loads(json.dumps(mc1)) == mc1
    assert json.loads(json.dumps(xc1)) == xc1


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
        assert entry["render_parameters"] == [], f"{name} should not duplicate parameters into render_parameters"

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
                assert spec[field] == pytest.approx(compiled[param_name][field], rel=1e-5, abs=1e-5)

    for preset in sorted(SFX_PRESETS):
        compiled = SFX.parameter_specs(preset)
        static = sfx_pp[preset]
        assert set(static) == set(compiled), f"SFX preset '{preset}' keys mismatch"
        for param_name, spec in static.items():
            for field in ("default", "min", "max", "step"):
                assert spec[field] == pytest.approx(compiled[param_name][field], rel=1e-5, abs=1e-5)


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


def test_midi_fx_catalog_builders_aliases_presets_and_param_bounds() -> None:
    mc = midi_fx_catalog()
    expected_aliases = {
        "arpeggiator": ["arp"],
        "chord_generator": ["chord"],
        "scale_quantizer": ["scale"],
        "velocity_processor": ["velocity"],
        "note_length": [],
        "random_probability": ["probability"],
        "humanizer": ["humanize"],
        "note_chop": ["chop"],
        "note_flam": ["flam"],
    }
    assert set(mc) == set(expected_aliases)
    for name, aliases in expected_aliases.items():
        entry = mc[name]
        assert entry["kind"] == "midi_fx_stage"
        assert entry["aliases"] == aliases
        assert entry["description"].strip()
        assert entry["parameters"]

    # ArpMode (6 values), QuantizeDirection (3 values), CHORD_INTERVALS (67 keys)
    from typing import get_args

    arp_modes = list(get_args(ArpMode))
    assert len(arp_modes) == 6
    assert mc["arpeggiator"]["presets"] == arp_modes
    arp_params = {p["name"]: p for p in mc["arpeggiator"]["parameters"]}
    assert arp_params["mode"]["choices"] == arp_modes
    assert arp_params["rate_beats"]["range"] == [1e-4, None]
    assert arp_params["rate_beats"]["unit"] == "beats"
    assert arp_params["octaves"]["range"] == [1, None]
    assert arp_params["gate"]["range"] == [0.05, 1.0]
    assert arp_params["gate"]["unit"] == "ratio"

    q_dirs = list(get_args(QuantizeDirection))
    assert len(q_dirs) == 3
    assert mc["scale_quantizer"]["presets"] == q_dirs
    sq_params = {p["name"]: p for p in mc["scale_quantizer"]["parameters"]}
    assert sq_params["direction"]["choices"] == q_dirs

    assert len(CHORD_INTERVALS) == 67
    assert mc["chord_generator"]["presets"] == sorted(CHORD_INTERVALS)
    cg_params = {p["name"]: p for p in mc["chord_generator"]["parameters"]}
    assert cg_params["quality"]["choices"] == sorted(CHORD_INTERVALS)
    assert cg_params["velocity_scale"]["range"] == [0.0, None]
    assert cg_params["strum_beats"]["range"] == [0.0, None]

    # Unbounded parameters must emit None for range; clamped parameters emit verified bounds.
    vp_params = {p["name"]: p for p in mc["velocity_processor"]["parameters"]}
    assert vp_params["scale"]["range"] is None
    assert vp_params["offset"]["range"] is None
    assert vp_params["min_velocity"]["range"] == [1, 127]
    assert vp_params["max_velocity"]["range"] == [1, 127]
    assert vp_params["curve"]["range"] == [0.05, None]
    assert vp_params["fixed"]["range"] == [1, 127]

    nl_params = {p["name"]: p for p in mc["note_length"]["parameters"]}
    assert nl_params["scale"]["range"] is None
    assert nl_params["add_beats"]["range"] is None
    assert nl_params["fixed_beats"]["range"] == [0.0, None]

    rp_params = {p["name"]: p for p in mc["random_probability"]["parameters"]}
    assert rp_params["probability"]["range"] == [0.0, 1.0]
    assert rp_params["velocity_jitter"]["range"] == [0, None]

    hum_params = {p["name"]: p for p in mc["humanizer"]["parameters"]}
    assert hum_params["timing_beats"]["range"] == [0.0, None]
    assert hum_params["velocity_range"]["range"] == [0, None]

    chop_params = {p["name"]: p for p in mc["note_chop"]["parameters"]}
    assert chop_params["step_beats"]["range"] == [1e-4, None]
    assert chop_params["gate"]["range"] == [0.1, 1.0]

    flam_params = {p["name"]: p for p in mc["note_flam"]["parameters"]}
    assert flam_params["offset_beats"]["range"] == [0.005, None]
    assert flam_params["grace_velocity_scale"]["range"] == [0.1, 1.0]

    # Query filtering works by alias and substring
    assert "arpeggiator" in midi_fx_catalog("arp")
    assert "note_flam" in midi_fx_catalog("flam")


def test_effect_catalog_racks_mastering_helpers_and_param_bounds() -> None:
    ec = effect_catalog()

    # Standalone routing racks
    for rack_name in ("FrequencySplitFX", "MidSideFX"):
        assert rack_name in ec
        assert ec[rack_name]["kind"] == "standalone"
        assert ec[rack_name]["category"] == "routing"
        assert ec[rack_name]["description"].strip()
        assert ec[rack_name]["parameters"]

    # Verified Param bounds & units on both FXChain stages and standalone rack containers
    for key in ("frequency_split", "FrequencySplitFX"):
        fs_params = {p["name"]: p for p in ec[key]["parameters"]}
        assert fs_params["crossovers"]["range"] == [20.0, 20000.0]
        assert fs_params["crossovers"]["unit"] == "Hz"
        assert fs_params["width_oct"]["range"] == [0.0, None]
        assert fs_params["width_oct"]["unit"] == "octaves"
        assert fs_params["mix"]["range"] == [0.0, 1.0]
        assert fs_params["mix"]["unit"] == "ratio"

    for key in ("mid_side", "MidSideFX"):
        ms_params = {p["name"]: p for p in ec[key]["parameters"]}
        assert ms_params["mid_gain_db"]["unit"] == "dB"
        assert ms_params["mid_gain_db"]["range"] is None
        assert ms_params["side_gain_db"]["unit"] == "dB"
        assert ms_params["side_gain_db"]["range"] is None
        assert ms_params["mix"]["range"] == [0.0, 1.0]
        assert ms_params["mix"]["unit"] == "ratio"

    # All 7 modular mastering helpers
    mastering_helpers = (
        "build_master_chain",
        "build_master_look_chain",
        "apply_3band_mbc",
        "apply_soft_clipper",
        "apply_tape_warmth",
        "apply_ultrasonic_lowpass",
        "measure_true_peak_dbtp",
    )
    master_filtered = effect_catalog("master")
    for helper in mastering_helpers:
        assert helper in ec, f"{helper} missing from effect_catalog()"
        assert helper in master_filtered, f"{helper} missing from effect_catalog('master')"
        assert ec[helper]["kind"] == "standalone"
        assert ec[helper]["category"] == "mastering"
        assert ec[helper]["description"].strip()
        assert ec[helper]["parameters"]


def test_export_catalog_formats_dither_metadata_and_functions() -> None:
    from typing import get_args

    xc = export_catalog()
    expected_entries = {
        "ExportFormat",
        "ExportConfig",
        "ExportMetadata",
        "export_buffer",
        "read_audio_metadata",
        "DitherMode",
        "apply_dither",
        "dither_for_subtype",
    }
    assert set(xc) == expected_entries
    for name, entry in xc.items():
        assert entry["description"].strip(), f"{name} has empty description"

    all_formats = [fmt.value for fmt in ExportFormat]
    assert all_formats == ["wav", "flac", "mp3", "ogg", "aiff", "m4a"]
    assert xc["ExportFormat"]["presets"] == all_formats
    formats_meta = xc["ExportFormat"]["formats"]
    assert set(formats_meta) == set(all_formats)
    assert formats_meta["wav"]["lossless"] is True
    assert formats_meta["wav"]["lossy"] is False
    assert formats_meta["wav"]["supported_pcm_subtypes"] == ["PCM_16", "PCM_24", "FLOAT"]
    assert formats_meta["flac"]["supported_pcm_subtypes"] == ["PCM_16", "PCM_24"]
    assert formats_meta["mp3"]["lossy"] is True
    assert formats_meta["mp3"]["lossless"] is False
    assert formats_meta["mp3"]["valid_sample_rates"] == [8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000]
    assert formats_meta["mp3"]["supported_pcm_subtypes"] == []
    assert formats_meta["aiff"]["extensions"] == [".aif", ".aiff"]

    assert xc["ExportMetadata"]["allowed_keys"] == ["album", "artist", "bpm", "comment", "title"]
    assert xc["ExportConfig"]["parameters"]
    assert xc["export_buffer"]["parameters"]
    assert xc["read_audio_metadata"]["parameters"]

    dither_modes = list(get_args(DitherMode))
    assert dither_modes == ["none", "auto", "tpdf", "noise_shaped"]
    assert xc["DitherMode"]["presets"] == dither_modes
    assert xc["DitherMode"]["supported_pcm_subtypes"]["PCM_16"] == 16
    assert xc["DitherMode"]["supported_pcm_subtypes"]["PCM_24"] == 24
    apply_dither_params = {p["name"]: p for p in xc["apply_dither"]["parameters"]}
    assert apply_dither_params["mode"]["choices"] == dither_modes
    dither_sub_params = {p["name"]: p for p in xc["dither_for_subtype"]["parameters"]}
    assert dither_sub_params["mode"]["choices"] == dither_modes

    # Query filtering
    assert "DitherMode" in export_catalog("dither")
    assert "ExportFormat" in export_catalog("flac")


def test_cli_catalog_midi_fx_and_export_kinds() -> None:
    runner = CliRunner()

    # Full JSON includes all four top-level keys
    res_all_json = runner.invoke(cli_app, ["catalog", "--json"])
    assert res_all_json.exit_code == 0, res_all_json.output
    data_all = json.loads(res_all_json.output)
    assert set(data_all) == {"instruments", "effects", "midi_fx", "export"}
    assert data_all["midi_fx"] == json.loads(json.dumps(midi_fx_catalog()))
    assert data_all["export"] == json.loads(json.dumps(export_catalog()))

    # --kind midi_fx in JSON and text modes
    res_mfx_json = runner.invoke(cli_app, ["catalog", "--kind", "midi_fx", "--json"])
    assert res_mfx_json.exit_code == 0, res_mfx_json.output
    data_mfx = json.loads(res_mfx_json.output)
    assert data_mfx["instruments"] == {}
    assert data_mfx["effects"] == {}
    assert data_mfx["export"] == {}
    assert set(data_mfx["midi_fx"]) == set(midi_fx_catalog())

    res_mfx_text = runner.invoke(cli_app, ["catalog", "--kind", "midi_fx"])
    assert res_mfx_text.exit_code == 0, res_mfx_text.output
    assert "MIDI FX (9):" in res_mfx_text.output
    assert "arpeggiator" in res_mfx_text.output
    assert "Instruments (" not in res_mfx_text.output
    assert "Effects (" not in res_mfx_text.output
    assert "Export (" not in res_mfx_text.output

    # --kind export in JSON and text modes
    res_exp_json = runner.invoke(cli_app, ["catalog", "--kind", "export", "--json"])
    assert res_exp_json.exit_code == 0, res_exp_json.output
    data_exp = json.loads(res_exp_json.output)
    assert data_exp["instruments"] == {}
    assert data_exp["effects"] == {}
    assert data_exp["midi_fx"] == {}
    assert set(data_exp["export"]) == set(export_catalog())

    res_exp_text = runner.invoke(cli_app, ["catalog", "--kind", "export", "--full"])
    assert res_exp_text.exit_code == 0, res_exp_text.output
    assert "Export (8):" in res_exp_text.output
    assert "ExportFormat" in res_exp_text.output
    assert "DitherMode" in res_exp_text.output
    assert "Instruments (" not in res_exp_text.output
    assert "Effects (" not in res_exp_text.output
    assert "MIDI FX (" not in res_exp_text.output
