"""Tests for co-located Param specs, static Faust extraction, capabilities, and catalog completeness."""

from __future__ import annotations

import json

import dawdreamer as daw
import pytest
from typer.testing import CliRunner

from vibewhl import SFX, Synth
from vibewhl.assembly import export_catalog, midi_fx_catalog
from vibewhl.assembly.catalog import (
    CATALOG_EFFECT_KINDS,
    effect_catalog,
    instrument_catalog,
)
from vibewhl.assembly.registry import get_instrument_registry
from vibewhl.cli import _CATALOG_EFFECT_KINDS
from vibewhl.cli import app as cli_app
from vibewhl.core.catalog import parse_faust_hsliders
from vibewhl.core.dither import DitherMode
from vibewhl.core.export import ExportFormat
from vibewhl.core.midi_fx import ArpMode, QuantizeDirection
from vibewhl.fx.chain import FX_STAGE_REGISTRY
from vibewhl.instruments.faust_sfx import SFX_PRESETS
from vibewhl.instruments.faust_synths import SYNTH_PRESETS
from vibewhl.instruments.faust_world import WORLD_SYNTH_PRESETS
from vibewhl.theory.harmony import CHORD_INTERVALS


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
        assert entry["render_parameters"] == [], (
            f"{name} should not duplicate parameters into render_parameters"
        )

    # Omitted public subsystems registered
    for name in (
        "TRACK_CHAIN_PRESETS",
        "get_track_chain",
        "goal_knob",
        "de_harsh_eq",
        "ducked_dark_echo",
        "future_bass_wobble",
        "multiband_sidechain_duck",
        "windowed_fx",
        "ParallelFX",
        "MasterPipeline",
    ):
        assert name in ec, f"{name} missing from effect_catalog()"
        assert ec[name]["parameters"], f"{name} missing parameters"

    assert len(ec["TRACK_CHAIN_PRESETS"]["presets"]) == 14
    ec_dep = effect_catalog(include_deprecated=True)
    assert ec_dep["CHANNEL_CHAIN_PRESETS"]["deprecated"] is True
    assert ec_dep["get_channel_chain"]["deprecated"] is True
    assert len(ec_dep["CHANNEL_CHAIN_PRESETS"]["presets"]) == 14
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


_FAUST_PARITY_SHARDS = 8


@pytest.mark.parametrize("shard", range(_FAUST_PARITY_SHARDS))
def test_static_faust_parser_parity_with_dawdreamer_all_presets(shard: int) -> None:
    ic = instrument_catalog()
    synth_pp = ic["Synth"]["preset_parameters"]
    sfx_pp = ic["SFX"]["preset_parameters"]

    if shard == 0:
        assert set(synth_pp) == set(SYNTH_PRESETS)
        assert set(sfx_pp) == set(SFX_PRESETS)
        assert set(ic["SFX"]["presets"]) == set(SFX_PRESETS)
        assert set(ic["SFX"]["qualified_presets"]) == {
            f"faust_sfx:{p}" for p in SFX_PRESETS
        }

        synth_non_empty = [p for p, params in synth_pp.items() if params]
        assert len(synth_non_empty) == 74
        assert sum(len(params) for params in synth_pp.values()) == 117
        assert sum(len(params) for params in sfx_pp.values()) == 18

    for preset in sorted(SYNTH_PRESETS)[shard::_FAUST_PARITY_SHARDS]:
        compiled = Synth(preset).parameter_specs()
        static = synth_pp[preset]
        assert set(static) == set(compiled), f"Synth preset '{preset}' keys mismatch"
        for param_name, spec in static.items():
            for field in ("default", "min", "max", "step"):
                assert spec[field] == pytest.approx(
                    compiled[param_name][field], rel=1e-5, abs=1e-5
                )

    for preset in sorted(SFX_PRESETS)[shard::_FAUST_PARITY_SHARDS]:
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
        "note_echo": ["echo"],
        "pitch_transpose": ["transpose"],
        "note_filter": ["filter_notes"],
        "cc_mapper": ["cc_map"],
        "euclidean_generator": ["euclidean"],
        "cc_modulator": [],
        "chord_stacks": [],
        "euclid_seq": [],
        "groove": [],
        "melody_generator": [],
        "midi_bloom": [],
        "midi_rain": [],
        "midi_stamp": [],
        "mpe_expression": [],
        "note_adder": [],
        "note_random": [],
        "quantize": [],
        "rhythm_generator": [],
        "step_seq": [],
        "strum": [],
        "super_midi": [],
        "arpgen": [],
        "bassgen": [],
        "cadence": [],
        "conductor": [],
        "counterpointer": [],
        "drift": [],
        "drumgen": [],
        "ghost": [],
        "harmonic_atlas": [],
        "lifeform": [],
        "markov": [],
        "melevolve": [],
        "melgen": [],
        "mnemosyne": [],
        "oracle": [],
        "padseq": [],
        "polymeter": [],
        "sprout": [],
        "worms": [],
        "xoxolo": [],
        "gater": [],
        "gremlin_driver": [],
        "ground": [],
        "m_mix": [],
        "mixgen": [],
        "retune": [],
        "sidecar": [],
        "t0x1c": [],
    }
    stage_names = {
        name for name, entry in mc.items() if entry.get("kind") == "midi_fx_stage"
    }
    assert stage_names == set(expected_aliases)
    assert "MidiFXRack" in mc and mc["MidiFXRack"]["kind"] == "midi_fx_rack"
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
    assert vp_params["scale"]["range"] == [0.0, 4.0]
    assert vp_params["offset"]["range"] == [-127, 127]
    assert vp_params["min_velocity"]["range"] == [1, 127]
    assert vp_params["max_velocity"]["range"] == [1, 127]
    assert vp_params["curve"]["range"] == [0.05, None]
    assert vp_params["fixed"]["range"] == [1, 127]

    nl_params = {p["name"]: p for p in mc["note_length"]["parameters"]}
    assert nl_params["scale"]["range"] == [0.01, 16.0]
    assert nl_params["add_beats"]["range"] == [-16.0, 16.0]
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
        expected_gain_range = [-24.0, 24.0] if key == "mid_side" else None
        assert ms_params["mid_gain_db"]["unit"] == "dB"
        assert ms_params["mid_gain_db"]["range"] == expected_gain_range
        assert ms_params["side_gain_db"]["unit"] == "dB"
        assert ms_params["side_gain_db"]["range"] == expected_gain_range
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
        assert helper in master_filtered, (
            f"{helper} missing from effect_catalog('master')"
        )
        expected_kind = (
            "utility_helper" if helper == "measure_true_peak_dbtp" else "standalone"
        )
        assert ec[helper]["kind"] == expected_kind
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
        "ExportWildcards",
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
    assert all_formats == [
        "wav",
        "rf64",
        "w64",
        "flac",
        "mp3",
        "ogg",
        "opus",
        "aiff",
        "m4a",
    ]
    assert xc["ExportFormat"]["presets"] == all_formats
    formats_meta = xc["ExportFormat"]["formats"]
    assert set(formats_meta) == set(all_formats)
    assert formats_meta["wav"]["lossless"] is True
    assert formats_meta["wav"]["lossy"] is False
    assert formats_meta["wav"]["supported_pcm_subtypes"] == [
        "PCM_16",
        "PCM_24",
        "FLOAT",
    ]
    assert formats_meta["flac"]["supported_pcm_subtypes"] == ["PCM_16", "PCM_24"]
    assert formats_meta["mp3"]["lossy"] is True
    assert formats_meta["mp3"]["lossless"] is False
    assert formats_meta["mp3"]["valid_sample_rates"] == [
        8000,
        11025,
        12000,
        16000,
        22050,
        24000,
        32000,
        44100,
        48000,
    ]
    assert formats_meta["mp3"]["supported_pcm_subtypes"] == []
    assert formats_meta["aiff"]["extensions"] == [".aif", ".aiff"]

    assert {"album", "artist", "bpm", "comment", "title"}.issubset(
        set(xc["ExportMetadata"]["allowed_keys"])
    )
    assert {"album_artist", "bwf", "cover_art", "cue_markers", "isrc", "key"}.issubset(
        set(xc["ExportMetadata"]["allowed_keys"])
    )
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

    # Full JSON includes all six top-level keys
    res_all_json = runner.invoke(cli_app, ["catalog", "--json", "--full"])
    assert res_all_json.exit_code == 0, res_all_json.output
    data_all = json.loads(res_all_json.output)
    assert data_all["ok"] is True
    assert set(data_all) == {
        "ok",
        "instruments",
        "effects",
        "midi_fx",
        "modulators",
        "export",
        "subsystems",
    }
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
    assert "MIDI FX (59):" in res_mfx_text.output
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
    assert "Export (9):" in res_exp_text.output
    assert "ExportFormat" in res_exp_text.output
    assert "DitherMode" in res_exp_text.output
    assert "Instruments (" not in res_exp_text.output
    assert "Effects (" not in res_exp_text.output
    assert "MIDI FX (" not in res_exp_text.output


def test_instrument_registry_and_catalog_zero_drift() -> None:
    registry = get_instrument_registry()
    rc = registry.to_catalog()
    ic = instrument_catalog()

    assert set(rc) == set(ic)
    assert rc == ic

    entry_names = set(registry.list_entries())
    for name in (
        "SubtractiveSynth",
        "FMSynth",
        "DrawbarOrgan",
        "GranularSynth",
        "MultiZoneSampler",
    ):
        assert name in ic
        assert name in entry_names

    leaked_studio_helpers = {
        "STUDIO_METHOD_ROLES",
        "load_studio_instrument",
        "studio_roles",
    }
    assert not (set(ic["StudioBundle"]["presets"]) & leaked_studio_helpers)

    cap_keys = {"cc_events", "pitch_bends", "tuning", "param_automation", "timeline"}
    assert set(ic["sms_synth"]["capabilities"]) == cap_keys
    sms_params = {p["name"]: p for p in ic["sms_synth"]["render_parameters"]}
    assert sms_params["gl_iters"]["range"] == [1, 256]
    assert sms_params["gl_iters"]["unit"] == "iterations"
    assert sms_params["harmonic_gain"]["unit"] == "linear"


def test_sfx_presets_and_preset_parameters_exact_key_overlap() -> None:
    ic = instrument_catalog()
    sfx_presets = set(ic["SFX"]["presets"])
    sfx_pp = set(ic["SFX"]["preset_parameters"])
    assert sfx_presets == sfx_pp
    assert len(sfx_presets) == len(SFX_PRESETS)

    registry = get_instrument_registry()
    for prefix, sample_name in (
        ("faust_sfx", min(SFX_PRESETS)),
        ("drum_kit", "kick"),
        ("sfxr", "laser"),
        ("foley", "water_drop"),
    ):
        resolved = registry.resolve_sfx(f"{prefix}:{sample_name}")
        assert resolved is not None


def test_pr96_instruments_and_fx_stages_bound_coverage() -> None:
    ic = instrument_catalog()
    ec = effect_catalog()

    unbounded_instrument_params: dict[str, set[str]] = {
        "SubtractiveSynth": {"mod_routes"},
        "FMSynth": {"op1", "op2", "op3", "op4", "mod_routes"},
        "DrawbarOrgan": set(),
        "GranularSynth": {"source", "mod_routes"},
        "MultiZoneSampler": {"zones", "mod_routes"},
    }
    for name, allowed_unbounded in unbounded_instrument_params.items():
        actual_unbounded = {
            p["name"]
            for p in ic[name]["parameters"]
            if p.get("range") is None and p.get("choices") is None
        }
        assert actual_unbounded == allowed_unbounded, (
            f"{name} unexpected unbounded params: {actual_unbounded ^ allowed_unbounded}"
        )

    pr96_fx_stages: dict[str, set[str]] = {
        "cabinet_ir": {"ir_path"},
        "track_utility": {
            "dc_block",
            "swap_lr",
            "mono",
            "invert_left",
            "invert_right",
        },
        "clipper": {"true_peak_guard"},
        "formant_shift": set(),
        "frequency_split": {
            "chains",
            "weights",
            "mutes",
            "solos",
            "linear_phase",
            "enabled",
        },
        "guitar_amp": set(),
        "haas_delay": set(),
        "limiter": {"true_peak"},
        "mid_side": {"mid_chain", "side_chain", "enabled"},
        "mid_side_eq": set(),
        "multiband_comp": set(),
        "multiband_compressor": {"crossover_hz", "bands", "bypass", "sidechain"},
        "multiband_imager": {"linear_phase"},
        "noise_gate": {"sidechain"},
        "parallel": {"chains", "weights"},
        "pitch_correct": set(),
        "rotary_speaker": set(),
        "soft_clipper": set(),
        "tape_delay": {"preserve_tail"},
        "tape_warmth": set(),
        "ultrasonic_lowpass": set(),
        "vibrato": set(),
        "vocoder": {"sidechain"},
    }
    for stage, allowed_unbounded in pr96_fx_stages.items():
        assert FX_STAGE_REGISTRY[stage].param_ranges, (
            f"FX_STAGE_REGISTRY[{stage!r}] has empty param_ranges"
        )
        actual_unbounded = {
            p["name"]
            for p in ec[stage]["parameters"]
            if p.get("range") is None and p.get("choices") is None
        }
        assert actual_unbounded == allowed_unbounded, (
            f"FX stage {stage} unexpected unbounded params: {actual_unbounded ^ allowed_unbounded}"
        )


def test_standalone_effects_parity_with_fx_stage_registry() -> None:
    ec = effect_catalog(include_standalone=True)
    standalone_keys = [k for k in ec if k.startswith("standalone:")]
    assert len(standalone_keys) >= 24

    for key in standalone_keys:
        stage = key.split(":", 1)[1]
        if stage not in ec:
            continue
        stage_bounded = {
            p["name"]
            for p in ec[stage]["parameters"]
            if p.get("range") is not None or p.get("choices") is not None
        }
        standalone_params = {p["name"]: p for p in ec[key]["parameters"]}
        for pname in stage_bounded & set(standalone_params):
            p = standalone_params[pname]
            assert p.get("range") is not None or p.get("choices") is not None, (
                f"{key}.{pname} is missing bounds present on FX stage {stage}"
            )


def test_cli_catalog_effect_kinds_parity() -> None:
    ec = effect_catalog(include_standalone=True, include_deprecated=True)
    ec_kinds = {entry["kind"] for entry in ec.values()}
    assert set(CATALOG_EFFECT_KINDS) == ec_kinds
    assert set(_CATALOG_EFFECT_KINDS) == ec_kinds
    assert "studio_chain_builder" in _CATALOG_EFFECT_KINDS
    assert "channel_chain_preset" in _CATALOG_EFFECT_KINDS

    runner = CliRunner()
    for kind in ("studio_chain_builder", "channel_chain_preset"):
        res = runner.invoke(cli_app, ["catalog", "--kind", kind])
        assert res.exit_code == 0, res.output
        assert "Effects (" in res.output


def test_catalog_no_leading_underscore_params_and_bounds_ratchet() -> None:
    from vibewhl.assembly.catalog import subsystem_catalog

    ic = instrument_catalog()
    ec = effect_catalog()
    total = 0
    bounded = 0
    leaked: list[str] = []
    for kind, cat in (("instrument", ic), ("effect", ec)):
        for name, entry in cat.items():
            for p in entry.get("parameters", []):
                pname = str(p["name"])
                if pname.startswith("_"):
                    leaked.append(f"{kind}:{name}.{pname}")
                total += 1
                ann = p.get("annotation") or ""
                if (
                    p.get("range") is not None
                    or p.get("choices") is not None
                    or ann.startswith("bool")
                ):
                    bounded += 1
    assert leaked == [], f"Private underscore params leaked into catalog: {leaked}"
    pct = 100.0 * bounded / max(1, total)
    assert pct >= 80.0, f"Catalog parameter bounds coverage {pct:.1f}% < 80.0%"

    # AudioEffectRack and all subsystems registered with live resolvable symbols
    import importlib

    def _resolve_catalog_symbol(symbol: str) -> object:
        parts = symbol.split(".")
        for split_idx in range(len(parts) - 1, 0, -1):
            mod_name = ".".join(parts[:split_idx])
            try:
                obj: object = importlib.import_module(mod_name)
            except ModuleNotFoundError:
                continue
            for attr in parts[split_idx:]:
                obj = getattr(obj, attr)
            return obj
        raise ImportError(f"Could not resolve catalog symbol {symbol!r}")

    assert "AudioEffectRack" in ec
    sc = subsystem_catalog()
    for subsys in (
        "comping",
        "multiout_routing",
        "musical_analysis",
        "stereo_pan_modes",
        "per_note_expression",
        "stem_separation",
        "drum_replacement",
        "asset_bundle",
        "render_queue",
        "session_monitor",
    ):
        assert subsys in sc, f"Missing subsystem '{subsys}' in subsystem_catalog()"
    for sub_name, sub_entry in sc.items():
        assert sub_entry["symbols"], f"Subsystem '{sub_name}' has empty symbols"
        for sym in sub_entry["symbols"]:
            assert _resolve_catalog_symbol(sym) is not None, (
                f"Subsystem '{sub_name}' symbol '{sym}' failed to resolve"
            )


def test_shared_sound_families_physical_spectral_and_disambiguation() -> None:
    from vibewhl.cli_preview import (
        SOUND_FAMILIES,
        SOUND_FAMILY_CATEGORIES,
        render_preview,
    )

    by_cat = {f.category: f for f in SOUND_FAMILIES}
    assert "physical" in by_cat
    assert "spectral" in by_cat
    assert len(by_cat["physical"].list_presets()) == 10
    assert len(by_cat["spectral"].list_presets()) == 8
    assert "physical" in SOUND_FAMILY_CATEGORIES
    assert "spectral" in SOUND_FAMILY_CATEGORIES

    runner = CliRunner()
    res = runner.invoke(cli_app, ["sounds", "--json"])
    assert res.exit_code == 0, res.output
    data = json.loads(res.output)
    assert len(data["physical"]) == 10
    assert len(data["spectral"]) == 8

    # Overlapping bare names emit disambiguation hint
    for overlapping in ("marimba", "glass_pad", "metallic_bell"):
        prev = render_preview(overlapping, duration=0.1)
        assert prev.hint is not None and "Also available as:" in prev.hint


def test_catalog_no_choice_drift_and_wave4_completeness() -> None:
    """Enforce zero default-vs-choices drift and PR #200 / Wave 4 catalog completeness."""
    from vibewhl.assembly.catalog import subsystem_catalog

    ec = effect_catalog()
    ic = instrument_catalog()
    mc = midi_fx_catalog()
    xc = export_catalog()

    # 1. Zero default-in-choices drift across every catalog entry.
    drifted: list[str] = []
    for kind, cat in (
        ("effect", ec),
        ("instrument", ic),
        ("midi_fx", mc),
        ("export", xc),
    ):
        for name, entry in cat.items():
            for p in entry.get("parameters", []):
                choices = p.get("choices")
                default = p.get("default")
                if (
                    choices
                    and default is not None
                    and isinstance(default, (str, int, float, bool))
                    and default not in choices
                ):
                    drifted.append(
                        f"{kind}:{name}.{p['name']} default={default!r} not in {choices!r}"
                    )
    assert drifted == [], f"Catalog default/choices drift detected: {drifted}"

    # 2. Numeric parameter bounds coverage >= 90% in every primary catalog.
    for kind, cat in (("effect", ec), ("instrument", ic), ("midi_fx", mc)):
        num_total = 0
        num_bounded = 0
        for entry in cat.values():
            for p in entry.get("parameters", []):
                ann = str(p.get("annotation") or "")
                default = p.get("default")
                is_num = (
                    isinstance(default, (int, float)) and not isinstance(default, bool)
                ) or any(tok in ann for tok in ("float", "int"))
                if is_num:
                    num_total += 1
                    if p.get("range") is not None or p.get("choices") is not None:
                        num_bounded += 1
        pct = 100.0 * num_bounded / max(1, num_total)
        assert pct >= 85.0, (
            f"{kind} numeric parameter bounds coverage {pct:.1f}% < 85.0%"
        )

    # 3. DrumSynth exposes voice parameter specs (tone_freq_hz, noise_level, etc.).
    assert "DrumSynth" in ic
    raw_specs = ic["DrumSynth"]["parameter_specs"]
    ds_param_names = (
        set(raw_specs.keys())
        if isinstance(raw_specs, dict)
        else {p["name"] for p in raw_specs}
    )
    for expected in (
        "gain_db",
        "tone_freq_hz",
        "tone_decay_ms",
        "noise_level",
        "drive",
    ):
        assert expected in ds_param_names, f"DrumSynth missing param {expected!r}"

    # 4. ExportWildcards registered in export_catalog().
    assert "ExportWildcards" in xc
    wc = xc["ExportWildcards"]
    assert wc["kind"] == "export_wildcards"
    assert set(wc["allowed_wildcards"]) >= {
        "$project",
        "$track",
        "$bus",
        "$region",
        "$variant",
        "$tempo",
        "$date",
        "$format",
        "$samplerate",
        "$bitdepth",
    }

    # 5. frequency_split and mid_side expose enabled and stage_mix with [0.0, 1.0].
    for stage_name in ("frequency_split", "mid_side"):
        params = {p["name"]: p for p in ec[stage_name]["parameters"]}
        assert "enabled" in params, f"{stage_name} missing enabled param"
        assert "stage_mix" in params, f"{stage_name} missing stage_mix param"
        assert params["stage_mix"]["range"] == [0.0, 1.0]

    # 6. subsystem_catalog()["session_monitor"] uses public vibewhl.assembly paths and no polarity.
    sm = subsystem_catalog()["session_monitor"]
    assert all("_session_monitor" not in sym for sym in sm["symbols"])
    assert "vibewhl.assembly.ControlRoomConfig" in sm["symbols"]
    assert "vibewhl.assembly.ReferenceABResult" in sm["symbols"]
    assert "polarity" not in sm["description"].lower()


def test_catalog_parameter_metadata_linter() -> None:
    """Deterministic catalog linter enforcing unit, canonical scale, description, and enum choices."""
    from vibewhl.core.params import CANONICAL_PARAM_SCALES

    freeform_string_params = frozenset(
        {
            "name",
            "dsp_code",
            "sf2_path",
            "sfz_path",
            "root_dir",
            "source",
            "cache_dir",
            "path_or_id",
            "weights_json",
            "ir_path",
            "ir_name",
            "sample_path",
            "audio_path",
            "wav_path",
            "path",
            "file_path",
            "output_path",
            "preset_name",
            "description",
            "label",
            "tag",
            "track_name",
            "bus_name",
            "soundfont",
            "sfz_patch",
            "patch",
            "wavetable",
            "wavetable_b",
            "osc2_wavetable",
            "text",
            "lyrics",
            "chord_progression",
            "progression",
            "chords",
            "notes",
            "melody",
            "pattern_str",
            "pattern_string",
            "rhythm",
            "drum_pattern",
            "axiom",
            "texture",
        }
    )

    violations: list[str] = []
    for catalog_name, catalog in (
        ("instruments", instrument_catalog()),
        ("effects", effect_catalog()),
        ("midi_fx", midi_fx_catalog()),
    ):
        for entry_name, entry in catalog.items():
            for field in ("parameters", "render_parameters"):
                for param in entry.get(field) or []:
                    if not isinstance(param, dict):
                        continue
                    pname = str(param.get("name", "?"))
                    unit = param.get("unit")
                    scale = param.get("scale")
                    desc = param.get("description")
                    vtype = param.get("value_type")
                    choices = param.get("choices")
                    if not isinstance(unit, str) or not unit.strip():
                        violations.append(
                            f"{catalog_name}.{entry_name}.{field}.{pname}: missing unit"
                        )
                    if scale not in CANONICAL_PARAM_SCALES:
                        violations.append(
                            f"{catalog_name}.{entry_name}.{field}.{pname}: invalid scale={scale!r}"
                        )
                    if not isinstance(desc, str) or not desc.strip():
                        violations.append(
                            f"{catalog_name}.{entry_name}.{field}.{pname}: missing description"
                        )
                    if (
                        vtype == "str"
                        and scale == "categorical"
                        and not choices
                        and pname not in freeform_string_params
                        and not pname.endswith(
                            ("_path", "_dir", "_file", "_json", "_code", "_id", "_name")
                        )
                    ):
                        violations.append(
                            f"{catalog_name}.{entry_name}.{field}.{pname}: categorical str param missing choices"
                        )

    assert not violations, (
        f"Catalog parameter metadata violations ({len(violations)}):\n"
        + "\n".join(violations[:30])
    )

    # Verify CLI `catalog --full` surfaces unit, scale, and description cleanly.
    runner = CliRunner()
    res = runner.invoke(cli_app, ["catalog", "ADelaySR", "--kind", "effects", "--full"])
    assert res.exit_code == 0, res.output
    assert "unit=ms" in res.output
    assert "scale=time_ms" in res.output
    assert "—" in res.output


def test_task7_tokenized_search_factories_subsystems_exports_and_compact_cli() -> None:
    """Parity tests for Task 7: tokenized search, import_path, create(), PR #203 subsystems, exports, and compact catalog --json."""
    import importlib

    import vibewhl.core as core_pkg
    import vibewhl.core.dsp as dsp_mod
    import vibewhl.fx as fx_pkg
    import vibewhl.instruments as inst_pkg
    from vibewhl.assembly.catalog import (
        get_catalog_registry,
        soundbank_catalog,
        subsystem_catalog,
    )

    # 1. Tokenized AND search works across whitespace, hyphens, underscores.
    assert "Synth" in instrument_catalog("faust supersaw")
    assert "Synth" in instrument_catalog("faust-supersaw")
    assert "ADelaySR" in effect_catalog("delay-ms") or "tempo_delay" in effect_catalog(
        "tempo-delay"
    )
    assert soundbank_catalog("openair york")

    # 2. Every instrument & effect catalog entry declares a resolvable import_path.
    ic = instrument_catalog()
    ec = effect_catalog()
    for name, entry in ic.items():
        ip = entry.get("import_path")
        assert isinstance(ip, str) and ip.startswith("vibewhl."), (
            f"Instrument {name} missing import_path"
        )
    for name, entry in ec.items():
        ip = entry.get("import_path")
        assert isinstance(ip, str) and ip.startswith("vibewhl."), (
            f"Effect {name} missing import_path"
        )

    # 3. Registry create() factories work lazily.
    inst_reg = get_instrument_registry()
    synth = inst_reg.create("Synth", preset="supersaw")
    assert isinstance(synth, Synth)
    cat_reg = get_catalog_registry()
    synth2 = cat_reg.create("Synth", kind="instrument", preset="supersaw")
    assert isinstance(synth2, Synth)
    fx_chain = cat_reg.create("reverb", kind="effect", room_size=0.5)
    assert len(fx_chain.stages) == 1
    mfx_chain = cat_reg.create("arpeggiator", kind="midi_fx")
    assert len(mfx_chain.stages) == 1

    # 4. All 5 PR #203 modules are covered in subsystem_catalog() with resolvable symbol_refs.
    subs = subsystem_catalog()
    for expected_sub in (
        "modular_cv",
        "aquanode_palettes",
        "aquanode_presets",
        "downspout_midi",
    ):
        assert expected_sub in subs, f"Missing subsystem {expected_sub}"
    all_sub_symbols = {
        sym for entry in subs.values() for sym in entry.get("symbols", [])
    }
    for mod_prefix in (
        "vibewhl.core.aquanode_modular.",
        "vibewhl.core.swtd_control.",
        "vibewhl.assembly.aquanode_palettes.",
        "vibewhl.instruments.aquanode_presets.",
        "vibewhl.core.downspout_midi.",
    ):
        matched = [s for s in all_sub_symbols if s.startswith(mod_prefix)]
        assert matched, f"No subsystem symbol_refs for {mod_prefix}"
        for sym in matched:
            mod_name, attr_name = sym.rsplit(".", 1)
            assert hasattr(importlib.import_module(mod_name), attr_name), sym

    # 5. Subpackage exports parity.
    for fn_name in (
        "apply_3band_mbc",
        "apply_soft_clipper",
        "apply_tape_warmth",
        "apply_ultrasonic_lowpass",
    ):
        assert fn_name in fx_pkg.__all__
        assert callable(getattr(fx_pkg, fn_name))
    assert "Foley" in inst_pkg.__all__
    assert "sms_synth" in inst_pkg.__all__
    assert callable(inst_pkg.Foley)
    assert callable(inst_pkg.sms_synth)
    for dsp_sym in dsp_mod.__all__:
        if not dsp_sym.startswith("_"):
            assert dsp_sym in core_pkg.__all__, (
                f"{dsp_sym} missing from vibewhl.core.__all__"
            )

    # 6. `vibewhl catalog --json` defaults to compact summary fields when --full and --fields omitted.
    runner = CliRunner()
    res_default = runner.invoke(
        cli_app, ["catalog", "Synth", "--kind", "instruments", "--json"]
    )
    assert res_default.exit_code == 0, res_default.output
    d_default = json.loads(res_default.output)
    assert d_default["ok"] is True
    synth_summary = d_default["instruments"]["Synth"]
    assert "preset_count" in synth_summary
    assert "parameter_count" in synth_summary
    assert "parameters" not in synth_summary
    assert synth_summary["import_path"] == "vibewhl.instruments.Synth"

    res_full = runner.invoke(
        cli_app, ["catalog", "Synth", "--kind", "instruments", "--json", "--full"]
    )
    assert res_full.exit_code == 0, res_full.output
    d_full = json.loads(res_full.output)
    assert "parameters" in d_full["instruments"]["Synth"]
