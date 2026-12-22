"""Tests for symmetric component presets, rich Session.inspect(), unified console API, and curated root exports."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import vibewhl
from vibewhl import (
    AudioBuffer,
    AutomationLane,
    BeatSlicer,
    DrumKit,
    FXChain,
    FXStageSpec,
    NoteEvent,
    NoteExpression,
    Pattern,
    Preset,
    SampleInstrument,
    Session,
    SFZInstrument,
    Synth,
    WavetableSynth,
    build_fx_chain_from_preset,
    build_instrument_from_preset,
    configure_genre_console,
    create_studio_session,
    effect_catalog,
    get_starter_sfz,
    load_preset,
    pattern_from_preset,
    preset_for_role,
    preset_from_fx_chain,
    preset_from_instrument,
    preset_from_pattern,
    save_preset,
)
from vibewhl.fx.chain import valid_stage_methods
from vibewhl.instruments.soundfont import SoundFont


def test_multitrack_pattern_preset_roundtrip(tmp_path: Path) -> None:
    pat = Pattern(name="drum_and_bass", length_beats=8.0)
    pat.add_note(
        NoteEvent(
            pitch=36,
            start_beat=0.0,
            duration_beats=0.5,
            velocity=118,
            channel=9,
            fine_pitch_cents=-12.5,
            pan=-0.25,
            chance=0.9,
            velocity_range=8,
            mod_x=0.3,
            mod_y=0.7,
        ),
        track="drums",
    )
    pat.add_note(
        NoteEvent(
            pitch=38,
            start_beat=1.0,
            duration_beats=0.5,
            velocity=105,
            channel=9,
            slide=True,
            porta=True,
        ),
        track="drums",
    )
    pat.add_note(
        NoteEvent(
            pitch=45,
            start_beat=0.0,
            duration_beats=2.0,
            velocity=100,
            expression=NoteExpression(pitch=[(0.0, 0.0), (1.0, 2.0)], timbre=[(0.0, 0.4)]),
        ),
        track="bass",
    )

    preset = preset_from_pattern(pat, tags=["groove", "multitrack"])
    saved = save_preset(preset, tmp_path / "multitrack_pattern.json")
    loaded = load_preset(saved)
    rebuilt = pattern_from_preset(loaded)

    assert rebuilt.name == "drum_and_bass"
    assert rebuilt.length_beats == 8.0
    assert rebuilt.is_multitrack is True
    assert set(rebuilt.tracks.keys()) == {"drums", "bass"}
    assert rebuilt.tracks["drums"] == pat.tracks["drums"]
    assert rebuilt.tracks["bass"] == pat.tracks["bass"]


def test_fx_chain_preset_roundtrip_preserves_enabled_mix_and_params(tmp_path: Path) -> None:
    chain = (
        FXChain()
        .highpass(90.0)
        .saturate(drive_db=5.5, mix=0.35)
        .ducked_dark_echo(bpm=128.0, note="8n.", feedback=0.4, mix=0.8, hp_hz=300.0, lp_hz=5200.0, duck_amount=0.5, wet_only=True)
        .compressor(threshold_db=-16.0, ratio=3.5, attack_ms=8.0, release_ms=80.0)
    )
    chain.set_stage_enabled(1, False)
    chain.set_stage_mix(2, 0.65)
    chain.set_stage_mix(3, 0.5)

    preset = preset_from_fx_chain(chain, name="bus_strip", tags=["mix"])
    saved = save_preset(preset, tmp_path / "fx_chain.json")
    loaded = load_preset(saved)
    rebuilt = build_fx_chain_from_preset(loaded)

    assert len(rebuilt.stages) == len(chain.stages)
    for orig, new in zip(chain.stages, rebuilt.stages, strict=True):
        assert new.method_name == orig.method_name
        assert new.enabled == orig.enabled
        assert new.mix == pytest.approx(orig.mix)
        assert new.params == orig.params

    # Specifically verify internal mix parameter on ducked_dark_echo was NOT clobbered by slot mix
    assert rebuilt.stages[2].params["mix"] == pytest.approx(0.8)
    assert rebuilt.stages[2].mix == pytest.approx(0.65)
    assert rebuilt.stages[1].enabled is False


def test_build_fx_chain_rejects_non_stage_methods_and_shares_catalog_allowlist() -> None:
    catalog_stages = {k for k, v in effect_catalog().items() if v["kind"] == "fx_chain_stage"}
    assert catalog_stages == set(valid_stage_methods())
    assert "ducked_dark_echo" in catalog_stages

    for bad_method in ("set_enabled", "process", "add_stage", "get_stage", "set_mix", "nonexistent_fx"):
        bad_preset = Preset(
            name="bad",
            kind="fx_chain",
            effects=[FXStageSpec(type=bad_method, params={})],
        )
        with pytest.raises(ValueError, match="Unknown or disallowed FXChain stage"):
            build_fx_chain_from_preset(bad_preset)


def test_preset_from_instrument_roundtrips_all_supported_engines(tmp_path: Path) -> None:
    # 1. Synth
    synth = Synth("supersaw", params={"cutoff": 2200.0, "detune": 0.02})
    p_synth = load_preset(save_preset(preset_from_instrument(synth, name="my_saw"), tmp_path / "synth.json"))
    r_synth = build_instrument_from_preset(p_synth)
    assert isinstance(r_synth, Synth)
    assert r_synth.preset == "supersaw"
    assert r_synth.params == {"cutoff": 2200.0, "detune": 0.02}

    # 2. DrumKit
    kit = DrumKit({36: "drumsynth/misc/neo808", 38: "b-snare-trap", 42: "drums/hihat_closed01"})
    p_kit = load_preset(save_preset(preset_from_instrument(kit, name="my_kit"), tmp_path / "kit.json"))
    r_kit = build_instrument_from_preset(p_kit)
    assert isinstance(r_kit, DrumKit)
    assert r_kit.pad_sources == kit.pad_sources

    # 3. SampleInstrument
    sampler = SampleInstrument(
        "drums/hihat_closed01",
        root_note=64,
        start_frac=0.1,
        end_frac=0.9,
        reverse=True,
        loop=False,
        attack_s=0.01,
        decay_s=0.2,
        sustain=0.8,
        release_s=0.15,
        one_shot=True,
    )
    p_samp = load_preset(save_preset(preset_from_instrument(sampler, name="my_samp"), tmp_path / "samp.json"))
    r_samp = build_instrument_from_preset(p_samp)
    assert isinstance(r_samp, SampleInstrument)
    assert r_samp.source == "drums/hihat_closed01"
    assert r_samp.root_note == 64
    assert r_samp.start_frac == pytest.approx(0.1)
    assert r_samp.end_frac == pytest.approx(0.9)
    assert r_samp.reverse is True
    assert r_samp.one_shot is True

    # 4. BeatSlicer
    slicer = BeatSlicer("drums/hihat_closed01", num_slices=4, base_note=36, fade_ms=6.0)
    p_slicer = load_preset(save_preset(preset_from_instrument(slicer, name="my_slicer"), tmp_path / "slicer.json"))
    r_slicer = build_instrument_from_preset(p_slicer)
    assert isinstance(r_slicer, BeatSlicer)
    assert r_slicer.source == "drums/hihat_closed01"
    assert r_slicer.num_slices == 4
    assert r_slicer.base_note == 36
    assert r_slicer.fade_ms == pytest.approx(6.0)

    # 5. WavetableSynth
    wt = WavetableSynth("moog", wavetable_b="saw", morph=0.4, cutoff_hz=3100.0, resonance=1.2)
    p_wt = load_preset(save_preset(preset_from_instrument(wt, name="my_wt"), tmp_path / "wt.json"))
    r_wt = build_instrument_from_preset(p_wt)
    assert isinstance(r_wt, WavetableSynth)
    assert r_wt.wavetable == "moog"
    assert r_wt.wavetable_b == "saw"
    assert r_wt.morph == pytest.approx(0.4)
    assert r_wt.cutoff_hz == pytest.approx(3100.0)
    assert r_wt.resonance == pytest.approx(1.2)

    # 6. SFZInstrument
    sfz_path = get_starter_sfz("sub_bass")
    sfz = SFZInstrument(sfz_path)
    p_sfz = load_preset(save_preset(preset_from_instrument(sfz, name="my_sfz"), tmp_path / "sfz.json"))
    r_sfz = build_instrument_from_preset(p_sfz)
    assert isinstance(r_sfz, SFZInstrument)
    assert r_sfz.sfz_path == sfz.sfz_path

    # 7. SoundFont (export metadata round-trip using a synthetic dummy path)
    fake_sf2 = tmp_path / "dummy.sf2"
    fake_sf2.write_bytes(b"RIFF")
    sf = SoundFont.__new__(SoundFont)
    sf.sf2_path = fake_sf2.resolve()
    sf.backend = "meltysynth"
    sf._sf = None
    p_sf2 = load_preset(save_preset(preset_from_instrument(sf, name="my_sf2"), tmp_path / "sf2.json"))
    assert p_sf2.kind == "soundfont"
    assert p_sf2.instrument == str(fake_sf2.resolve())
    assert p_sf2.params == {"backend": "meltysynth"}


def test_session_inspect_exposes_ducked_dark_echo_fx_params_instrument_and_automation() -> None:
    session = create_studio_session(bpm=132.0, bars=4.0, title="Inspect Test")
    synth = Synth("lynx_lead", params={"cutoff": 3500.0})
    vol_auto = AutomationLane.from_pairs([(0.0, -6.0), (4.0, 0.0)], curve="linear")
    track_fx = FXChain().highpass(140.0).saturate(drive_db=4.0, mix=0.25)
    track_fx.set_stage_enabled(1, False)
    track_fx.set_stage_mix(0, 0.8)

    session.add_track(
        "lead",
        instrument=synth,
        bus="leads",
        fx=track_fx,
        volume_automation=vol_auto,
    )
    info = session.inspect()

    # Entire inspect payload must be JSON-serializable
    json.dumps(info)

    # aux_echo reports named ducked_dark_echo stage with non-empty params (no <lambda>)
    aux_echo = info["buses"]["aux_echo"]
    assert aux_echo["fx_stages"] == ["ducked_dark_echo"]
    assert len(aux_echo["fx_stage_details"]) == 1
    echo_stage = aux_echo["fx_stage_details"][0]
    assert echo_stage["name"] == "ducked_dark_echo"
    assert echo_stage["method_name"] == "ducked_dark_echo"
    assert echo_stage["enabled"] is True
    assert echo_stage["mix"] == pytest.approx(1.0)
    assert echo_stage["params"]["bpm"] == pytest.approx(132.0)
    assert echo_stage["params"]["wet_only"] is True
    assert echo_stage["params"]["note"] == "4n"

    # No bus in create_studio_session has an opaque <lambda> stage
    for bus_name, b_info in info["buses"].items():
        for st in b_info["fx_stage_details"]:
            assert st["name"] != "<lambda>", f"Bus '{bus_name}' has opaque <lambda> stage"

    # Track preserves legacy keys AND adds structured details
    lead = info["tracks"]["lead"]
    assert lead["instrument"] == "Synth"
    assert lead["instrument_details"] == {
        "type": "Synth",
        "preset": "lynx_lead",
        "params": {"cutoff": 3500.0},
        "num_voices": 12,
        "oversample": 1,
    }
    assert lead["fx_stages"] == ["highpass", "saturate"]
    assert lead["fx_stage_details"][0]["mix"] == pytest.approx(0.8)
    assert lead["fx_stage_details"][1]["enabled"] is False
    assert lead["fx_stage_details"][1]["params"]["drive_db"] == pytest.approx(4.0)
    assert lead["has_volume_automation"] is True
    assert lead["automation"]["volume"] == {
        "curve": "linear",
        "num_points": 2,
        "points": [{"beat": 0.0, "value": -6.0}, {"beat": 4.0, "value": 0.0}],
    }
    assert lead["automation"]["pan"] is None


def test_preset_for_role_routes_to_existing_buses_in_both_consoles() -> None:
    piano_spec = preset_for_role("piano")
    lead_spec = preset_for_role("lead")
    bass_spec = preset_for_role("sub_bass")

    # 1. Studio session
    studio = create_studio_session(bpm=120.0, bars=2.0)
    studio.add_track("piano", AudioBuffer.silence(4800), bus=piano_spec.bus)
    studio.add_track("lead", AudioBuffer.silence(4800), bus=lead_spec.bus)
    studio.add_track("bass", AudioBuffer.silence(4800), bus=bass_spec.bus)
    studio_info = studio.inspect()
    for role_spec in (piano_spec, lead_spec, bass_spec):
        assert role_spec.bus in studio_info["buses"]

    # 2. Genre console
    genre_sess = Session(bpm=120.0, bars=2.0)
    configure_genre_console(genre_sess, "electronic")
    genre_sess.add_track("piano", AudioBuffer.silence(4800), bus=piano_spec.bus)
    genre_sess.add_track("lead", AudioBuffer.silence(4800), bus=lead_spec.bus)
    genre_sess.add_track("bass", AudioBuffer.silence(4800), bus=bass_spec.bus)
    genre_info = genre_sess.inspect()
    for role_spec in (piano_spec, lead_spec, bass_spec):
        assert role_spec.bus in genre_info["buses"]

    # Both consoles share the exact same canonical bus topology
    assert set(studio_info["buses"].keys()) == set(genre_info["buses"].keys()) == {
        "drums",
        "bass",
        "keys",
        "leads",
        "aux_room",
        "aux_echo",
    }


def test_curated_root_all_and_deprecation_shims() -> None:
    # Root __all__ is significantly curated below the old 211 flat symbols
    assert len(vibewhl.__all__) < 160
    assert "preset_from_fx_chain" in vibewhl.__all__
    assert "preset_from_instrument" in vibewhl.__all__
    assert "SectionsLane" in vibewhl.__all__

    # Foley one-shots, SMS internals, reverse-engineering internals, and SectionLane excluded
    excluded = [
        "SectionLane",
        "FOLEY_PRESETS",
        "boing",
        "slide_whistle",
        "squeaky_toy",
        "render_foley",
        "SMSModel",
        "analyze_sms",
        "synthesize_sms",
        "ReverseEngineerResult",
        "reverse_engineer_mix",
    ]
    for sym in excluded:
        assert sym not in vibewhl.__all__, f"{sym} should not be in vibewhl.__all__"
        with pytest.warns(DeprecationWarning, match=sym):
            resolved = getattr(vibewhl, sym)
        assert resolved is not None

    with pytest.warns(DeprecationWarning, match="SectionLane"):
        assert vibewhl.SectionLane is vibewhl.SectionsLane

    with pytest.raises(AttributeError):
        _ = vibewhl.definitely_not_a_real_symbol_xyz  # type: ignore[attr-defined]
