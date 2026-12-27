"""Wave 2 regression tests: Agent-Friendly Workflows & API Contracts (11 tasks)."""

from __future__ import annotations

import json
import math
import zipfile
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from vibewhl.assembly import (
    CatalogRegistry,
    ControlRoomConfig,
    Session,
    export_dawproject,
    export_rpp,
    get_catalog_registry,
    import_dawproject,
    import_rpp,
    midi_fx_catalog,
    modulator_catalog,
    subsystem_catalog,
)
from vibewhl.assembly.spatial_scene import SpatialScene
from vibewhl.cli import app as cli_app
from vibewhl.core._modulator_registry import (
    MODULATOR_REGISTRY,
    deserialize_modulator,
    load_modulator_class,
    serialize_modulator,
)
from vibewhl.core.articulation import ArticulationMap, ArticulationRule
from vibewhl.core.buffer import AudioBuffer, validate_audio_buffer
from vibewhl.core.errors import ParameterValidationError, TypeValidationError
from vibewhl.core.interchange import InterchangeReport
from vibewhl.core.midi_fx import MidiFXChain
from vibewhl.core.midi_fx_rack import MidiFXRack
from vibewhl.core.modulation import LFO, StepModulator
from vibewhl.core.multichannel import MultichannelBuffer, validate_multichannel_buffer
from vibewhl.core.pattern import Pattern
from vibewhl.core.playlist import MarkerLane, PatternClip, SectionsLane
from vibewhl.core.scene_matrix import ClipSlot, Scene, SceneMatrix
from vibewhl.core.score_io import _parse_lily_pitch
from vibewhl.core.timeline import Timeline
from vibewhl.core.timeline_interchange import TimelineCue, apply_cues_to_lanes
from vibewhl.fx.ambisonics import (
    decode_foa_binaural,
    encode_foa_ambix,
    rotate_foa_ambix,
)
from vibewhl.fx.chain import FXChain
from vibewhl.fx.effect_rack import AudioEffectRack, EffectChain
from vibewhl.fx.spectral_dynamics import spectral_sidechain_duck, vocal_rider
from vibewhl.instruments.parameterized_synths import SubtractiveSynth
from vibewhl.theory.events import NoteEvent

# ---------------------------------------------------------------------------
# Task 1 (7cb1eca9): CatalogRegistry.create() dispatch & midi_fx_catalog paths
# ---------------------------------------------------------------------------


def test_task1_midi_fx_catalog_import_paths_and_dispatch() -> None:
    mfx = midi_fx_catalog()
    assert len(mfx) == 59
    for name, entry in mfx.items():
        assert entry.get("import_path"), f"{name} missing import_path"
        dispatch = entry.get("dispatch")
        assert isinstance(dispatch, dict), f"{name} missing dispatch metadata"
        assert "factory_mode" in dispatch

    reg = get_catalog_registry()
    # MidiFXRack via create()
    rack = reg.create("MidiFXRack", kind="midi_fx")
    assert isinstance(rack, MidiFXRack)
    # MidiFXChain stage via create()
    arp = reg.create("arpeggiator", kind="midi_fx")
    assert isinstance(arp, MidiFXChain)
    # Standalone buffer fn wrapped as FXChain stage when called without buf
    wrapped = reg.create("soft_clipper", kind="standalone", drive_db=3.0)
    assert isinstance(wrapped, FXChain)
    buf = AudioBuffer(np.full((2, 256), 0.5, dtype=np.float32), sample_rate=48000)
    out = wrapped.process(buf)
    assert out.data.shape == buf.data.shape
    # Missing mandatory arg raises ParameterValidationError
    with pytest.raises(ParameterValidationError):
        reg.create("get_track_chain", kind="studio_chain_builder")
    with pytest.raises(ParameterValidationError):
        reg.create("arpeggiator", kind="midi_fx", unknown_kwarg=123)


# ---------------------------------------------------------------------------
# Task 2 (a5d8c55f): Modulator serialization & sidecar error isolation
# ---------------------------------------------------------------------------


def test_task2_modulator_serialization_skips_alias_properties() -> None:
    lfo = LFO(rate_hz=2.5, waveform="triangle", bipolar=False)
    data = serialize_modulator(lfo)
    assert "rate_hz" in data["params"]
    assert "waveform" in data["params"]
    assert "bipolar" in data["params"]
    assert "freq_hz" not in data["params"]
    assert "shape" not in data["params"]
    assert "unipolar" not in data["params"]
    lfo2 = deserialize_modulator(data)
    assert isinstance(lfo2, LFO)
    assert math.isclose(lfo2.rate_hz, 2.5)
    assert lfo2.waveform == "tri"
    assert lfo2.bipolar is False

    step = StepModulator(steps=[0.1, 0.5, 0.9], step_beats=0.5)
    sdata = serialize_modulator(step)
    assert "steps" in sdata["params"]
    assert "values" not in sdata["params"]
    step2 = deserialize_modulator(sdata)
    assert isinstance(step2, StepModulator)
    assert step2.steps == [0.1, 0.5, 0.9]

    # Smoke round-trip for every default-constructible registered modulator
    for cls_name in MODULATOR_REGISTRY:
        cls = load_modulator_class(cls_name)
        try:
            inst = cls()
        except TypeError:
            continue
        ser = serialize_modulator(inst)
        rebuilt = deserialize_modulator(ser)
        assert type(rebuilt) is cls


def test_task2_dawproject_sidecar_modulator_error_isolation(tmp_path: Path) -> None:
    s = Session(bpm=120.0)
    s.add_track("lead", SubtractiveSynth())
    s.add_clip(
        "lead",
        PatternClip(
            Pattern(notes=[NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0)]),
            start_beat=0.0,
        ),
    )
    lfo = LFO(rate_hz=2.0)
    s.add_modulator("good_lfo", lfo)
    s.add_modulation("lead.gain", lfo, depth=0.2)

    dp_path = tmp_path / "mod_iso.dawproject"
    export_dawproject(s, dp_path)

    # Inject a corrupted modulator + orphaned route into the sidecar inside the archive
    corrupted_path = tmp_path / "mod_iso_corrupted.dawproject"
    with (
        zipfile.ZipFile(dp_path, "r") as zin,
        zipfile.ZipFile(corrupted_path, "w") as zout,
    ):
        for item in zin.infolist():
            raw = zin.read(item.filename)
            if item.filename == "vibewhl/extensions.json":
                payload = json.loads(raw.decode("utf-8"))
                payload.setdefault("modulators", {})["bad_mod"] = {
                    "type": "NonExistentModulatorXYZ",
                    "params": {},
                }
                payload.setdefault("modulations", []).append(
                    {"source": "bad_mod", "target": "lead.gain", "depth": 0.5}
                )
                raw = json.dumps(payload).encode("utf-8")
            zout.writestr(item, raw)

    s_imp, report = import_dawproject(corrupted_path)
    assert "good_lfo" in s_imp.modulators
    assert "bad_mod" not in s_imp.modulators
    assert len(s_imp.modulations) == 1
    assert any(
        iss.item == "bad_mod" or "bad_mod" in iss.detail for iss in report.dropped
    )


# ---------------------------------------------------------------------------
# Task 3 (f180e1b8): Session lifecycle hooks (inspect, remove, rename, validate)
# ---------------------------------------------------------------------------


def test_task3_session_lifecycle_hooks_control_room_cues_listen_art() -> None:
    s = Session(bpm=120.0)
    amap = ArticulationMap(
        name="strings",
        rules={"staccato": ArticulationRule(name="staccato", keyswitch=24)},
    )
    s.add_track("vln", SubtractiveSynth(), articulation_map=amap)
    s.set_control_room(
        ControlRoomConfig(
            enabled=True,
            speaker_profile="nearfield",
            channel_mode="mono",
            crossfeed=True,
        )
    )
    s.add_cue_mix("drummer", sends={"vln": 0.8})
    s.set_listen("vln")

    # inspect() exposes articulation_map, extended control_room, cue_mixes, listen_config
    info = s.inspect()
    assert info["tracks"]["vln"]["articulation_map"]["name"] == "strings"
    assert info["control_room"]["speaker_profile"] == "nearfield"
    assert info["control_room"]["channel_mode"] == "mono"
    assert "drummer" in info["cue_mixes"]
    assert info["listen_config"]["target"] == "vln"

    # validate() passes for valid targets
    assert s.validate().ok is True

    # rename_track cascades to cue_mixes sends and listen_config target
    s.rename_track("vln", "violin")
    assert "violin" in s._cue_mixes["drummer"].sends
    assert "vln" not in s._cue_mixes["drummer"].sends
    assert s._listen_config is not None
    assert s._listen_config.target == "violin"

    # remove_track cascades to cue_mixes sends and listen_config target
    s.remove_track("violin")
    assert "violin" not in s._cue_mixes["drummer"].sends
    assert s._listen_config.target is None


# ---------------------------------------------------------------------------
# Task 4 (243c11d3): CLI --dry-run preflight checks & overwrite guards
# ---------------------------------------------------------------------------


def test_task4_cli_dry_run_and_overwrite_guards(tmp_path: Path) -> None:
    runner = CliRunner()

    # export-cues validates invalid fps even under --dry-run
    dummy_src = tmp_path / "src.csv"
    dummy_src.write_text(
        "start,end,name,kind\n0.0,1.0,Intro,section\n", encoding="utf-8"
    )
    out_cues = tmp_path / "out.edl"
    out_cues.write_text("existing", encoding="utf-8")

    res_fps = runner.invoke(
        cli_app,
        ["export-cues", str(dummy_src), str(out_cues), "--fps", "-1", "--dry-run"],
    )
    assert res_fps.exit_code != 0

    # _guard_overwrite rejects existing file under --dry-run without --force
    res_ow = runner.invoke(
        cli_app,
        ["export-cues", str(dummy_src), str(out_cues), "--dry-run"],
    )
    assert res_ow.exit_code != 0

    # export-dawproject supports --dry-run and rejects existing output without --force
    script_path = tmp_path / "song.py"
    script_path.write_text(
        "from vibewhl.assembly import Session\nsession = Session(bpm=120.0)\n",
        encoding="utf-8",
    )
    dp_out = tmp_path / "song.dawproject"
    res_dp_dry = runner.invoke(
        cli_app, ["export-dawproject", str(script_path), str(dp_out), "--dry-run"]
    )
    assert res_dp_dry.exit_code == 0
    assert not dp_out.exists()

    dp_out.write_bytes(b"existing")
    res_dp_ow = runner.invoke(
        cli_app, ["export-dawproject", str(script_path), str(dp_out), "--dry-run"]
    )
    assert res_dp_ow.exit_code != 0

    # master-album validates negative gap under --dry-run and accepts --fmt
    wav_in = tmp_path / "t1.wav"
    AudioBuffer(np.zeros((2, 4800), dtype=np.float32), sample_rate=48000).save_wav(
        wav_in
    )
    alb_out = tmp_path / "album_out"
    res_gap = runner.invoke(
        cli_app,
        [
            "master-album",
            str(wav_in),
            "--out",
            str(alb_out),
            "--gap",
            "-1.0",
            "--dry-run",
        ],
    )
    assert res_gap.exit_code != 0

    res_fmt = runner.invoke(
        cli_app,
        [
            "master-album",
            str(wav_in),
            "--out",
            str(alb_out),
            "--fmt",
            "wav",
            "--dry-run",
        ],
    )
    assert res_fmt.exit_code == 0


# ---------------------------------------------------------------------------
# Task 5 (469fd065): Ranged subtitle cues -> SectionsLane + InterchangeReport
# ---------------------------------------------------------------------------


def test_task5_ranged_subtitle_cues_route_to_sections_lane() -> None:
    cues = [
        TimelineCue(
            label="Line 1", start_seconds=0.0, end_seconds=2.0, kind="subtitle"
        ),
        TimelineCue(
            label="Point Sub", start_seconds=3.0, end_seconds=None, kind="subtitle"
        ),
    ]
    tl = Timeline(bpm=120.0)
    markers = MarkerLane()
    sections = SectionsLane()
    report = InterchangeReport(format="srt", direction="import")
    apply_cues_to_lanes(
        cues,
        timeline=tl,
        markers=markers,
        sections=sections,
        report=report,
    )
    assert len(sections.sections) == 1
    assert sections.sections[0].name == "Line 1"
    assert len(markers.markers) == 1
    assert markers.markers[0].name == "Point Sub"
    assert not report.dropped

    # Fallback when SectionsLane is absent -> approximated on MarkerLane
    markers2 = MarkerLane()
    report2 = InterchangeReport(format="srt", direction="import")
    apply_cues_to_lanes(
        [cues[0]], timeline=tl, markers=markers2, sections=None, report=report2
    )
    assert len(markers2.markers) == 1
    assert len(report2.approximated) == 1

    # Both lanes absent -> dropped
    report3 = InterchangeReport(format="srt", direction="import")
    apply_cues_to_lanes(
        [cues[0]], timeline=tl, markers=None, sections=None, report=report3
    )
    assert len(report3.dropped) == 1


# ---------------------------------------------------------------------------
# Task 6 (9a88ec8b): Modulators group in CatalogRegistry & CLI + subsystem_catalog
# ---------------------------------------------------------------------------


def test_task6_modulators_catalog_group_and_subsystems() -> None:
    reg = get_catalog_registry()
    assert isinstance(reg, CatalogRegistry)
    assert "modulators" in reg.GROUP_NAMES
    assert "modulators" in reg.valid_kinds()
    assert "modulator" in reg.valid_kinds()

    q = reg.query(kind="modulators")
    assert len(q["modulators"]) == 29
    assert len(modulator_catalog()) == 29
    assert not q["instruments"]

    lfo = reg.create("LFO", kind="modulators", rate_hz=3.0)
    assert isinstance(lfo, LFO)
    assert math.isclose(lfo.rate_hz, 3.0)

    # CLI catalog --kind modulators --json
    runner = CliRunner()
    res = runner.invoke(cli_app, ["catalog", "--kind", "modulators", "--json"])
    assert res.exit_code == 0
    payload = json.loads(res.stdout)
    assert len(payload["modulators"]) == 29

    # PR #212-#213 subsystems registered in subsystem_catalog()
    subs = subsystem_catalog()
    for key in (
        "spatial_ambisonics",
        "audio_alignment",
        "control_room_dsp",
        "spectral_dynamics",
        "scene_matrix",
        "articulation_maps",
        "album_mastering",
        "timeline_interchange",
        "reaper_rpp",
        "autosampler",
    ):
        assert key in subs


# ---------------------------------------------------------------------------
# Task 7 (9bd13288): _parse_lily_pitch octave offset
# ---------------------------------------------------------------------------


def test_task7_parse_lily_pitch_octave_offset() -> None:
    # LilyPond standard: c' = C4 (MIDI 60), c'' = C5 (MIDI 72), c = C3 (MIDI 48), a' = A4 (MIDI 69)
    assert _parse_lily_pitch("c'") == 60
    assert _parse_lily_pitch("c''") == 72
    assert _parse_lily_pitch("c") == 48
    assert _parse_lily_pitch("a'") == 69
    assert _parse_lily_pitch("cis'") == 61
    assert _parse_lily_pitch("bes") == 58
    assert _parse_lily_pitch("bes,") == 46


# ---------------------------------------------------------------------------
# Task 8 (9e70f2d9): Layer 1 buffer validation & inspect/validate/dict APIs
# ---------------------------------------------------------------------------


def test_task8_buffer_validation_and_introspection_apis() -> None:
    good = AudioBuffer(np.zeros((2, 512), dtype=np.float32), sample_rate=48000)
    assert validate_audio_buffer(good, parameter="buf") is good
    with pytest.raises(TypeValidationError):
        validate_audio_buffer("not_a_buffer", parameter="buf")

    mc = MultichannelBuffer(
        np.zeros((4, 512), dtype=np.float32), layout="foa_ambix", sample_rate=48000
    )
    assert validate_multichannel_buffer(mc, parameter="foa") is mc
    with pytest.raises(TypeValidationError):
        validate_multichannel_buffer("not_mc", parameter="foa")

    # spectral_dynamics rejects max_hz < min_hz and bad buffers
    with pytest.raises(ParameterValidationError):
        spectral_sidechain_duck(good, sidechain=good, min_hz=2000.0, max_hz=500.0)
    with pytest.raises(TypeValidationError):
        vocal_rider("bad")  # type: ignore[arg-type]

    # ambisonics validates inputs
    with pytest.raises(TypeValidationError):
        encode_foa_ambix("bad")  # type: ignore[arg-type]
    with pytest.raises(TypeValidationError):
        decode_foa_binaural("bad")  # type: ignore[arg-type]
    with pytest.raises(TypeValidationError):
        rotate_foa_ambix("bad")  # type: ignore[arg-type]

    # SpatialScene duplicate guard + inspect/validate/to_dict/from_dict
    scene = SpatialScene()
    scene.add_source("vox", good, azimuth_deg=15.0)
    with pytest.raises(ParameterValidationError):
        scene.add_source("vox", good)
    scene.add_source("vox", good, azimuth_deg=-15.0, overwrite=True)
    assert scene.validate().ok is True
    assert scene.inspect()["source_count"] == 1
    sd = scene.to_dict()
    rebuilt_scene = SpatialScene.from_dict(sd, sources_audio={"vox": good})
    assert rebuilt_scene.sources["vox"].azimuth_deg == -15.0

    # ClipSlot length_bars <= 0 rejected + SceneMatrix inspect/validate/to_dict/from_dict
    with pytest.raises(ParameterValidationError):
        ClipSlot(length_bars=0.0)
    sm = SceneMatrix(
        scenes=[Scene(name="Intro", slots={"drums": ClipSlot(length_bars=2.0)})]
    )
    assert sm.validate().ok is True
    assert sm.inspect()["scene_count"] == 1
    sm2 = SceneMatrix.from_dict(sm.to_dict())
    assert len(sm2.scenes) == 1 and sm2.scenes[0].name == "Intro"

    # ArticulationMap inspect/validate
    amap = ArticulationMap(
        name="brass",
        rules={"marcato": ArticulationRule(name="marcato", keyswitch=26)},
    )
    assert amap.validate().ok is True
    assert amap.inspect()["rule_count"] == 1


# ---------------------------------------------------------------------------
# Task 9 (b1ab0e6b): Session.replace_track forwards all 9 missing kwargs
# ---------------------------------------------------------------------------


def test_task9_replace_track_forwards_all_kwargs() -> None:
    s = Session(bpm=120.0)
    s.add_track("lead", SubtractiveSynth())
    amap = ArticulationMap(
        name="lead_art",
        rules={"legato": ArticulationRule(name="legato", keyswitch=24)},
    )
    orig_fx = FXChain().gain(-3.0)
    s.replace_track(
        "lead",
        SubtractiveSynth(),
        fx=orig_fx,
        follow_key=True,
        key_mode="snap",
        pan_mode="dual",
        pan_law="-3db",
        pan_l=-0.5,
        pan_r=0.5,
        articulation_map=amap,
        solo_safe=True,
        isolate=True,
    )
    tr = s.tracks["lead"]
    assert tr.follow_key is True
    assert tr.key_mode == "snap"
    assert tr.pan_mode == "dual"
    assert tr.pan_law == "-3db"
    assert math.isclose(tr.pan_l, -0.5)
    assert math.isclose(tr.pan_r, 0.5)
    assert tr.articulation_map is amap
    assert tr.solo_safe is True
    assert tr.fx is not orig_fx


# ---------------------------------------------------------------------------
# Task 10 (c972b56a): RPP TEMPOENVEX shapes & paired regions vs point markers
# ---------------------------------------------------------------------------


def test_task10_rpp_tempoenvex_shapes_and_regions_vs_markers(tmp_path: Path) -> None:
    s = Session(
        bpm=120.0,
        tempo_points=[(0.0, 120.0), (4.0, 140.0), (8.0, 100.0)],
    )
    s.playlist.sections.add_section("Verse", start_beat=0.0, length_beats=8.0)
    s.playlist.markers.add(4.0, "Fill")
    s.add_track("synth", SubtractiveSynth())
    s.add_clip(
        "synth",
        PatternClip(
            Pattern(notes=[NoteEvent(pitch=60, start_beat=0.0, duration_beats=2.0)]),
            start_beat=0.0,
        ),
    )

    rpp_path = tmp_path / "tempo_regions.rpp"
    export_rpp(s, rpp_path)
    text = rpp_path.read_text(encoding="utf-8")
    # Paired region markers have flags=1; point marker has flags=0
    assert 'MARKER 1 0 "Verse" 1' in text
    assert "MARKER 2 " in text and '"Fill" 0' in text
    # TEMPOENVEX uses shape=0 for linear ramps
    assert "<TEMPOENVEX" in text

    s_imp, _report = import_rpp(rpp_path)
    assert len(s_imp.playlist.sections.sections) == 1
    assert s_imp.playlist.sections.sections[0].name == "Verse"
    assert len(s_imp.playlist.markers.markers) == 1
    assert s_imp.playlist.markers.markers[0].name == "Fill"
    # Tempo points round-trip accurately
    pts = s_imp.timeline.tempo_points
    assert len(pts) >= 3
    assert math.isclose(pts[0][1], 120.0, abs_tol=0.1)
    assert math.isclose(pts[1][1], 140.0, abs_tol=0.1)
    assert math.isclose(pts[2][1], 100.0, abs_tol=0.1)


# ---------------------------------------------------------------------------
# Task 11 (dd3d738a): FXStage container "mix" & FXChain.add_stage validation
# ---------------------------------------------------------------------------


def test_task11_fx_stage_container_mix_and_add_stage_validation() -> None:
    # FXChain.add_stage rejects non-callables and strings
    with pytest.raises(TypeValidationError):
        FXChain().add_stage("not_callable")  # type: ignore[arg-type]
    with pytest.raises(TypeValidationError):
        FXChain().add_stage(12345)  # type: ignore[arg-type]

    # ParallelFX and AudioEffectRack support get_param / set_param / make_processor with "mix"
    chain_p = FXChain().parallel(
        [FXChain().gain(-6.0)],
        mix=0.5,
    )
    stage_p = chain_p._stages[0]
    assert math.isclose(stage_p.get_param("mix"), 0.5)
    stage_p.set_param("mix", 0.25)
    assert math.isclose(stage_p.get_param("mix"), 0.25)
    proc_p = stage_p.make_processor({"mix": 0.75})
    buf = AudioBuffer(np.full((2, 256), 0.5, dtype=np.float32), sample_rate=48000)
    out_p = proc_p(buf)
    assert out_p.data.shape == buf.data.shape

    rack = AudioEffectRack(
        chains=[EffectChain(name="A", fx=FXChain().gain(-3.0))],
        mix=0.4,
    )
    chain_r = FXChain().effect_rack(rack)
    stage_r = chain_r._stages[0]
    assert math.isclose(stage_r.get_param("mix"), 0.4)
    stage_r.set_param("mix", 0.8)
    assert math.isclose(stage_r.get_param("mix"), 0.8)
    proc_r = stage_r.make_processor({"mix": 0.6})
    out_r = proc_r(buf)
    assert out_r.data.shape == buf.data.shape
