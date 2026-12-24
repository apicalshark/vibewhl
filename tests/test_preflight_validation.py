"""Tests for Session.validate(), dry_run render, strict routing, eager FX checks, and Preset validation."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import dawdreamer as daw
import numpy as np
import pytest
from pydantic import ValidationError

from vibewhl import (
    SAMPLE_RATE,
    AudioBuffer,
    AutomationClip,
    AutomationLane,
    FXChain,
    ModulationRoute,
    NoteEvent,
    Pattern,
    Session,
    Synth,
    Timeline,
)
from vibewhl.assembly.session import ValidationReport
from vibewhl.core.automation import AutomationPoint
from vibewhl.core.buffer import validate_m4a_export_options
from vibewhl.core.modulation import LFO, EnvelopeFollower
from vibewhl.core.presets import FXStageSpec, Preset
from vibewhl.fx.chain import SUPPORTED_FX_STAGES
from vibewhl.fx.presets import build_fx_chain_from_preset
from vibewhl.fx.reverb import shimmer_reverb, supermassive_reverb


def _tone(seconds: float = 0.25, freq_hz: float = 220.0) -> AudioBuffer:
    n = round(seconds * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    wave = 0.25 * np.sin(2.0 * np.pi * freq_hz * t)
    return AudioBuffer(np.vstack([wave, wave]).astype(np.float32))


# ---------------------------------------------------------------------------
# 1. Session.validate() routing, sidechains, pattern instruments, modulations, cycles
# ---------------------------------------------------------------------------


def test_session_validate_detects_all_routing_and_graph_errors() -> None:
    s = Session(bpm=120.0, bars=2.0, title="broken_routes")
    s.add_aux("hall")
    s.add_bus("drums", output_bus="missing_parent", sends={"missing_bus_send": -6.0})
    # Track targeting unknown bus + sending to unknown bus
    s.add_track("kick", _tone(), bus="nonexistent_bus", sends={"missing_aux": -6.0})
    # Track routing main output directly to an Aux bus
    s.add_track("snare", _tone(), bus="hall")
    # Pattern track missing an instrument
    pat = Pattern(notes=[NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0)])
    s.add_track("melody", pattern=pat)
    # Sidechains: unknown target, unknown trigger, and bus-to-track sidechain
    s.add_sidechain(target="ghost_target", trigger="kick")
    s.add_sidechain(target="kick", trigger="ghost_trigger")
    s.add_sidechain(target="kick", trigger="drums")
    # Modulations: unknown send target, unknown trigger track, invalid target on track
    s.add_modulation("kick.send:ghost_send", LFO("sine", rate_hz=1.0))
    s.add_modulation(
        "kick.gain_db",
        EnvelopeFollower(),
        trigger="ghost_trigger_track",
    )
    s.add_track(
        "pad",
        _tone(),
        modulations=[ModulationRoute(target="pad.fx:0.cutoff", source=LFO("sine"))],
    )

    report = s.validate()
    assert isinstance(report, ValidationReport)
    assert not report.ok

    codes = {issue.code for issue in report.errors}
    assert "unknown_track_bus" in codes
    assert "aux_track_bus_target" in codes
    assert "unknown_track_send" in codes
    assert "unknown_bus_output" in codes
    assert "unknown_bus_send" in codes
    assert "missing_pattern_instrument" in codes
    assert "unknown_sidechain_target" in codes
    assert "unknown_sidechain_trigger" in codes
    assert "unknown_modulation_send_target" in codes
    assert "unknown_modulation_trigger" in codes
    assert "invalid_modulation_target" in codes

    # Every error carries structured severity, code, location, message, and fix hint
    for issue in report.errors:
        assert issue.severity == "error"
        assert issue.code
        assert issue.location
        assert issue.message
        assert issue.hint

    # Serialization helpers include ok and issues
    as_dict = report.to_dict()
    assert as_dict["ok"] is False
    assert len(as_dict["issues"]) == len(report.issues)
    assert json.loads(report.to_json())["ok"] is False
    assert "Session validation failed" in report.summary()


def test_session_validate_detects_bus_cycles_and_automation_clip_errors() -> None:
    s = Session(bpm=120.0, bars=2.0)
    s.add_bus("a", output_bus="b")
    s.add_bus("b", output_bus="a")
    s.add_bus("self_loop", output_bus="self_loop")
    s.add_track("lead", _tone())
    s.add_clip(
        "lead",
        AutomationClip(
            target="lead.send:missing_reverb",
            lane=AutomationLane(
                points=[AutomationPoint(beat=0.0, value=-6.0)],
            ),
            start_beat=0.0,
            length_beats=4.0,
        ),
    )

    report = s.validate()
    assert not report.ok
    codes = {i.code for i in report.errors}
    assert "bus_routing_cycle" in codes
    assert "unknown_modulation_send_target" in codes


def test_session_order_independence_add_track_before_add_bus(tmp_path: Path) -> None:
    """Tracks may be added before their target buses; validation runs at validate()/render()."""
    s = Session(bpm=120.0, bars=1.0)
    s.add_track("kick", _tone(1.0), bus="drums", sends={"hall": -12.0})
    s.add_bus("drums")
    s.add_aux("hall", fx=FXChain().reverb(mix=0.3))

    report = s.validate()
    assert report.ok
    assert report.errors == []

    bundle = s.render(tmp_path / "out", target_lufs=-14.0)
    assert bundle.mix_path.exists()
    assert "kick" in bundle.stems


def test_session_validate_and_dry_run_do_not_compile_faust_or_write_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _forbid_render_engine(*_args: object, **_kwargs: object) -> object:
        raise AssertionError(
            "Faust/DawDreamer RenderEngine must not run during validate/dry_run"
        )

    def _forbid_param_defaults(self: object) -> dict[str, float]:
        raise AssertionError(
            "Synth.parameter_defaults() must not compile Faust during validate"
        )

    monkeypatch.setattr(daw, "RenderEngine", _forbid_render_engine)
    monkeypatch.setattr(Synth, "parameter_defaults", _forbid_param_defaults)

    fx_called = False

    def _spy_fx(buf: AudioBuffer) -> AudioBuffer:
        nonlocal fx_called
        fx_called = True
        return buf

    s = Session(bpm=120.0, bars=2.0)
    pat = Pattern(notes=[NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0)])
    s.add_track(
        "lead",
        instrument=Synth("supersaw"),
        pattern=pat,
        fx=FXChain().add_stage(_spy_fx, name="spy"),
        modulations=[
            ModulationRoute(target="lead.synth:cutoff", source=LFO("sine")),
        ],
    )

    out_dir = tmp_path / "should_not_exist"
    val_report = s.validate()
    assert val_report.ok

    dry_report = s.render(out_dir, dry_run=True)
    assert isinstance(dry_report, ValidationReport)
    assert dry_report.ok
    assert not fx_called
    assert not out_dir.exists()


def test_session_inspect_preserves_existing_keys() -> None:
    s = Session(bpm=124.0, bars=2.0, title="inspect_compat")
    s.add_bus("drums")
    s.add_track("kick", _tone(), bus="drums")
    info = s.inspect()
    for key in (
        "title",
        "bpm",
        "bars",
        "beats_per_bar",
        "duration_seconds",
        "tempo_points",
        "total_samples",
        "timeline",
        "meter_map",
        "tuning_system",
        "tracks",
        "buses",
        "sidechains",
        "modulations",
        "master_fx_stages",
        "post_master_fx_stages",
        "playlist",
    ):
        assert key in info


# ---------------------------------------------------------------------------
# 2. Export preflight (ffmpeg / bitrate / codec) and fail-fast render()
# ---------------------------------------------------------------------------


def test_validate_m4a_export_options_and_session_render_fail_before_dsp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(ValueError, match="bitrate"):
        validate_m4a_export_options(bitrate="-bad")
    with pytest.raises(ValueError, match="codec"):
        validate_m4a_export_options(codec="-bad")

    monkeypatch.setattr(shutil, "which", lambda _name: None)
    with pytest.raises(RuntimeError, match="ffmpeg"):
        validate_m4a_export_options()

    fx_ran = False
    master_ran = False

    def _spy_fx(buf: AudioBuffer) -> AudioBuffer:
        nonlocal fx_ran
        fx_ran = True
        return buf

    import vibewhl.assembly.session as session_mod

    def _spy_master(*_args: object, **_kwargs: object) -> AudioBuffer:
        nonlocal master_ran
        master_ran = True
        return _tone()

    monkeypatch.setattr(session_mod, "master_bus", _spy_master)

    s = Session(bpm=120.0, bars=1.0)
    s.add_track("tone", _tone(1.0), fx=FXChain().add_stage(_spy_fx, name="spy"))

    report = s.validate(export_m4a=True)
    assert not report.ok
    assert [e.code for e in report.errors] == ["missing_ffmpeg"]

    out_dir = tmp_path / "no_ffmpeg_out"
    with pytest.raises(RuntimeError, match="ffmpeg"):
        s.render(out_dir, export_m4a=True)

    assert not fx_ran, "Track FX must not run when ffmpeg preflight fails"
    assert not master_ran, "master_bus must not run when ffmpeg preflight fails"
    assert not out_dir.exists(), "out_dir must not be created when preflight fails"


def test_session_render_rejects_broken_routes_before_dsp(tmp_path: Path) -> None:
    fx_ran = False

    def _spy_fx(buf: AudioBuffer) -> AudioBuffer:
        nonlocal fx_ran
        fx_ran = True
        return buf

    s = Session(bpm=120.0, bars=1.0)
    s.add_track(
        "kick",
        _tone(1.0),
        bus="missing_bus",
        fx=FXChain().add_stage(_spy_fx, name="spy"),
    )

    out_dir = tmp_path / "broken_out"
    with pytest.raises(ValueError, match="unknown_track_bus"):
        s.render(out_dir)

    assert not fx_ran
    assert not out_dir.exists()


# ---------------------------------------------------------------------------
# 3. Eager FXChain builder validation & strict shimmer_reverb presets
# ---------------------------------------------------------------------------


def test_fxchain_builders_validate_eagerly_at_build_time() -> None:
    tl = Timeline(bpm=120.0)
    lane = AutomationLane(points=[AutomationPoint(beat=0.0, value=500.0)])

    # 1. convolution_reverb: unknown preset
    with pytest.raises(ValueError, match="Unknown reverb preset"):
        FXChain().convolution_reverb(preset="nonexistent_room")

    # 2. convolution_reverb: missing IR file
    with pytest.raises(FileNotFoundError, match="Impulse response file not found"):
        FXChain().convolution_reverb(ir_path="/nonexistent/path/to/ir.wav")

    # 3. convolution_reverb: unknown IR registry name
    with pytest.raises(ValueError, match="Unknown IR name"):
        FXChain().convolution_reverb(ir_name="nonexistent-ir-name")

    # 4. resonant_filter: invalid mode
    with pytest.raises(ValueError, match="Unknown filter mode"):
        FXChain().resonant_filter(mode="notch")  # type: ignore[arg-type]

    # 5. waveshaper: invalid mode
    with pytest.raises(ValueError, match="Unknown waveshaper mode"):
        FXChain().waveshaper(mode="cubic")  # type: ignore[arg-type]

    # 6. optical_leveler: invalid mode
    with pytest.raises(ValueError, match="optical_leveler mode"):
        FXChain().optical_leveler(mode="squash")  # type: ignore[arg-type]

    # 7. multiband_saturator: invalid style
    with pytest.raises(ValueError, match="Unknown multiband_saturator style"):
        FXChain().multiband_saturator(style="bitcrush")  # type: ignore[arg-type]

    # 8. multiband_saturator: non-ascending crossover frequencies
    with pytest.raises(ValueError, match="strictly ascending"):
        FXChain().multiband_saturator(crossover_hz=(800.0, 200.0, 4000.0))

    # 9. multiband_saturator: wrong crossover count
    with pytest.raises(ValueError, match="exactly 3 crossover"):
        FXChain().multiband_saturator(crossover_hz=(120.0, 800.0))

    # 10. shimmer_reverb & supermassive_reverb: invalid preset
    with pytest.raises(ValueError, match="Unknown shimmer_reverb preset"):
        FXChain().shimmer_reverb(preset="unknown_shimmer")
    with pytest.raises(ValueError, match="Unknown shimmer_reverb preset"):
        FXChain().supermassive_reverb(preset="unknown_super")

    # 11. hard_cut: cut_beat without timeline, or neither cut_sec nor cut_beat
    with pytest.raises(ValueError, match="timeline"):
        FXChain().hard_cut(cut_beat=4.0)
    with pytest.raises(ValueError, match="cut_sec or cut_beat"):
        FXChain().hard_cut()

    # 12. tape_stop: beat timing without timeline, or non-positive duration
    with pytest.raises(ValueError, match="timeline"):
        FXChain().tape_stop(start_beat=2.0, duration_beats=1.0)
    with pytest.raises(ValueError, match="duration_sec"):
        FXChain().tape_stop(start_sec=0.5, duration_sec=0.0)

    # 13. automated_filter / auto_pan / trance_gate / stutter_glitch
    with pytest.raises(ValueError, match="Unknown automated_filter mode"):
        FXChain().automated_filter(mode="notch", cutoff_lane=lane, timeline=tl)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unknown note value"):
        FXChain().auto_pan(note="7n")
    with pytest.raises(ValueError, match="Unknown note value"):
        FXChain().trance_gate(bpm=120.0, note="7n")
    with pytest.raises(ValueError, match="Unknown note value"):
        FXChain().stutter_glitch(
            start_beat=0.0, duration_beats=1.0, timeline=tl, slice_note="7n"
        )


def test_shimmer_reverb_rejects_unknown_preset_directly() -> None:
    for buf in (_tone(0.05), AudioBuffer.silence(1024), AudioBuffer.silence(0)):
        with pytest.raises(ValueError, match="Valid:.*shimmer.*supermassive"):
            shimmer_reverb(buf, preset="unknown")
        with pytest.raises(ValueError, match="Valid:.*shimmer.*supermassive"):
            supermassive_reverb(buf, preset="unknown")


# ---------------------------------------------------------------------------
# 4. Preset & FXStageSpec validation
# ---------------------------------------------------------------------------


def test_preset_json_validation_rejects_unknown_stages_and_invalid_params(
    tmp_path: Path,
) -> None:
    assert "resonant_filter" in SUPPORTED_FX_STAGES
    assert "process" not in SUPPORTED_FX_STAGES

    # Unknown FX stage name
    unknown_stage_json = json.dumps(
        {
            "name": "bad_stage",
            "kind": "fx_chain",
            "effects": [{"type": "nonexistent_fx_stage", "params": {}}],
        }
    )
    with pytest.raises(ValidationError, match="Unknown FXChain stage"):
        Preset.model_validate_json(unknown_stage_json)

    # Non-stage FXChain method (e.g. 'process') must be rejected
    non_stage_json = json.dumps(
        {
            "name": "bad_method",
            "kind": "fx_chain",
            "effects": [{"type": "process", "params": {}}],
        }
    )
    with pytest.raises(ValidationError, match="Unknown FXChain stage"):
        Preset.model_validate_json(non_stage_json)

    # Invalid parameter value (mode)
    bad_mode_json = json.dumps(
        {
            "name": "bad_mode",
            "kind": "fx_chain",
            "effects": [
                {"type": "resonant_filter", "params": {"mode": "invalid_mode"}}
            ],
        }
    )
    with pytest.raises(ValidationError, match="Unknown filter mode"):
        Preset.model_validate_json(bad_mode_json)

    # Unknown keyword argument
    bad_kwarg_json = json.dumps(
        {
            "name": "bad_kwarg",
            "kind": "fx_chain",
            "effects": [{"type": "waveshaper", "params": {"nonexistent_param": 1.0}}],
        }
    )
    with pytest.raises(ValidationError, match="Invalid parameters"):
        Preset.model_validate_json(bad_kwarg_json)

    # Disallowed ir_path in convolution_reverb preset must be rejected at parse time
    # for both existing and missing paths without probing the filesystem.
    existing_ir = tmp_path / "canary_ir.wav"
    existing_ir.write_bytes(b"not-an-ir")
    missing_ir = tmp_path / "definitely_missing_ir.wav"
    for canary in (existing_ir, missing_ir):
        bad_ir_json = json.dumps(
            {
                "name": "bad_ir",
                "kind": "fx_chain",
                "effects": [
                    {
                        "type": "convolution_reverb",
                        "params": {"ir_path": str(canary)},
                    }
                ],
            }
        )
        with pytest.raises(ValidationError) as exc_info:
            Preset.model_validate_json(bad_ir_json)
        assert "ir_path" in str(exc_info.value)
        assert "Impulse response file not found" not in str(exc_info.value)

    # Nested parallel branches must also reject convolution_reverb ir_path at parse time.
    nested_ir_json = json.dumps(
        {
            "name": "bad_parallel_ir",
            "kind": "fx_chain",
            "effects": [
                {
                    "type": "parallel",
                    "params": {
                        "chains": [
                            [
                                {
                                    "type": "convolution_reverb",
                                    "params": {"ir_path": str(missing_ir)},
                                }
                            ]
                        ]
                    },
                }
            ],
        }
    )
    with pytest.raises(ValidationError) as exc_info:
        Preset.model_validate_json(nested_ir_json)
    assert "ir_path" in str(exc_info.value)
    assert "Impulse response file not found" not in str(exc_info.value)

    # Valid preset still validates and builds cleanly
    valid_json = json.dumps(
        {
            "name": "good_chain",
            "kind": "fx_chain",
            "effects": [
                {"type": "highpass", "params": {"cutoff_hz": 100.0}},
                {
                    "type": "resonant_filter",
                    "params": {"mode": "lowpass", "cutoff_hz": 1800.0},
                },
                {"type": "waveshaper", "params": {"mode": "tanh", "drive": 0.4}},
                {"type": "optical_leveler", "params": {"mode": "compress"}},
                {
                    "type": "multiband_saturator",
                    "params": {"style": "tube", "crossover_hz": [120, 800, 4000]},
                },
                {"type": "shimmer_reverb", "params": {"preset": "shimmer"}},
            ],
        }
    )
    preset = Preset.model_validate_json(valid_json)
    chain = build_fx_chain_from_preset(preset)
    assert len(chain) == 6

    # Mutated / model_construct FXStageSpec still caught by build_fx_chain_from_preset
    unvalidated = Preset.model_construct(
        name="bypassed",
        kind="fx_chain",
        effects=[FXStageSpec.model_construct(type="process", params={})],
    )
    with pytest.raises(ValueError, match="Unknown.*FXChain stage"):
        build_fx_chain_from_preset(unvalidated)


# ---------------------------------------------------------------------------
# 5. Unified preflight validation across exports, chains, racks, and samplers
# ---------------------------------------------------------------------------


def test_dry_run_and_validate_catch_export_curve_metadata_and_m4a_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vibewhl.core.export import ExportConfig, ExportFormat

    s = Session(bpm=120.0, bars=1.0, title="export_probe")
    s.add_track("tone", _tone(0.5))

    out_dir = tmp_path / "should_not_exist"
    dry_report = s.render(
        out_dir,
        dry_run=True,
        report_curve_mode="bogus_mode",  # type: ignore[arg-type]
        clip_guard="bogus_guard",  # type: ignore[arg-type]
        dither="bogus_dither",  # type: ignore[arg-type]
        metadata={"unknown_key": "value"},
        exports=[
            ExportConfig(format=ExportFormat.WAV, filename="dup.wav"),
            ExportConfig(format=ExportFormat.WAV, filename="dup.wav"),
            ExportConfig(format=ExportFormat.M4A, quality="320k"),
        ],
        m4a_codec="-bad_codec",
    )
    assert isinstance(dry_report, ValidationReport)
    assert not dry_report.ok
    assert not out_dir.exists()

    codes = {e.code for e in dry_report.errors}
    assert "invalid_report_curve_mode" in codes
    assert "invalid_clip_guard" in codes
    assert "invalid_dither_mode" in codes
    assert "invalid_export_metadata" in codes
    assert "invalid_export_plan" in codes
    assert "invalid_m4a_export_option" in codes
    for issue in dry_report.errors:
        assert issue.code and issue.location and issue.message and issue.hint

    # ExportFormat.M4A inside exports also checks ffmpeg availability even when export_m4a=False
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    m4a_report = s.render(
        out_dir,
        dry_run=True,
        exports=[ExportConfig(format=ExportFormat.M4A, quality="256k")],
    )
    assert isinstance(m4a_report, ValidationReport)
    assert not m4a_report.ok
    assert [e.code for e in m4a_report.errors] == ["missing_ffmpeg"]
    with pytest.raises(RuntimeError, match="ffmpeg"):
        s.render(
            out_dir,
            exports=[ExportConfig(format=ExportFormat.M4A, quality="256k")],
        )
    assert not out_dir.exists()


def test_validate_rejects_invalid_master_chain_and_post_master_fx_types(
    tmp_path: Path,
) -> None:
    s = Session(bpm=120.0, bars=1.0)
    s.add_track("tone", _tone(0.5))

    rep = s.validate(
        master_chain="not_a_chain",  # type: ignore[arg-type]
        post_master_fx=12345,  # type: ignore[arg-type]
    )
    assert not rep.ok
    by_loc = {e.location: e for e in rep.errors}
    assert "master_chain" in by_loc
    assert by_loc["master_chain"].code == "invalid_master_chain"
    assert by_loc["master_chain"].hint
    assert "post_master_fx" in by_loc
    assert by_loc["post_master_fx"].code == "invalid_post_master_fx"

    out_dir = tmp_path / "bad_master"
    with pytest.raises(ValueError, match="invalid_master_chain"):
        s.render(out_dir, master_chain="not_a_chain")  # type: ignore[arg-type]
    assert not out_dir.exists()


def test_validate_catches_mutated_midi_fx_stage_params_on_track_and_clip() -> None:
    from vibewhl.core.midi_fx import MidiFXChain
    from vibewhl.core.playlist import PatternClip

    s = Session(bpm=120.0, bars=1.0)
    pat = Pattern(notes=[NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0)])

    track_midi = MidiFXChain().arpeggiator(mode="up")
    track_midi.stages[0].params["mode"] = "bogus_mode"

    clip_midi = MidiFXChain().scale_quantizer(
        key="C", mode="major", direction="nearest"
    )
    clip_midi.stages[0].params["direction"] = "sideways"

    s.add_track(
        "lead",
        instrument=Synth("supersaw"),
        midi_fx=track_midi,
    )
    s.add_clip(
        "lead",
        PatternClip(pattern=pat, start_beat=0.0, midi_fx=clip_midi),
    )

    rep = s.validate()
    assert not rep.ok
    assert any(
        e.code == "invalid_midi_fx_param"
        and "track:lead.midi_fx" in e.location
        and "up_down" in e.hint
        for e in rep.errors
    )
    assert any(
        e.code == "invalid_midi_fx_param"
        and "track:lead.clips[0].midi_fx" in e.location
        and "nearest" in e.hint
        for e in rep.errors
    )


def test_validate_catches_mutated_fx_stages_racks_and_nested_chains() -> None:
    from vibewhl.fx.chain import ParallelFX
    from vibewhl.fx.modular import FrequencySplitFX, MidSideFX

    assert "validate" not in SUPPORTED_FX_STAGES

    # 1. Mutated lambda-wrapped haas_delay on track FX
    track_fx = FXChain().haas_delay(delay_ms=12.0)
    track_fx.set_stage_param(0, "delay_ms", 999.0)

    # 2. Mutated FrequencySplitFX crossovers on bus FX
    split_fx = FrequencySplitFX([200.0, 2000.0])
    split_fx._crossovers = [2000.0, 200.0]
    bus_fx = FXChain().add_stage(split_fx, name="split")

    # 3. Mutated nested chain inside MidSideFX on master_fx
    bad_side = FXChain().haas_delay(delay_ms=10.0, channel="center")  # type: ignore[arg-type]
    ms_fx = MidSideFX(mid_chain=None, side_chain=bad_side)

    # 4. Mutated ParallelFX weights on master_chain
    par_fx = ParallelFX([FXChain(), None], weights=[0.5, 0.5])
    par_fx.weights = [0.5]  # length mismatch

    # 5. Mutated tape_warmth oversample on post_master_fx
    post_fx = FXChain().tape_warmth(warmth=0.3, oversample=4)
    post_fx.set_stage_param(0, "oversample", 99)

    s = Session(bpm=120.0, bars=1.0, master_fx=FXChain().add_stage(ms_fx, name="ms"))
    s.add_bus("drums", fx=bus_fx)
    s.add_track("kick", _tone(0.5), bus="drums", fx=track_fx)

    rep = s.validate(
        master_chain=FXChain().add_stage(par_fx, name="par"),
        post_master_fx=post_fx,
    )
    assert not rep.ok
    locs = {e.location for e in rep.errors}
    codes = {e.code for e in rep.errors}

    assert any(loc.startswith("track:kick.fx") for loc in locs)
    assert any(
        loc.startswith("bus:drums.fx") and loc.endswith(".crossovers") for loc in locs
    )
    assert any(loc.startswith("master_fx") and "side_chain" in loc for loc in locs)
    assert any(
        loc.startswith("master_chain") and loc.endswith(".weights") for loc in locs
    )
    assert any(
        loc.startswith("post_master_fx") and loc.endswith(".oversample") for loc in locs
    )
    assert "invalid_fx_stage_param" in codes
    assert "invalid_frequency_split_crossovers" in codes
    assert "invalid_parallel_weights" in codes


def test_validate_flags_empty_multizone_sampler_on_live_pattern_track(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vibewhl.instruments.sampler import MultiZoneSampler

    # Ensure zero Faust compilation during validate
    def _forbid_render_engine(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("RenderEngine must not be called during validate()")

    monkeypatch.setattr(daw, "RenderEngine", _forbid_render_engine)

    sampler = MultiZoneSampler([])
    direct_issues = sampler.validate()
    assert len(direct_issues) == 1
    assert direct_issues[0].code == "empty_sampler_zones"
    assert direct_issues[0].hint

    s = Session(bpm=120.0, bars=1.0)
    pat = Pattern(notes=[NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0)])
    s.add_track("keys", instrument=sampler, pattern=pat)

    rep = s.validate()
    assert any(
        i.code == "empty_sampler_zones" and i.location == "track:keys.instrument.zones"
        for i in rep.issues
    )
    dry_rep = s.render(dry_run=True)
    assert any(i.code == "empty_sampler_zones" for i in dry_rep.issues)
