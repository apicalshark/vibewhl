"""Tests for MIDI I/O, JSON presets, and full Session integration with built-in features."""

from __future__ import annotations

from pathlib import Path

from vibewhl import DrumKit, FXChain, NoteEvent, Session, Synth, Timeline
from vibewhl.assembly.presets import build_instrument_from_preset
from vibewhl.core.midi_io import export_midi, import_midi
from vibewhl.core.presets import (
    FXStageSpec,
    NoteSpec,
    Preset,
    load_preset,
    notes_from_preset,
    save_preset,
)
from vibewhl.fx.presets import build_fx_chain_from_preset
from vibewhl.instruments.wavetable import WavetableSynth


def test_midi_export_and_import_roundtrip(tmp_path: Path) -> None:
    melody = [
        NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=100),
        NoteEvent(pitch=64, start_beat=1.0, duration_beats=0.5, velocity=90),
        NoteEvent(pitch=67, start_beat=1.5, duration_beats=1.5, velocity=110),
    ]
    drums = [
        NoteEvent(
            pitch=36, start_beat=0.0, duration_beats=0.5, velocity=120, channel=9
        ),
        NoteEvent(
            pitch=38, start_beat=1.0, duration_beats=0.5, velocity=115, channel=9
        ),
    ]
    mid_path = export_midi(
        {"melody": melody, "drums": drums}, tmp_path / "song.mid", bpm=128.0
    )
    assert mid_path.exists()

    parsed = import_midi(mid_path)
    assert abs(parsed.bpm - 128.0) < 0.2
    assert set(parsed.tracks) == {"melody", "drums"}
    assert len(parsed.tracks["melody"]) == 3
    assert parsed.tracks["melody"][0].pitch == 60
    assert parsed.tracks["drums"][1].channel == 9


def test_json_preset_roundtrip_and_rebuild(tmp_path: Path) -> None:
    preset = Preset(
        name="Lofi Keys Strip",
        kind="synth",
        tags=["lofi", "keys"],
        instrument="epiano",
        effects=[
            FXStageSpec(type="lofi", params={"wow": 0.4, "tone": 0.5, "noise": 0.15}),
            FXStageSpec(type="lomm", params={"mix": 0.35}),
        ],
        notes=[
            NoteSpec(pitch=60, start_beat=0.0, duration_beats=2.0, velocity=95),
            NoteSpec(pitch=64, start_beat=0.0, duration_beats=2.0, velocity=90),
        ],
    )
    saved = save_preset(preset, tmp_path / "lofi_keys.json")
    loaded = load_preset(saved)
    assert loaded.name == "Lofi Keys Strip"

    inst = build_instrument_from_preset(loaded)
    fx = build_fx_chain_from_preset(loaded)
    notes = notes_from_preset(loaded)
    buf = fx(inst.render(notes, timeline=Timeline(bpm=100.0), duration_beats=2.0))
    assert buf.peak_dbfs() > -30.0


def test_end_to_end_session_with_sample_and_vibe_daw_stack(tmp_path: Path) -> None:
    sess = Session(bpm=124.0, bars=2)
    kit = DrumKit(
        {
            36: "drumsynth/misc/neo808",
            38: "b-snare-trap",
            42: "drums/hihat_closed01",
        }
    )
    sess.add_track(
        "drums",
        kit.render(
            [
                NoteEvent(pitch=36, start_beat=0.0, duration_beats=0.5, velocity=115),
                NoteEvent(pitch=42, start_beat=0.5, duration_beats=0.25, velocity=85),
                NoteEvent(pitch=38, start_beat=1.0, duration_beats=0.5, velocity=110),
                NoteEvent(pitch=36, start_beat=2.0, duration_beats=0.5, velocity=115),
                NoteEvent(pitch=38, start_beat=3.0, duration_beats=0.5, velocity=110),
            ],
            timeline=sess.timeline,
            duration_beats=8.0,
        ),
        fx=FXChain().bass_booster(gain_db=3.0).lomm(mix=0.3),
    )
    sess.add_track(
        "wt_chords",
        WavetableSynth("moog", wavetable_b="saw", morph=0.35).render(
            [
                NoteEvent(pitch=48, start_beat=0.0, duration_beats=4.0, velocity=95),
                NoteEvent(pitch=55, start_beat=0.0, duration_beats=4.0, velocity=90),
                NoteEvent(pitch=60, start_beat=4.0, duration_beats=4.0, velocity=95),
            ],
            timeline=sess.timeline,
            duration_beats=8.0,
        ),
        fx=FXChain().lofi(wow=0.25, noise=0.1).tempo_delay("8n.", bpm=124.0, mix=0.2),
    )
    sess.add_track(
        "lead",
        Synth("triple_osc").render(
            [
                NoteEvent(pitch=72, start_beat=0.0, duration_beats=2.0, velocity=95),
                NoteEvent(pitch=74, start_beat=2.0, duration_beats=2.0, velocity=95),
            ],
            timeline=sess.timeline,
            duration_beats=8.0,
        ),
        trim_db=-6.0,
    )
    bundle = sess.render(tmp_path / "render", target_lufs=-14.0)
    assert bundle.mix_path.exists()

    import numpy as np
    import pyloudnorm as pyln

    from vibewhl import SAMPLE_RATE, measure_true_peak_dbtp

    lufs = float(
        pyln.Meter(SAMPLE_RATE).integrated_loudness(
            bundle.mix.to_frames_channels().astype(np.float64)
        )
    )
    assert abs(lufs - (-14.0)) <= 0.35
    assert measure_true_peak_dbtp(bundle.mix) <= -0.95


def test_midi_import_preserves_stepwise_tempo_and_playback_timing(
    tmp_path: Path,
) -> None:
    import mido
    import pytest

    tpb = 480
    mid = mido.MidiFile(type=1, ticks_per_beat=tpb)
    meta = mido.MidiTrack()
    meta.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(120.0), time=0))
    meta.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(60.0), time=4 * tpb))
    meta.append(
        mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(150.0), time=2 * tpb)
    )
    meta.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(meta)

    notes_tr = mido.MidiTrack()
    notes_tr.append(mido.MetaMessage("track_name", name="lead", time=0))
    notes_tr.append(mido.Message("note_on", channel=0, note=60, velocity=100, time=0))
    notes_tr.append(
        mido.Message("note_off", channel=0, note=60, velocity=0, time=8 * tpb)
    )
    notes_tr.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(notes_tr)

    mid_path = tmp_path / "stepwise.mid"
    mid.save(str(mid_path))

    parsed = import_midi(mid_path)
    assert parsed.bpm == pytest.approx(120.0, abs=0.1)
    assert len(parsed.tempo_points) == 5
    beats = [b for b, _ in parsed.tempo_points]
    bpms = [t for _, t in parsed.tempo_points]
    assert beats == [0.0, 4.0, 4.0, 6.0, 6.0]
    assert bpms == pytest.approx([120.0, 120.0, 60.0, 60.0, 150.0], abs=0.1)

    tl = parsed.to_timeline()
    # 0..4 @ 120 BPM = 2.0s; 4..6 @ 60 BPM = 2.0s; 6..8 @ 150 BPM = 0.8s
    assert tl.beats_to_seconds(2.0) == pytest.approx(1.0, abs=1e-3)
    assert tl.beats_to_seconds(4.0) == pytest.approx(2.0, abs=1e-3)
    assert tl.beats_to_seconds(6.0) == pytest.approx(4.0, abs=1e-3)
    assert tl.beats_to_seconds(8.0) == pytest.approx(4.8, abs=1e-3)
    assert tl.beats_to_seconds(8.0) == pytest.approx(mid.length, abs=1e-3)


def test_midi_export_approximates_linear_tempo_ramp_and_step_roundtrip(
    tmp_path: Path,
) -> None:
    import mido
    import pytest

    ramp_points = [(0.0, 120.0), (4.0, 60.0)]
    tl = Timeline(bpm=120.0, tempo_points=ramp_points)
    notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=8.0, velocity=100)]

    ramp_path = export_midi(
        {"lead": notes},
        tmp_path / "ramp.mid",
        bpm=120.0,
        tempo_points=ramp_points,
        tempo_step_beats=0.25,
    )
    mid = mido.MidiFile(str(ramp_path))
    tempo_msgs = [
        msg for msg in mid.tracks[0] if msg.is_meta and msg.type == "set_tempo"
    ]
    # 0.0, 0.25, ..., 4.0 -> 17 discrete tempo events
    assert len(tempo_msgs) == 17
    assert mido.tempo2bpm(tempo_msgs[0].tempo) == pytest.approx(120.0, abs=0.1)
    assert mido.tempo2bpm(tempo_msgs[-1].tempo) == pytest.approx(60.0, abs=0.1)

    # Playback duration of the 8-beat note in MIDI approximates the exact integral
    expected_sec = tl.beats_to_seconds(8.0)
    assert mid.length == pytest.approx(expected_sec, abs=0.08)

    reimported = import_midi(ramp_path)
    assert reimported.to_timeline().beats_to_seconds(8.0) == pytest.approx(
        expected_sec, abs=0.08
    )

    # Stepwise tempo_points round-trip preserves exact timing
    step_points = [(0.0, 120.0), (4.0, 120.0), (4.0, 90.0)]
    step_path = export_midi(
        {"lead": notes},
        tmp_path / "steps.mid",
        bpm=120.0,
        tempo_points=step_points,
    )
    step_parsed = import_midi(step_path)
    assert [b for b, _ in step_parsed.tempo_points] == [0.0, 4.0, 4.0]
    assert [t for _, t in step_parsed.tempo_points] == pytest.approx(
        [120.0, 120.0, 90.0], abs=0.1
    )
    assert step_parsed.to_timeline().beats_to_seconds(8.0) == pytest.approx(
        Timeline(bpm=120.0, tempo_points=step_points).beats_to_seconds(8.0),
        abs=1e-3,
    )


def test_midi_high_tempo_roundtrip_and_representability(tmp_path: Path) -> None:
    import mido
    import pytest

    notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=8.0, velocity=100)]

    # Constant high tempo above 400 BPM is preserved without clamping
    high_const_path = export_midi(
        {"lead": notes}, tmp_path / "high_const.mid", bpm=480.0
    )
    parsed_const = import_midi(high_const_path)
    assert parsed_const.bpm == pytest.approx(480.0, abs=0.1)
    tl_const = parsed_const.to_timeline()
    assert tl_const.bpm == pytest.approx(480.0, abs=0.1)
    # 8 beats @ 480 BPM = 1.0s
    assert tl_const.beats_to_seconds(8.0) == pytest.approx(1.0, abs=1e-3)

    # Stepwise tempo points above 400 BPM round-trip and convert cleanly to Timeline
    high_steps = [(0.0, 480.0), (4.0, 480.0), (4.0, 600.0)]
    high_step_path = export_midi(
        {"lead": notes},
        tmp_path / "high_steps.mid",
        bpm=480.0,
        tempo_points=high_steps,
    )
    mid_steps = mido.MidiFile(str(high_step_path))
    parsed_steps = import_midi(high_step_path)
    assert parsed_steps.bpm == pytest.approx(480.0, abs=0.1)
    assert [t for _, t in parsed_steps.tempo_points] == pytest.approx(
        [480.0, 480.0, 600.0], abs=0.1
    )
    tl_steps = parsed_steps.to_timeline()
    # 4 beats @ 480 BPM (0.5s) + 4 beats @ 600 BPM (0.4s) = 0.9s
    assert tl_steps.beats_to_seconds(8.0) == pytest.approx(0.9, abs=1e-3)
    assert tl_steps.beats_to_seconds(8.0) == pytest.approx(mid_steps.length, abs=1e-3)

    # Unrepresentable MIDI tempos raise ValueError instead of silently clamping or overflowing
    for invalid_bpm in (
        0.0,
        -60.0,
        1.0,
        1e-308,
        200_000_000.0,
        float("nan"),
        float("inf"),
    ):
        with pytest.raises(ValueError):
            export_midi({"lead": notes}, tmp_path / "invalid.mid", bpm=invalid_bpm)


def test_midi_review_edge_cases(tmp_path: Path) -> None:
    import mido
    import pytest

    from vibewhl.instruments.soundfont import SoundFont

    # 1. Slow-end adjacent MIDI tempo steps (diff < 1e-6 BPM) are preserved on import
    tpb = 480
    mid = mido.MidiFile(type=1, ticks_per_beat=tpb)
    meta = mido.MidiTrack()
    meta.append(mido.MetaMessage("time_signature", numerator=21, denominator=4, time=0))
    meta.append(mido.MetaMessage("set_tempo", tempo=0xFFFFFF, time=0))
    meta.append(mido.MetaMessage("set_tempo", tempo=0xFFFFFE, time=4 * tpb))
    meta.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(meta)

    tr = mido.MidiTrack()
    tr.append(mido.Message("note_on", channel=0, note=60, velocity=100, time=0))
    tr.append(mido.Message("note_off", channel=0, note=60, velocity=0, time=8 * tpb))
    tr.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(tr)

    slow_path = tmp_path / "slow_and_21_4.mid"
    mid.save(str(slow_path))

    parsed = import_midi(slow_path)
    assert parsed.beats_per_bar == 21
    assert len(parsed.tempo_points) == 3
    assert parsed.tempo_points[0][1] == mido.tempo2bpm(0xFFFFFF)
    assert parsed.tempo_points[2][1] == mido.tempo2bpm(0xFFFFFE)
    # 2. MidiData.to_timeline() accepts valid MIDI numerators > 16
    tl = parsed.to_timeline()
    assert tl.beats_per_bar == 21
    assert tl.beats_to_seconds(8.0) == pytest.approx(mid.length, abs=1e-4)

    # 3. Unbounded long tempo ramps fail fast with ValueError
    notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=4.0, velocity=100)]
    with pytest.raises(ValueError, match="exceeds maximum"):
        export_midi(
            {"lead": notes},
            tmp_path / "huge_ramp.mid",
            bpm=120.0,
            tempo_points=[(0.0, 120.0), (1e9, 60.0)],
            tempo_step_beats=0.25,
        )

    # 4. Same-sample note endpoints at extreme BPM emit note-on before note-off
    fast_tl = Timeline(bpm=60_000_000.0)
    sf = SoundFont.__new__(SoundFont)
    events = sf._build_events(
        [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.01, velocity=100)],
        fast_tl,
        total_samples=4800,
    )
    assert len(events) == 2
    assert events[0][2] == "on"
    assert events[1][2] == "off"
    assert events[1][0] > events[0][0]

    # 5. Cached binary-search Timeline matches direct calculation on large stepwise tempo maps
    big_steps: list[tuple[float, float]] = [(0.0, 120.0)]
    for i in range(1, 500):
        b = float(i)
        prev_bpm = 120.0 if (i - 1) % 2 == 0 else 60.0
        next_bpm = 120.0 if i % 2 == 0 else 60.0
        big_steps.append((b, prev_bpm))
        big_steps.append((b, next_bpm))
    big_tl = Timeline(bpm=120.0, tempo_points=big_steps)
    # 250 beats @ 120 BPM (0.5s) + 250 beats @ 60 BPM (1.0s) = 375.0s
    assert big_tl.beats_to_seconds(500.0) == pytest.approx(375.0, abs=1e-6)
    assert big_tl.beats_to_seconds(2.0) == pytest.approx(1.5, abs=1e-6)


def test_build_fx_chain_from_preset_enforces_stage_allowlist(tmp_path: Path) -> None:
    import json

    import pytest
    from pydantic import ValidationError

    from vibewhl.fx.chain import ALLOWED_PRESET_STAGES

    assert isinstance(ALLOWED_PRESET_STAGES, frozenset)
    assert FXChain.registered_stage_names() == ALLOWED_PRESET_STAGES
    assert FXChain.stage_method_names() < ALLOWED_PRESET_STAGES
    assert all(
        callable(getattr(FXChain(), m, None)) for m in FXChain.stage_method_names()
    )
    assert len(ALLOWED_PRESET_STAGES) >= 48
    assert "lofi" in ALLOWED_PRESET_STAGES
    assert "lomm" in ALLOWED_PRESET_STAGES
    assert "__init__" not in ALLOWED_PRESET_STAGES
    assert "_add_parallel_stage" not in ALLOWED_PRESET_STAGES
    assert "add_stage" not in ALLOWED_PRESET_STAGES
    assert "stage_method_names" not in ALLOWED_PRESET_STAGES

    disallowed_cases = [
        ("__init__", {}),
        ("__repr__", {}),
        ("_add_parallel_stage", {"chains": [None]}),
        ("_resolve_stage_index", {"stage": 0}),
        ("add_stage", {"fn": "inert", "name": "injected"}),
        ("add_plugin", {"plugin": None}),
        ("process", {}),
        ("set_enabled", {"stage": 0, "enabled": False}),
        ("set_mix", {"stage": 0, "mix": 0.5}),
        ("stage_method_names", {}),
        ("nonexistent_fx_stage", {}),
    ]
    for stage_type, params in disallowed_cases:
        with pytest.raises(ValueError, match=stage_type):
            preset = Preset(
                name=f"bad-{stage_type}",
                kind="fx_chain",
                effects=[FXStageSpec(type=stage_type, params=params)],
            )
            build_fx_chain_from_preset(preset)

    # Also verify rejection when loaded from an untrusted JSON file via load_preset.
    bad_json = tmp_path / "malicious_preset.json"
    bad_json.write_text(
        '{"name": "untrusted", "kind": "fx_chain", "effects": [{"type": "__init__", "params": {}}]}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="__init__"):
        loaded_bad = load_preset(bad_json)
        build_fx_chain_from_preset(loaded_bad)

    # Disallow arbitrary local filesystem paths via convolution_reverb(ir_path=...)
    # at parse time for both existing and missing files without probing the filesystem.
    existing_canary = tmp_path / "existing_canary.wav"
    existing_canary.write_bytes(b"canary")
    missing_canary = tmp_path / "missing_canary.wav"
    for canary in (existing_canary, missing_canary):
        with pytest.raises(ValidationError) as exc_info:
            FXStageSpec(type="convolution_reverb", params={"ir_path": str(canary)})
        assert "ir_path" in str(exc_info.value)
        assert "Impulse response file not found" not in str(exc_info.value)

        ir_json = tmp_path / "ir_probe.json"
        ir_json.write_text(
            json.dumps(
                {
                    "name": "probe",
                    "kind": "fx_chain",
                    "effects": [
                        {
                            "type": "convolution_reverb",
                            "params": {"ir_path": str(canary)},
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValidationError) as exc_info:
            load_preset(ir_json)
        assert "ir_path" in str(exc_info.value)
        assert "Impulse response file not found" not in str(exc_info.value)

        parallel_ir_json = tmp_path / "parallel_ir_probe.json"
        parallel_ir_json.write_text(
            json.dumps(
                {
                    "name": "probe-parallel",
                    "kind": "fx_chain",
                    "effects": [
                        {
                            "type": "parallel",
                            "params": {
                                "chains": [
                                    [
                                        {
                                            "type": "convolution_reverb",
                                            "params": {"ir_path": str(canary)},
                                        }
                                    ]
                                ]
                            },
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValidationError) as exc_info:
            load_preset(parallel_ir_json)
        assert "ir_path" in str(exc_info.value)
        assert "Impulse response file not found" not in str(exc_info.value)

    # Also verify defense-in-depth if FXStageSpec validation is bypassed via model_construct.
    bypassed_ir_preset = Preset.model_construct(
        name="bad-ir-path",
        kind="fx_chain",
        effects=[
            FXStageSpec.model_construct(
                type="convolution_reverb", params={"ir_path": str(existing_canary)}
            )
        ],
    )
    with pytest.raises(ValueError, match="ir_path"):
        build_fx_chain_from_preset(bypassed_ir_preset)

    # Mirror ir_path rejection for cabinet_ir at parse-time (top-level & nested) and build-time.
    for canary in (existing_canary, missing_canary):
        with pytest.raises(ValidationError) as exc_info:
            FXStageSpec(type="cabinet_ir", params={"ir_path": str(canary)})
        assert "ir_path" in str(exc_info.value)
        assert "not found" not in str(exc_info.value).lower()

        cab_json = tmp_path / "cab_ir_probe.json"
        cab_json.write_text(
            json.dumps(
                {
                    "name": "cab-probe",
                    "kind": "fx_chain",
                    "effects": [
                        {"type": "cabinet_ir", "params": {"ir_path": str(canary)}}
                    ],
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValidationError) as exc_info:
            load_preset(cab_json)
        assert "ir_path" in str(exc_info.value)

        for nested_stage in (
            {
                "type": "parallel",
                "params": {
                    "chains": [
                        [{"type": "cabinet_ir", "params": {"ir_path": str(canary)}}]
                    ]
                },
            },
            {
                "type": "frequency_split",
                "params": {
                    "chains": [
                        [{"type": "cabinet_ir", "params": {"ir_path": str(canary)}}],
                        [],
                    ],
                    "crossovers": [200.0],
                },
            },
            {
                "type": "mid_side",
                "params": {
                    "mid_chain": [
                        {"type": "cabinet_ir", "params": {"ir_path": str(canary)}}
                    ]
                },
            },
        ):
            nested_json = tmp_path / f"cab_nested_{nested_stage['type']}.json"
            nested_json.write_text(
                json.dumps(
                    {
                        "name": "cab-nested",
                        "kind": "fx_chain",
                        "effects": [nested_stage],
                    }
                ),
                encoding="utf-8",
            )
            with pytest.raises(ValidationError) as exc_info:
                load_preset(nested_json)
            assert "ir_path" in str(exc_info.value)

    bypassed_cab_preset = Preset.model_construct(
        name="bad-cab-ir-path",
        kind="fx_chain",
        effects=[
            FXStageSpec.model_construct(
                type="cabinet_ir", params={"ir_path": str(existing_canary)}
            )
        ],
    )
    with pytest.raises(ValueError, match="ir_path"):
        build_fx_chain_from_preset(bypassed_cab_preset)

    # Registry invariant: every FXChain stage method with a Path-typed parameter must be
    # explicitly listed in DISALLOWED_PRESET_STAGE_PARAMS.
    import inspect

    from vibewhl.fx._descriptors import DISALLOWED_PRESET_STAGE_PARAMS
    from vibewhl.fx._studio_registry import load_studio_fx_class
    from vibewhl.fx.chain import FX_STAGE_REGISTRY

    for stage_name in FX_STAGE_REGISTRY:
        method = getattr(FXChain, stage_name, None) or load_studio_fx_class(stage_name)
        sig = inspect.signature(method)
        for pname, param in sig.parameters.items():
            if pname == "self":
                continue
            ann = str(param.annotation)
            if "Path" in ann or pname.endswith("_path"):
                assert pname in DISALLOWED_PRESET_STAGE_PARAMS.get(stage_name, {}), (
                    f"FX stage {stage_name!r} parameter {pname!r} ({ann}) is not in "
                    "DISALLOWED_PRESET_STAGE_PARAMS"
                )

    # Disallow non-JSON-safe arguments and unexpected keyword arguments.
    with pytest.raises(ValueError, match="gain_db|Non-JSON-safe"):
        non_json_preset = Preset(
            name="bad-non-json",
            kind="fx_chain",
            effects=[FXStageSpec(type="gain", params={"gain_db": object()})],
        )
        build_fx_chain_from_preset(non_json_preset)

    with pytest.raises(ValueError, match="unexpected"):
        bad_kw_preset = Preset(
            name="bad-kwarg",
            kind="fx_chain",
            effects=[
                FXStageSpec(type="gain", params={"gain_db": 0.0, "unexpected": 1})
            ],
        )
        build_fx_chain_from_preset(bad_kw_preset)

    # Valid presets including wrapper-level enabled/stage_mix and safe convolution_reverb continue to work.
    valid_preset = Preset(
        name="valid-chain",
        kind="fx_chain",
        effects=[
            FXStageSpec(type="lofi", params={"wow": 0.3, "tone": 0.5, "noise": 0.1}),
            FXStageSpec(
                type="lomm", params={"mix": 0.4, "enabled": False, "stage_mix": 0.5}
            ),
            FXStageSpec(
                type="convolution_reverb",
                params={"preset": "concert_hall", "mix": 0.25},
            ),
        ],
    )
    chain = build_fx_chain_from_preset(valid_preset)
    assert len(chain) == 3
    assert chain.stages[0].name == "lofi"
    assert chain.stages[1].name == "lomm"
    assert chain.stages[1].enabled is False
    assert chain.stages[1].mix == pytest.approx(0.5)
    assert chain.stages[2].name == "convolution_reverb"


def test_midi_expression_and_multimeter_import_and_roundtrip(tmp_path: Path) -> None:
    import mido
    import pytest

    from vibewhl import CCEvent, PitchBendEvent
    from vibewhl.core.midi_io import KeySignatureEvent, ProgramChangeEvent
    from vibewhl.theory import MeterChange, MeterMap

    tpb = 480
    mid = mido.MidiFile(type=1, ticks_per_beat=tpb)

    # Conductor track: 7/8 at bar 0 (beat 0.0) -> 4/4 at bar 2 (beat 7.0),
    # key signatures Am at beat 0.0 and C at beat 7.0, tempo 120 -> 140 at beat 7.0
    meta = mido.MidiTrack()
    meta.append(mido.MetaMessage("time_signature", numerator=7, denominator=8, time=0))
    meta.append(mido.MetaMessage("key_signature", key="Am", time=0))
    meta.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(120.0), time=0))
    meta.append(
        mido.MetaMessage("time_signature", numerator=4, denominator=4, time=7 * tpb)
    )
    meta.append(mido.MetaMessage("key_signature", key="C", time=0))
    meta.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(140.0), time=0))
    meta.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(meta)

    # Track 1: notes + CC64 + CC11 + pitchwheel + program_change
    piano = mido.MidiTrack()
    piano.append(mido.MetaMessage("track_name", name="piano", time=0))
    piano.append(mido.Message("program_change", channel=0, program=4, time=0))
    piano.append(
        mido.Message("control_change", channel=0, control=64, value=127, time=0)
    )
    piano.append(
        mido.Message("control_change", channel=0, control=11, value=72, time=0)
    )
    piano.append(mido.Message("pitchwheel", channel=0, pitch=4096, time=0))
    piano.append(mido.Message("note_on", channel=0, note=60, velocity=100, time=0))
    piano.append(
        mido.Message("control_change", channel=0, control=11, value=118, time=2 * tpb)
    )
    piano.append(mido.Message("pitchwheel", channel=0, pitch=-4096, time=tpb))
    piano.append(mido.Message("note_off", channel=0, note=60, velocity=0, time=tpb))
    piano.append(mido.Message("control_change", channel=0, control=64, value=0, time=0))
    piano.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(piano)

    # Track 2: expression/program-change only (no notes) — must be retained
    ctrl_only = mido.MidiTrack()
    ctrl_only.append(mido.MetaMessage("track_name", name="automation_lane", time=0))
    ctrl_only.append(mido.Message("program_change", channel=2, program=48, time=0))
    ctrl_only.append(
        mido.Message("control_change", channel=2, control=11, value=90, time=tpb)
    )
    ctrl_only.append(mido.Message("pitchwheel", channel=2, pitch=2048, time=tpb))
    ctrl_only.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(ctrl_only)

    src_path = tmp_path / "expressive_78_44.mid"
    mid.save(str(src_path))

    parsed = import_midi(src_path, bend_range=2.0)
    assert parsed.beats_per_bar == 7
    assert parsed.meter_map is not None
    assert parsed.meter_map.changes == (
        MeterChange(bar=0, numerator=7, denominator=8),
        MeterChange(bar=2, numerator=4, denominator=4),
    )
    assert parsed.key_signatures == [
        KeySignatureEvent(key="Am", beat=0.0),
        KeySignatureEvent(key="C", beat=7.0),
    ]

    tl = parsed.to_timeline()
    assert tl.meter_map == parsed.meter_map
    assert tl.bar_beat_to_beats(2, 0.0) == pytest.approx(7.0)
    assert tl.bar_beat_to_beats(3, 0.0) == pytest.approx(11.0)

    assert set(parsed.tracks) == {"piano", "automation_lane"}
    assert parsed.tracks["automation_lane"] == []
    assert len(parsed.tracks["piano"]) == 1
    assert parsed.cc_events["piano"] == [
        CCEvent(controller=11, value=72, beat=0.0, channel=0),
        CCEvent(controller=64, value=127, beat=0.0, channel=0),
        CCEvent(controller=11, value=118, beat=2.0, channel=0),
        CCEvent(controller=64, value=0, beat=4.0, channel=0),
    ]
    assert parsed.program_changes["piano"] == [
        ProgramChangeEvent(program=4, beat=0.0, channel=0)
    ]
    assert parsed.program_changes["automation_lane"] == [
        ProgramChangeEvent(program=48, beat=0.0, channel=2)
    ]
    assert len(parsed.pitch_bends["piano"]) == 2
    assert parsed.pitch_bends["piano"][0].semitones == pytest.approx(1.0, abs=1e-3)
    assert parsed.pitch_bends["piano"][1].semitones == pytest.approx(-1.0, abs=1e-3)
    assert parsed.pitch_bends["automation_lane"][0].semitones == pytest.approx(
        0.5, abs=1e-3
    )

    # Full round-trip via export_midi -> import_midi (including out-of-range bend clamping)
    clamped_bends = {
        "piano": [
            *parsed.pitch_bends["piano"],
            PitchBendEvent(semitones=6.0, beat=5.0, channel=0, bend_range=2.0),
            PitchBendEvent(semitones=-6.0, beat=6.0, channel=0, bend_range=2.0),
        ],
        "automation_lane": parsed.pitch_bends["automation_lane"],
    }
    rt_path = export_midi(
        parsed.tracks,
        tmp_path / "roundtrip.mid",
        bpm=parsed.bpm,
        beats_per_bar=parsed.beats_per_bar,
        tempo_points=parsed.tempo_points,
        cc_events=parsed.cc_events,
        pitch_bends=clamped_bends,
        program_changes=parsed.program_changes,
        key_signatures=parsed.key_signatures,
        meter_map=parsed.meter_map,
    )
    reimported = import_midi(rt_path, bend_range=2.0)

    assert reimported.meter_map == MeterMap(
        changes=(
            MeterChange(bar=0, numerator=7, denominator=8),
            MeterChange(bar=2, numerator=4, denominator=4),
        )
    )
    assert reimported.key_signatures == parsed.key_signatures
    assert reimported.program_changes == parsed.program_changes
    assert reimported.cc_events == parsed.cc_events
    assert set(reimported.tracks) == {"piano", "automation_lane"}
    assert len(reimported.tracks["piano"]) == 1
    assert reimported.tracks["piano"][0].start_beat == pytest.approx(0.0)
    assert reimported.tracks["piano"][0].duration_beats == pytest.approx(4.0)
    # Clamped pitch bends round-trip to +/- bend_range
    assert reimported.pitch_bends["piano"][2].semitones == pytest.approx(2.0, abs=1e-3)
    assert reimported.pitch_bends["piano"][3].semitones == pytest.approx(-2.0, abs=1e-3)


def test_midi_deterministic_ordering_and_meter_guardrails(tmp_path: Path) -> None:
    import mido
    import pytest

    from vibewhl import CCEvent, PitchBendEvent
    from vibewhl.core.midi_io import KeySignatureEvent, ProgramChangeEvent
    from vibewhl.theory import MeterChange, MeterMap

    # 1. Deterministic ordering at identical tick (beat 1.0):
    # note_off -> program_change -> control_change -> pitchwheel -> note_on
    notes = [
        NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=100),
        NoteEvent(pitch=64, start_beat=1.0, duration_beats=1.0, velocity=100),
    ]
    out_path = export_midi(
        {"lead": notes},
        tmp_path / "ordered.mid",
        bpm=120.0,
        tempo_points=[(0.0, 120.0), (4.0, 120.0), (4.0, 100.0)],
        cc_events={"lead": [CCEvent(controller=11, value=100, beat=1.0, channel=0)]},
        pitch_bends={
            "lead": [PitchBendEvent(semitones=0.5, beat=1.0, channel=0, bend_range=2.0)]
        },
        program_changes={"lead": [ProgramChangeEvent(program=12, beat=1.0, channel=0)]},
        key_signatures=[KeySignatureEvent(key="D", beat=4.0)],
        meter_map=MeterMap(changes=[(0, 4, 4), (1, 3, 4)]),
    )
    mid = mido.MidiFile(str(out_path))
    tpb = mid.ticks_per_beat

    # Conductor track at beat 4.0 (bar 1 in 4/4): time_signature -> key_signature -> set_tempo
    meta_at_4: list[str] = []
    abs_tick = 0
    for msg in mid.tracks[0]:
        abs_tick += msg.time
        if abs_tick == 4 * tpb and msg.type != "end_of_track":
            meta_at_4.append(msg.type)
    assert meta_at_4 == ["time_signature", "key_signature", "set_tempo"]

    # Channel track at beat 1.0: note_off -> program_change -> control_change -> pitchwheel -> note_on
    events_at_1: list[str] = []
    abs_tick = 0
    for msg in mid.tracks[1]:
        abs_tick += msg.time
        if not msg.is_meta and abs_tick == tpb:
            events_at_1.append(msg.type)
    assert events_at_1 == [
        "note_off",
        "program_change",
        "control_change",
        "pitchwheel",
        "note_on",
    ]

    # 2. Unsupported MIDI denominator (64) raises ValueError in strict mode and falls back in non-strict mode
    bad_mid = mido.MidiFile(type=1, ticks_per_beat=480)
    bad_meta = mido.MidiTrack()
    bad_meta.append(
        mido.MetaMessage("time_signature", numerator=5, denominator=64, time=0)
    )
    bad_meta.append(mido.MetaMessage("end_of_track", time=0))
    bad_mid.tracks.append(bad_meta)
    bad_path = tmp_path / "denom64.mid"
    bad_mid.save(str(bad_path))

    with pytest.raises(ValueError, match="Unsupported MIDI time signature"):
        import_midi(bad_path, strict_meter=True)

    fallback = import_midi(bad_path, strict_meter=False)
    assert fallback.meter_map is not None
    assert fallback.meter_map.changes == (
        MeterChange(bar=0, numerator=5, denominator=32),
    )

    # 3. Mid-bar time signature maps deterministically without crashing MeterMap on duplicate bars
    midbar = mido.MidiFile(type=1, ticks_per_beat=480)
    mb_meta = mido.MidiTrack()
    mb_meta.append(
        mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0)
    )
    # Beat 1.0 (< half of 4/4 bar) snaps to bar 0 without duplicate-bar crash
    mb_meta.append(
        mido.MetaMessage("time_signature", numerator=3, denominator=4, time=480)
    )
    # Beat 4.0 (3.0 beats later = 1 bar of 3/4) snaps to bar 1
    mb_meta.append(
        mido.MetaMessage("time_signature", numerator=5, denominator=4, time=3 * 480)
    )
    mb_meta.append(mido.MetaMessage("end_of_track", time=0))
    midbar.tracks.append(mb_meta)
    mb_path = tmp_path / "midbar.mid"
    midbar.save(str(mb_path))

    parsed_mb = import_midi(mb_path)
    assert parsed_mb.meter_map == MeterMap(
        changes=(
            MeterChange(bar=0, numerator=3, denominator=4),
            MeterChange(bar=1, numerator=5, denominator=4),
        )
    )


def test_session_meter_map_and_export_midi_roundtrip(tmp_path: Path) -> None:
    import pytest

    from vibewhl import (
        AudioBuffer,
        AudioClip,
        CCEvent,
        Pattern,
        PatternClip,
        PitchBendEvent,
    )
    from vibewhl.theory import MeterChange, MeterMap

    mmap = MeterMap(
        changes=(
            MeterChange(bar=0, numerator=7, denominator=8),
            MeterChange(bar=2, numerator=4, denominator=4),
        )
    )
    sess = Session(
        bpm=120.0,
        bars=4.0,
        beats_per_bar=7,
        tempo_points=[(0.0, 120.0), (7.0, 120.0), (7.0, 132.0)],
        meter_map=mmap,
    )
    assert sess.timeline.meter_map == mmap
    # 2 bars of 7/8 (7.0 beats) + 2 bars of 4/4 (8.0 beats) = 15.0 beats
    assert sess.timeline.bar_beat_to_beats(4, 0.0) == pytest.approx(15.0)

    # Sections: active section 0..7, muted section 7..11, active section 11..15
    sess.playlist.sections.add_section("part_a", start_beat=0.0, length_beats=7.0)
    sess.playlist.sections.add_section(
        "muted_bridge", start_beat=7.0, length_beats=4.0, mute=True
    )
    sess.playlist.sections.add_section("part_b", start_beat=11.0, length_beats=4.0)

    lead_pat = Pattern(
        name="lead_phrase",
        notes=[
            NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.5, velocity=100),
            NoteEvent(pitch=67, start_beat=2.0, duration_beats=1.5, velocity=105),
        ],
        cc_events=[
            CCEvent(controller=64, value=127, beat=0.0, channel=0),
            CCEvent(controller=11, value=110, beat=1.0, channel=0),
            CCEvent(controller=64, value=0, beat=3.0, channel=0),
        ],
        pitch_bends=[
            PitchBendEvent(semitones=1.0, beat=0.5, channel=0, bend_range=2.0),
            PitchBendEvent(semitones=0.0, beat=1.5, channel=0, bend_range=2.0),
        ],
    )
    bass_pat = Pattern(
        name="bass_line",
        notes=[
            NoteEvent(
                pitch=36, start_beat=0.0, duration_beats=2.0, velocity=112, channel=1
            )
        ],
    )

    sess.add_track(
        "lead",
        clips=[
            PatternClip(pattern=lead_pat, start_beat=0.0),
            # Muted clip — must be omitted
            PatternClip(pattern=lead_pat, start_beat=3.5, mute=True),
            # Clip in muted section — must be omitted
            PatternClip(pattern=lead_pat, start_beat=7.0),
            # Active clip in part_b — must be included
            PatternClip(pattern=lead_pat, start_beat=11.0),
        ],
    )
    sess.add_track(
        "bass",
        clips=[PatternClip(pattern=bass_pat, start_beat=0.0)],
    )
    # Audio-only track — must be omitted from Standard MIDI export
    sess.add_track(
        "fx_audio",
        clips=[AudioClip(source=AudioBuffer.silence(4800), start_beat=0.0)],
    )

    mid_path = sess.export_midi(tmp_path / "session_export.mid")
    assert mid_path.exists()

    parsed = import_midi(mid_path)
    assert set(parsed.tracks) == {"lead", "bass"}
    assert "fx_audio" not in parsed.tracks
    assert parsed.meter_map == mmap
    assert [b for b, _ in parsed.tempo_points] == [0.0, 7.0, 7.0]
    assert [t for _, t in parsed.tempo_points] == pytest.approx(
        [120.0, 120.0, 132.0], abs=0.1
    )

    # Lead should only have notes from clips at beat 0.0 and 11.0 (not 3.5 or 7.0)
    lead_starts = [round(n.start_beat, 3) for n in parsed.tracks["lead"]]
    assert lead_starts == [0.0, 2.0, 11.0, 13.0]
    lead_cc_beats = [
        (cc.controller, cc.value, round(cc.beat, 3)) for cc in parsed.cc_events["lead"]
    ]
    assert lead_cc_beats == [
        (64, 127, 0.0),
        (11, 110, 1.0),
        (64, 0, 3.0),
        (64, 127, 11.0),
        (11, 110, 12.0),
        (64, 0, 14.0),
    ]
    assert len(parsed.pitch_bends["lead"]) == 4
    assert parsed.pitch_bends["lead"][0].semitones == pytest.approx(1.0, abs=1e-3)
    assert parsed.pitch_bends["lead"][2].beat == pytest.approx(11.5, abs=1e-3)
    assert len(parsed.tracks["bass"]) == 1
    assert parsed.tracks["bass"][0].channel == 1


def test_midi_import_overlapping_same_pitch_and_unclosed_notes_with_report(
    tmp_path: Path,
) -> None:
    import mido
    import pytest

    tpb = 480
    mid = mido.MidiFile(type=1, ticks_per_beat=tpb)
    meta = mido.MidiTrack()
    meta.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(120.0), time=0))
    meta.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    meta.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(meta)

    tr = mido.MidiTrack()
    tr.append(mido.MetaMessage("track_name", name="piano", time=0))
    # Two overlapping C4 notes (onset order: beat 0.0 vel=100, beat 0.5 vel=80)
    # Closed in FIFO order at beat 1.0 and beat 1.5
    tr.append(mido.Message("note_on", channel=0, note=60, velocity=100, time=0))
    tr.append(mido.Message("note_on", channel=0, note=60, velocity=80, time=tpb // 2))
    tr.append(mido.Message("note_off", channel=0, note=60, velocity=0, time=tpb // 2))
    tr.append(mido.Message("note_off", channel=0, note=60, velocity=0, time=tpb // 2))
    # Third C4 note left unclosed before end_of_track at beat 2.0 (track end at beat 3.0)
    tr.append(mido.Message("note_on", channel=0, note=60, velocity=95, time=tpb // 2))
    tr.append(mido.MetaMessage("end_of_track", time=tpb))
    mid.tracks.append(tr)

    mid_path = tmp_path / "overlapping_unclosed.mid"
    mid.save(str(mid_path))

    parsed = import_midi(mid_path)
    notes = parsed.tracks["piano"]
    assert len(notes) == 3

    assert notes[0].pitch == 60
    assert notes[0].start_beat == pytest.approx(0.0)
    assert notes[0].duration_beats == pytest.approx(1.0)
    assert notes[0].velocity == 100

    assert notes[1].pitch == 60
    assert notes[1].start_beat == pytest.approx(0.5)
    assert notes[1].duration_beats == pytest.approx(1.0)
    assert notes[1].velocity == 80

    assert notes[2].pitch == 60
    assert notes[2].start_beat == pytest.approx(2.0)
    assert notes[2].duration_beats == pytest.approx(1.0)
    assert notes[2].velocity == 95

    assert parsed.report.format == "midi"
    assert parsed.report.direction == "import"
    assert parsed.report.is_lossless is False
    assert len(parsed.report.approximated) == 1
    assert parsed.report.approximated[0].category == "notes"
    assert "piano" in parsed.report.approximated[0].item

    # Unclosed note right at end_of_track (0-tick tail) clamps to 1/32 beat minimum
    zero_tail = mido.MidiFile(type=1, ticks_per_beat=tpb)
    zt_tr = mido.MidiTrack()
    zt_tr.append(mido.MetaMessage("track_name", name="lead", time=0))
    zt_tr.append(mido.Message("note_on", channel=0, note=64, velocity=110, time=tpb))
    zt_tr.append(mido.MetaMessage("end_of_track", time=0))
    zero_tail.tracks.append(zt_tr)
    zt_path = tmp_path / "zero_tail.mid"
    zero_tail.save(str(zt_path))

    zt_parsed = import_midi(zt_path)
    assert len(zt_parsed.tracks["lead"]) == 1
    assert zt_parsed.tracks["lead"][0].duration_beats == pytest.approx(1.0 / 32.0)
    assert len(zt_parsed.report.approximated) == 1


def test_midi_compound_6_8_and_mixed_3_4_to_7_8_meter_map(tmp_path: Path) -> None:
    import mido
    import pytest

    from vibewhl.theory.meter import MeterChange, MeterMap

    tpb = 480

    # 1. 6/8 compound meter: beats_per_bar == 3.0 quarter-note beats -> 1.50s per bar @ 120 BPM
    mid_68 = mido.MidiFile(type=1, ticks_per_beat=tpb)
    meta_68 = mido.MidiTrack()
    meta_68.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(120.0), time=0))
    meta_68.append(
        mido.MetaMessage("time_signature", numerator=6, denominator=8, time=0)
    )
    meta_68.append(mido.MetaMessage("end_of_track", time=0))
    mid_68.tracks.append(meta_68)

    tr_68 = mido.MidiTrack()
    tr_68.append(mido.MetaMessage("track_name", name="harp", time=0))
    tr_68.append(mido.Message("note_on", channel=0, note=60, velocity=100, time=0))
    tr_68.append(mido.Message("note_off", channel=0, note=60, velocity=0, time=3 * tpb))
    tr_68.append(mido.MetaMessage("end_of_track", time=0))
    mid_68.tracks.append(tr_68)

    path_68 = tmp_path / "compound_6_8.mid"
    mid_68.save(str(path_68))

    parsed_68 = import_midi(path_68)
    assert parsed_68.meter_map is not None
    assert parsed_68.meter_map.meter_at_bar(0) == MeterChange(
        bar=0, numerator=6, denominator=8
    )
    assert parsed_68.meter_map.meter_at_bar(0).beats_per_bar == pytest.approx(3.0)
    tl_68 = parsed_68.to_timeline()
    assert tl_68.bars_to_beats(1.0) == pytest.approx(3.0)
    assert tl_68.bars_to_seconds(1.0) == pytest.approx(1.50, abs=1e-4)
    assert parsed_68.report.is_lossless is True

    # 2. Mixed 3/4 (bar 0, 3.0 beats) -> 7/8 (bar 1, 3.5 beats) roundtrip via export_midi
    mixed_map = MeterMap(
        changes=(
            MeterChange(bar=0, numerator=3, denominator=4),
            MeterChange(bar=1, numerator=7, denominator=8),
        )
    )
    mixed_path = export_midi(
        [NoteEvent(pitch=62, start_beat=0.0, duration_beats=6.5, velocity=100)],
        tmp_path / "mixed_34_78.mid",
        bpm=120.0,
        meter_map=mixed_map,
    )
    parsed_mixed = import_midi(mixed_path)
    assert parsed_mixed.meter_map == mixed_map
    assert parsed_mixed.to_timeline().bar_beat_to_beats(1, 0.0) == pytest.approx(3.0)
    assert parsed_mixed.to_timeline().bar_beat_to_beats(2, 0.0) == pytest.approx(6.5)


def test_midi_to_patterns_and_high_level_export_inputs(tmp_path: Path) -> None:
    import pytest

    from vibewhl.core.interchange import InterchangeReport
    from vibewhl.core.midi_io import MidiExportResult
    from vibewhl.core.pattern import Pattern
    from vibewhl.core.playlist import AudioClip, PatternClip, Playlist
    from vibewhl.core.timeline import CCEvent, PitchBendEvent
    from vibewhl.theory.meter import MeterChange, MeterMap

    # 1. Single-track Pattern export -> import -> to_patterns()
    pat = Pattern(
        name="epiano",
        notes=[
            NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=100),
            NoteEvent(pitch=64, start_beat=1.0, duration_beats=1.0, velocity=95),
        ],
        cc_events=[
            CCEvent(controller=64, value=127, beat=0.0, channel=0),
            CCEvent(controller=64, value=0, beat=2.0, channel=0),
        ],
        pitch_bends=[
            PitchBendEvent(semitones=1.0, beat=0.5, channel=0, bend_range=2.0),
        ],
    )
    pat_report = InterchangeReport(format="midi", direction="export")
    pat_path = export_midi(
        pat, tmp_path / "single_pattern.mid", bpm=110.0, report=pat_report
    )
    assert isinstance(pat_path, Path)
    assert pat_report.is_lossless is True

    imported = import_midi(pat_path)
    patterns = imported.to_patterns()
    assert set(patterns) == {"epiano"}
    assert len(patterns["epiano"].notes) == 2
    assert patterns["epiano"].cc_events == pat.cc_events
    assert len(patterns["epiano"].pitch_bends) == 1
    assert patterns["epiano"].pitch_bends[0].semitones == pytest.approx(1.0, abs=1e-3)

    # 2. Mapping[str, Pattern] export
    bass_pat = Pattern(
        name="bass",
        notes=[
            NoteEvent(
                pitch=36, start_beat=0.0, duration_beats=2.0, velocity=115, channel=1
            )
        ],
        cc_events=[CCEvent(controller=11, value=90, beat=0.5, channel=1)],
    )
    map_path = export_midi(
        {"keys": pat, "bass": bass_pat},
        tmp_path / "pattern_map.mid",
        bpm=120.0,
        meter_map=MeterMap(changes=(MeterChange(bar=0, numerator=6, denominator=8),)),
    )
    map_imported = import_midi(map_path)
    map_patterns = map_imported.to_patterns()
    assert set(map_patterns) == {"keys", "bass"}
    assert len(map_patterns["keys"].cc_events) == 2
    assert len(map_patterns["bass"].cc_events) == 1
    assert map_imported.meter_map == MeterMap.uniform(6, 8)

    # 3. Playlist export (expands PatternClips, drops AudioClips into report)
    from vibewhl.core.buffer import AudioBuffer

    pl = Playlist()
    pl.add_clip("keys", PatternClip(pattern=pat, start_beat=0.0))
    pl.add_clip("vox", AudioClip(source=AudioBuffer.silence(4800), start_beat=0.0))
    pl_report = InterchangeReport(format="midi", direction="export")
    pl_path = export_midi(pl, tmp_path / "playlist.mid", bpm=120.0, report=pl_report)
    pl_imported = import_midi(pl_path)
    assert set(pl_imported.tracks) == {"keys"}
    assert len(pl_imported.tracks["keys"]) == 2
    assert pl_report.is_lossless is False
    assert any("AudioClip" in issue.item for issue in pl_report.dropped)

    # 4. Session passed directly to export_midi()
    sess = Session(bpm=125.0, bars=2.0, meter_map=MeterMap.uniform(6, 8))
    sess.add_track("keys", clips=[PatternClip(pattern=pat, start_beat=0.0)])
    sess_report = InterchangeReport(format="midi", direction="export")
    sess_path = export_midi(
        sess, tmp_path / "via_export_midi_session.mid", report=sess_report
    )
    assert isinstance(sess_path, Path)
    assert isinstance(sess_path, MidiExportResult)
    assert sess_path.report is sess_report
    assert sess_report.is_lossless is True
    sess_imported = import_midi(sess_path)
    assert sess_imported.meter_map == MeterMap.uniform(6, 8)
    assert len(sess_imported.tracks["keys"]) == 2


def test_midi_interchange_report_dropped_and_approximated_features(
    tmp_path: Path,
) -> None:
    import mido

    from vibewhl.core.buffer import AudioBuffer
    from vibewhl.core.interchange import InterchangeReport
    from vibewhl.core.pattern import Pattern
    from vibewhl.core.playlist import AudioClip, PatternClip
    from vibewhl.core.timeline import NoteExpression, PitchBendEvent

    # 1. Export: per-note expressive fields + clamped pitch bend + linear tempo ramp
    expressive_notes = [
        NoteEvent(
            pitch=60,
            start_beat=0.0,
            duration_beats=1.0,
            velocity=100,
            fine_pitch_cents=25.0,
            pan=-0.5,
            slide=True,
            porta=True,
            mod_x=0.8,
            mod_y=0.2,
            expression=NoteExpression(
                pitch=[(0.0, 0.0), (0.5, 50.0)],
                timbre=[(0.0, 0.3), (1.0, 0.9)],
            ),
        )
    ]
    exp_report = InterchangeReport(format="midi", direction="export")
    export_midi(
        {"synth": expressive_notes},
        tmp_path / "lossy_export.mid",
        bpm=120.0,
        tempo_points=[(0.0, 120.0), (4.0, 90.0)],
        pitch_bends={
            "synth": [
                PitchBendEvent(semitones=5.0, beat=0.5, channel=0, bend_range=2.0)
            ]
        },
        report=exp_report,
    )
    assert exp_report.is_lossless is False
    dropped_items = {issue.item for issue in exp_report.dropped}
    for expected in (
        "synth:fine_pitch_cents",
        "synth:pan",
        "synth:slide",
        "synth:porta",
        "synth:mod_x",
        "synth:mod_y",
        "synth:NoteExpression",
    ):
        assert expected in dropped_items

    approx_cats = {issue.category for issue in exp_report.approximated}
    assert "tempo" in approx_cats
    assert "pitch_bend" in approx_cats

    # 2. Session.export_midi(): AudioClip + FXChain reported on result.report
    sess = Session(bpm=120.0, bars=2.0)
    sess.add_track(
        "lead",
        clips=[PatternClip(pattern=Pattern(notes=expressive_notes), start_beat=0.0)],
        fx=FXChain().lofi(wow=0.2),
    )
    sess.add_track(
        "vox",
        clips=[AudioClip(source=AudioBuffer.silence(4800), start_beat=0.0)],
    )
    res = sess.export_midi(tmp_path / "session_lossy.mid")
    assert res.exists()
    assert res.report.is_lossless is False
    sess_dropped = {issue.item for issue in res.report.dropped}
    assert "lead:fx_chain" in sess_dropped
    assert "vox:AudioClip@0.000" in sess_dropped
    assert "lead:NoteExpression" in sess_dropped

    # 3. Import: unsupported meta message, sysex, and non-strict meter fallback
    mid = mido.MidiFile(type=1, ticks_per_beat=480)
    meta = mido.MidiTrack()
    meta.append(mido.MetaMessage("time_signature", numerator=5, denominator=64, time=0))
    meta.append(mido.MetaMessage("copyright", text="test", time=0))
    meta.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(meta)

    tr = mido.MidiTrack()
    tr.append(mido.MetaMessage("track_name", name="lead", time=0))
    tr.append(mido.Message("sysex", data=[0x7E, 0x7F, 0x09, 0x01], time=0))
    tr.append(mido.Message("note_on", channel=0, note=60, velocity=100, time=0))
    tr.append(mido.Message("note_off", channel=0, note=60, velocity=0, time=480))
    tr.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(tr)

    imp_path = tmp_path / "unsupported_msgs.mid"
    mid.save(str(imp_path))

    parsed = import_midi(imp_path, strict_meter=False)
    assert parsed.report.is_lossless is False
    assert any(issue.category == "meter" for issue in parsed.report.approximated)
    assert any(issue.category == "meta" for issue in parsed.report.dropped)
    assert any(issue.category == "sysex" for issue in parsed.report.dropped)


def test_midi_type0_export_and_import_roundtrip(tmp_path: Path) -> None:
    import mido
    import pytest

    from vibewhl import NoteEvent

    tracks = {
        "lead": [
            NoteEvent(
                pitch=60, start_beat=0.0, duration_beats=1.0, velocity=100, channel=0
            ),
            NoteEvent(
                pitch=64, start_beat=1.0, duration_beats=1.0, velocity=95, channel=0
            ),
        ],
        "bass": [
            NoteEvent(
                pitch=36, start_beat=0.0, duration_beats=2.0, velocity=110, channel=1
            ),
        ],
    }
    out = export_midi(
        tracks,
        tmp_path / "single_track.mid",
        bpm=128.0,
        midi_type=0,
        markers=[(0.0, "Intro"), (2.0, "Drop")],
    )
    raw_mid = mido.MidiFile(str(out))
    assert raw_mid.type == 0
    assert len(raw_mid.tracks) == 1

    parsed = import_midi(out)
    assert parsed.bpm == pytest.approx(128.0, abs=0.1)
    assert parsed.markers == [(0.0, "Intro"), (2.0, "Drop")]
    all_notes = [n for ns in parsed.tracks.values() for n in ns]
    assert len(all_notes) == 3
    assert sorted((n.channel, n.pitch) for n in all_notes) == [
        (0, 60),
        (0, 64),
        (1, 36),
    ]


def test_midi_mpe_roundtrip_and_overflow_report(tmp_path: Path) -> None:
    import mido
    import pytest

    from vibewhl.core.interchange import InterchangeReport
    from vibewhl.core.timeline import NoteEvent, NoteExpression

    n1 = NoteEvent(
        pitch=60,
        start_beat=0.0,
        duration_beats=2.0,
        velocity=100,
        fine_pitch_cents=25.0,
        pan=-0.5,
        expression=NoteExpression(
            pitch=[(0.0, 0.0), (1.0, 100.0)],
            timbre=[(0.0, 0.2), (1.0, 0.8)],
            pressure=[(0.5, 0.6), (1.5, 0.9)],
        ),
    )
    n2 = NoteEvent(
        pitch=64,
        start_beat=0.0,
        duration_beats=2.0,
        velocity=90,
        fine_pitch_cents=-15.0,
        mod_y=0.75,
        pan=0.5,
    )
    n3 = NoteEvent(
        pitch=67,
        start_beat=0.5,
        duration_beats=1.5,
        velocity=85,
    )
    rep = InterchangeReport(format="midi", direction="export")
    # Use only 2 member channels so the 3rd overlapping note triggers deterministic overflow
    out = export_midi(
        {"mpe_synth": [n1, n2, n3]},
        tmp_path / "mpe_test.mid",
        bpm=120.0,
        mpe=True,
        mpe_zone="lower",
        mpe_member_channels=2,
        mpe_pitch_bend_range=48.0,
        report=rep,
    )
    # Overflow logged as approximation; MPE features not reported as dropped
    assert any(i.category == "mpe" for i in rep.approximated)
    dropped_items = {i.item for i in rep.dropped}
    assert "mpe_synth:NoteExpression" not in dropped_items
    assert "mpe_synth:fine_pitch_cents" not in dropped_items
    assert "mpe_synth:pan" not in dropped_items
    assert "mpe_synth:mod_y" not in dropped_items

    # Verify RPN 0,6 on manager channel 0
    raw = mido.MidiFile(str(out))
    ch0_ccs = [
        (m.control, m.value)
        for m in raw.tracks[1]
        if not m.is_meta and m.type == "control_change" and m.channel == 0
    ]
    assert (101, 0) in ch0_ccs and (100, 6) in ch0_ccs and (6, 2) in ch0_ccs

    # Auto-detect MPE on import and reconstruct expression on non-overflowed note
    rep2 = InterchangeReport(format="midi", direction="export")
    out_clean = export_midi(
        {"mpe_synth": [n1, n2]},
        tmp_path / "mpe_clean.mid",
        bpm=120.0,
        mpe=True,
        mpe_zone="lower",
        mpe_member_channels=15,
        mpe_pitch_bend_range=48.0,
        report=rep2,
    )
    parsed = import_midi(out_clean, mpe="auto")
    imp_notes = parsed.tracks["mpe_synth"]
    assert len(imp_notes) == 2
    imp_n1 = next(n for n in imp_notes if n.pitch == 60)
    imp_n2 = next(n for n in imp_notes if n.pitch == 64)
    assert imp_n1.fine_pitch_cents == pytest.approx(25.0, abs=1.5)
    assert imp_n1.pan == pytest.approx(-0.5, abs=0.03)
    assert imp_n1.expression is not None
    assert len(imp_n1.expression.pitch) == 2
    assert imp_n1.expression.pitch[1][1] == pytest.approx(100.0, abs=1.5)
    assert len(imp_n1.expression.timbre) == 2
    assert imp_n1.expression.timbre[1][1] == pytest.approx(0.8, abs=0.02)
    assert len(imp_n1.expression.pressure) == 2
    assert imp_n1.expression.pressure[1][1] == pytest.approx(0.9, abs=0.02)
    assert imp_n2.fine_pitch_cents == pytest.approx(-15.0, abs=1.5)
    assert imp_n2.pan == pytest.approx(0.5, abs=0.03)


def test_midi_import_aftertouch_polytouch_lyrics_and_cue_markers(
    tmp_path: Path,
) -> None:
    import mido
    import pytest

    from vibewhl.core.timeline import AftertouchEvent, PolyAftertouchEvent

    tpb = 480
    mid = mido.MidiFile(type=1, ticks_per_beat=tpb)
    meta = mido.MidiTrack()
    meta.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(120.0), time=0))
    meta.append(mido.MetaMessage("lyrics", text="Hello", time=0))
    meta.append(mido.MetaMessage("cue_marker", text="Cue 1", time=tpb))
    meta.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(meta)

    tr = mido.MidiTrack()
    tr.append(mido.MetaMessage("track_name", name="keys", time=0))
    tr.append(mido.Message("note_on", channel=0, note=60, velocity=100, time=0))
    tr.append(mido.Message("aftertouch", channel=0, value=64, time=tpb // 2))
    tr.append(mido.Message("polytouch", channel=0, note=60, value=100, time=tpb // 2))
    tr.append(mido.Message("note_off", channel=0, note=60, velocity=0, time=tpb))
    tr.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(tr)

    p = tmp_path / "at_pt_lyrics.mid"
    mid.save(str(p))

    parsed = import_midi(p, mpe="auto")
    assert parsed.lyrics == [(0.0, "Hello")]
    assert parsed.cue_markers == [(1.0, "Cue 1")]
    assert parsed.aftertouch_events["keys"] == [
        AftertouchEvent(value=64, beat=0.5, channel=0)
    ]
    assert parsed.polytouch_events["keys"] == [
        PolyAftertouchEvent(note=60, value=100, beat=1.0, channel=0)
    ]
    # Non-MPE polytouch mapped to NoteExpression.pressure while keeping raw polytouch_events
    note = parsed.tracks["keys"][0]
    assert note.expression is not None
    assert len(note.expression.pressure) == 1
    assert note.expression.pressure[0][0] == pytest.approx(1.0)
    assert note.expression.pressure[0][1] == pytest.approx(100.0 / 127.0, abs=1e-4)
    assert parsed.report.dropped == []


def test_midi_fx_allowlist_parity_and_disallowed_rejection() -> None:
    import pytest

    from vibewhl.assembly.catalog import midi_fx_catalog
    from vibewhl.assembly.presets import (
        ALLOWED_MIDI_FX_STAGES as ASSEMBLY_ALLOWED_MIDI_FX_STAGES,
    )
    from vibewhl.core.midi_fx import (
        ALLOWED_MIDI_FX_STAGES as MIDI_FX_ALLOWED_STAGES,
    )
    from vibewhl.core.midi_fx import MidiFXChain
    from vibewhl.core.presets import (
        ALLOWED_MIDI_FX_STAGES as PRESETS_ALLOWED_MIDI_FX_STAGES,
    )
    from vibewhl.core.presets import (
        MidiFXStageSpec,
        _build_midi_fx_chain_from_specs,
    )

    catalog = midi_fx_catalog()
    catalog_names = frozenset(
        name for name, entry in catalog.items() if entry.get("kind") == "midi_fx_stage"
    )
    assert len(catalog_names) == 58
    assert "MidiFXRack" in catalog
    assert catalog["MidiFXRack"]["kind"] == "midi_fx_rack"
    assert MidiFXChain.stage_method_names() == MIDI_FX_ALLOWED_STAGES
    assert MIDI_FX_ALLOWED_STAGES == PRESETS_ALLOWED_MIDI_FX_STAGES
    assert PRESETS_ALLOWED_MIDI_FX_STAGES == ASSEMBLY_ALLOWED_MIDI_FX_STAGES
    assert MIDI_FX_ALLOWED_STAGES == catalog_names

    for forbidden in ("__init__", "add_stage", "process", "stage_method_names"):
        assert forbidden not in MIDI_FX_ALLOWED_STAGES
        with pytest.raises(ValueError, match=forbidden):
            MidiFXStageSpec(type=forbidden, params={})
        with pytest.raises(ValueError, match=forbidden):
            _build_midi_fx_chain_from_specs(
                [MidiFXStageSpec.model_construct(type=forbidden, params={})],
                "test_preset",
            )


def test_midi_fx_all_58_stages_and_five_omitted_roundtrip(tmp_path: Path) -> None:
    from vibewhl.assembly.catalog import midi_fx_catalog
    from vibewhl.assembly.dawproject import export_dawproject, import_dawproject
    from vibewhl.assembly.presets import (
        build_instrument_from_preset,
        build_midi_fx_chain_from_preset,
    )
    from vibewhl.assembly.session import Session
    from vibewhl.assembly.track_template import TrackTemplate
    from vibewhl.core.midi_fx import MidiFXChain
    from vibewhl.core.midi_fx_rack import MidiFXRack, MidiFXRackChain
    from vibewhl.core.pattern import Pattern
    from vibewhl.core.playlist import PatternClip
    from vibewhl.core.presets import build_midi_fx_rack_from_preset
    from vibewhl.core.timeline import NoteEvent
    from vibewhl.instruments.faust_synths import Synth
    from vibewhl.instruments.rack import InstrumentRack, RackLayer

    # 1. All 58 built-in stages round-trip through MidiFXChain.to_preset()
    for stage_name, entry in sorted(midi_fx_catalog().items()):
        if entry.get("kind") != "midi_fx_stage":
            continue
        chain = MidiFXChain(seed=7)
        getattr(chain, stage_name)()
        preset = chain.to_preset(name=f"mfx_{stage_name}")
        rebuilt = build_midi_fx_chain_from_preset(preset)
        assert len(rebuilt) == 1
        assert rebuilt.stages[0].method_name == stage_name

    # 2. The five previously omitted stages round-trip across all persistence APIs
    omitted_five = (
        "cc_modulator",
        "chord_stacks",
        "melody_generator",
        "rhythm_generator",
        "strum",
    )
    five_chain = MidiFXChain(seed=11)
    for st in omitted_five:
        getattr(five_chain, st)()

    # MidiFXRack.to_preset()
    mfx_rack = MidiFXRack(
        chains=[MidiFXRackChain(name="main", midi_fx=five_chain.clone())],
        name="five_rack",
    )
    rebuilt_rack = build_midi_fx_rack_from_preset(mfx_rack.to_preset())
    assert [s.method_name for s in rebuilt_rack.chains[0].midi_fx.stages] == list(
        omitted_five
    )

    # InstrumentRack.to_preset()
    irack = InstrumentRack(
        layers=[
            RackLayer(
                name="lead",
                instrument=Synth("epiano"),
                midi_fx=five_chain.clone(),
            )
        ],
    )
    rebuilt_irack = build_instrument_from_preset(irack.to_preset())
    assert isinstance(rebuilt_irack, InstrumentRack)
    assert rebuilt_irack.layers[0].midi_fx is not None
    assert [s.method_name for s in rebuilt_irack.layers[0].midi_fx.stages] == list(
        omitted_five
    )

    # TrackTemplate.from_track(), Session.save_channel_strip(), and DAWproject round-trip
    s = Session(bpm=120.0, bars=2)
    pat = Pattern(
        notes=[NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=100)],
        name="p1",
    )
    s.add_track("keys", instrument=Synth("epiano"), midi_fx=five_chain.clone())
    s.add_clip(
        "keys",
        PatternClip(pattern=pat, start_beat=0.0, midi_fx=MidiFXChain(seed=3).strum()),
    )

    tpl = TrackTemplate.from_track(s.tracks["keys"], name="keys_tpl")
    assert [spec.type for spec in tpl.midi_fx] == list(omitted_five)

    strip_path = tmp_path / "keys_strip.json"
    s.save_channel_strip("keys", path=strip_path)
    assert strip_path.exists()

    dawp_path = tmp_path / "five_stages.dawproject"
    exp_report = export_dawproject(s, dawp_path)
    assert not any(
        "Failed to serialize" in issue.detail for issue in exp_report.dropped
    )

    loaded, imp_report = import_dawproject(dawp_path)
    assert imp_report.dropped == []
    assert loaded.tracks["keys"].midi_fx is not None
    assert [
        s_obj.method_name for s_obj in loaded.tracks["keys"].midi_fx.stages
    ] == list(omitted_five)
    loaded_clips = [
        c for c in loaded.tracks["keys"].clips if isinstance(c, PatternClip)
    ]
    assert len(loaded_clips) == 1
    assert loaded_clips[0].midi_fx is not None
    assert [s_obj.method_name for s_obj in loaded_clips[0].midi_fx.stages] == ["strum"]


def test_dawproject_records_dropped_interchange_issue_for_custom_midi_fx(
    tmp_path: Path,
) -> None:
    from vibewhl.assembly.dawproject import export_dawproject
    from vibewhl.assembly.session import Session
    from vibewhl.core.midi_fx import MidiFXChain
    from vibewhl.core.pattern import Pattern
    from vibewhl.core.playlist import PatternClip
    from vibewhl.core.timeline import NoteEvent
    from vibewhl.instruments.faust_synths import Synth

    def _custom_stage(notes, ccs, bends, **_kwargs):
        return notes, ccs, bends

    s = Session(bpm=120.0, bars=1)
    custom_track_mfx = MidiFXChain().add_stage(_custom_stage, name="custom_track_fn")
    custom_clip_mfx = MidiFXChain().add_stage(_custom_stage, name="custom_clip_fn")
    pat = Pattern(
        notes=[NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=100)],
        name="p1",
    )
    s.add_track("keys", instrument=Synth("epiano"), midi_fx=custom_track_mfx)
    s.add_clip(
        "keys",
        PatternClip(pattern=pat, start_beat=0.0, midi_fx=custom_clip_mfx),
    )

    dawp_path = tmp_path / "custom_mfx.dawproject"
    report = export_dawproject(s, dawp_path)
    assert report.is_lossless is False
    midi_fx_drops = [issue for issue in report.dropped if issue.category == "midi_fx"]
    assert any(
        issue.item == "keys_midi_fx" and "custom_track_fn" in issue.detail
        for issue in midi_fx_drops
    )
    assert any(
        issue.item == "keys_clip_0_midi_fx" and "custom_clip_fn" in issue.detail
        for issue in midi_fx_drops
    )


def test_midi_fx_rack_session_integration_validate_strips_and_inspect(
    tmp_path: Path,
) -> None:
    from vibewhl import NoteEvent, Pattern
    from vibewhl.assembly.session import Session
    from vibewhl.core.midi_fx import MidiFXChain
    from vibewhl.core.midi_fx_rack import MidiFXRack
    from vibewhl.core.playlist import PatternClip
    from vibewhl.core.validation import ValidationReport
    from vibewhl.instruments.faust_synths import Synth

    # 1. ValidationReport.extend accepts ValidationReport directly
    r1 = ValidationReport()
    r2 = ValidationReport()
    r2.add_error(code="test_err", location="loc", message="boom")
    r1.extend(r2)
    assert len(r1.errors) == 1
    assert r1.errors[0].code == "test_err"

    # 2. Session.validate() handles valid & invalid MidiFXRack on tracks and clips
    rack = MidiFXRack(name="split_rack")
    rack.add_chain(
        "low",
        MidiFXChain().pitch_transpose(semitones=12),
        low_note=0,
        high_note=59,
    )
    rack.add_chain(
        "high",
        MidiFXChain().strum(spread_beats=0.05),
        low_note=60,
        high_note=127,
    )
    clip_rack = MidiFXRack(name="clip_rack")
    clip_rack.add_chain("arp_layer", MidiFXChain().strum(spread_beats=0.05))

    pat = Pattern(
        notes=[NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=100)],
        name="p1",
    )
    sess = Session(bpm=120.0, bars=1)
    sess.add_track("keys", instrument=Synth("epiano"), midi_fx=rack)
    sess.add_clip("keys", PatternClip(pattern=pat, start_beat=0.0, midi_fx=clip_rack))
    report = sess.validate()
    assert report.ok, report.summary()

    # Invalid MidiFXRack propagates errors cleanly
    bad_rack = MidiFXRack(name="bad_rack")
    bad_rack.add_chain("broken", MidiFXChain(), low_note=80, high_note=40)
    sess.tracks["keys"].midi_fx = bad_rack
    bad_report = sess.validate()
    assert not bad_report.ok
    assert any(i.code == "invalid_midi_fx_rack_zone" for i in bad_report.errors)

    # Invalid type error hints mention both MidiFXChain and MidiFXRack
    sess.tracks["keys"].midi_fx = "not_a_rack"  # type: ignore[assignment]
    type_report = sess.validate()
    assert any(
        i.code == "invalid_track_midi_fx"
        and "MidiFXChain" in i.hint
        and "MidiFXRack" in i.hint
        for i in type_report.errors
    )

    # Restore valid rack and verify inspect / inspect_text / compact inspect
    sess.tracks["keys"].midi_fx = rack
    info = sess.inspect()
    keys_info = info["tracks"]["keys"]
    assert keys_info["midi_fx_stages"] == ["low:pitch_transpose", "high:strum"]
    assert len(keys_info["midi_fx_stage_details"]) == 2
    assert keys_info["midi_fx_stage_details"][0]["kind"] == "midi_fx_rack_chain"
    assert keys_info["midi_fx_rack"]["name"] == "split_rack"
    assert len(keys_info["midi_fx_rack"]["chains"]) == 2

    compact = sess.inspect(compact=True)
    assert compact["tracks"]["keys"]["midi_fx_rack"]["name"] == "split_rack"
    assert compact["tracks"]["keys"]["midi_fx_rack"]["chains"] == ["low", "high"]
    assert "MidiFXRack(split_rack, chains=2)" in sess.inspect_text()

    # 3. save_channel_strip / apply_channel_strip round-trip for MidiFXRack
    strip_path = tmp_path / "keys_rack.strip.json"
    strip_preset = sess.save_channel_strip("keys", path=strip_path)
    assert strip_preset.kind == "channel_strip"
    assert isinstance(strip_preset.params.get("midi_fx_rack_preset"), dict)

    sess2 = Session(bpm=120.0, bars=1)
    sess2.add_track("keys", instrument=Synth("epiano"))
    sess2.apply_channel_strip("keys", strip_path)
    restored = sess2.tracks["keys"].midi_fx
    assert isinstance(restored, MidiFXRack)
    assert restored.name == "split_rack"
    assert [c.name for c in restored.chains] == ["low", "high"]

    # 4. Backward compatibility with flat MidiFXChain channel strip
    sess_flat = Session(bpm=120.0, bars=1)
    sess_flat.add_track(
        "lead",
        instrument=Synth("epiano"),
        midi_fx=MidiFXChain().pitch_transpose(semitones=7),
    )
    flat_preset = sess_flat.save_channel_strip("lead")
    assert flat_preset.params.get("midi_fx_rack_preset") is None
    sess_flat2 = Session(bpm=120.0, bars=1)
    sess_flat2.add_track("lead", instrument=Synth("epiano"))
    sess_flat2.apply_channel_strip("lead", flat_preset)
    assert isinstance(sess_flat2.tracks["lead"].midi_fx, MidiFXChain)
    assert len(sess_flat2.tracks["lead"].midi_fx) == 1


def test_namfx_weights_json_disallowed_in_presets_and_track_templates(
    tmp_path: Path,
) -> None:
    """NamFX weights_json is blocked in FXStageSpec, presets, and TrackTemplates."""
    import json

    import pytest

    from vibewhl.assembly.track_template import TrackTemplate
    from vibewhl.core.presets import FXStageSpec, Preset
    from vibewhl.fx import FXChain
    from vibewhl.fx.presets import build_fx_chain_from_preset, fx_chain_to_specs

    canary = tmp_path / "inert_nam_canary.json"
    canary.write_text(json.dumps({"w1": [1.0, 1.0, 1.0, 1.0]}), encoding="utf-8")

    # 1. FXStageSpec rejects weights_json (including empty string)
    with pytest.raises(ValueError, match="weights_json"):
        FXStageSpec(type="NamFX", params={"weights_json": str(canary)})
    with pytest.raises(ValueError, match="weights_json"):
        FXStageSpec(type="NamFX", params={"weights_json": ""})

    # 2. build_fx_chain_from_preset rejects weights_json even if model_construct bypassed validation
    bypassed_stage = FXStageSpec.model_construct(
        type="NamFX", params={"weights_json": str(canary)}
    )
    bypassed_preset = Preset.model_construct(
        name="untrusted_nam_preset",
        kind="fx_chain",
        effects=[bypassed_stage],
        params={},
    )
    with pytest.raises(ValueError, match="weights_json"):
        build_fx_chain_from_preset(bypassed_preset)

    # 3. TrackTemplate.load(...).to_track_kwargs() rejects NamFX weights_json
    tpl_path = tmp_path / "untrusted_nam.template.json"
    tpl_payload = {
        "name": "untrusted_nam_track",
        "effects": [{"type": "NamFX", "params": {"weights_json": str(canary)}}],
    }
    tpl_path.write_text(json.dumps(tpl_payload), encoding="utf-8")
    with pytest.raises(ValueError, match="weights_json"):
        TrackTemplate.load(tpl_path).to_track_kwargs()

    # 4. Factory NamFX preset and fx_chain_to_specs round-trip still succeed
    valid_preset = Preset(
        name="valid_nam_preset",
        kind="fx_chain",
        effects=[FXStageSpec(type="NamFX", params={"model": "crunch_plex"})],
    )
    chain = build_fx_chain_from_preset(valid_preset)
    assert isinstance(chain, FXChain)
    specs = fx_chain_to_specs(chain)
    assert len(specs) == 1
    assert specs[0].type == "NamFX"
