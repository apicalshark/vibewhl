"""Tests for MIDI I/O, JSON presets, and full Session integration with built-in features."""

from __future__ import annotations

from pathlib import Path

from vibewhl import (
    DrumKit,
    FXChain,
    FXStageSpec,
    NoteEvent,
    NoteSpec,
    Preset,
    Session,
    Synth,
    Timeline,
    WavetableSynth,
    build_fx_chain_from_preset,
    build_instrument_from_preset,
    export_midi,
    import_midi,
    load_preset,
    notes_from_preset,
    save_preset,
)


def test_midi_export_and_import_roundtrip(tmp_path: Path) -> None:
    melody = [
        NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=100),
        NoteEvent(pitch=64, start_beat=1.0, duration_beats=0.5, velocity=90),
        NoteEvent(pitch=67, start_beat=1.5, duration_beats=1.5, velocity=110),
    ]
    drums = [
        NoteEvent(pitch=36, start_beat=0.0, duration_beats=0.5, velocity=120, channel=9),
        NoteEvent(pitch=38, start_beat=1.0, duration_beats=0.5, velocity=115, channel=9),
    ]
    mid_path = export_midi({"melody": melody, "drums": drums}, tmp_path / "song.mid", bpm=128.0)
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
            FXStageSpec(type="lomm", params={"depth": 0.35}),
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
        fx=FXChain().bass_booster(gain_db=3.0).lomm(depth=0.3),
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
        gain_db=-6.0,
    )
    bundle = sess.render(tmp_path / "render", target_lufs=-14.0)
    assert bundle.mix_path.exists()

    import numpy as np
    import pyloudnorm as pyln

    from vibewhl import SAMPLE_RATE, measure_true_peak_dbtp

    lufs = float(pyln.Meter(SAMPLE_RATE).integrated_loudness(bundle.mix.to_frames_channels().astype(np.float64)))
    assert abs(lufs - (-14.0)) <= 0.35
    assert measure_true_peak_dbtp(bundle.mix) <= -0.95


def test_midi_import_preserves_stepwise_tempo_and_playback_timing(tmp_path: Path) -> None:
    import mido
    import pytest

    tpb = 480
    mid = mido.MidiFile(type=1, ticks_per_beat=tpb)
    meta = mido.MidiTrack()
    meta.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(120.0), time=0))
    meta.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(60.0), time=4 * tpb))
    meta.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(150.0), time=2 * tpb))
    meta.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(meta)

    notes_tr = mido.MidiTrack()
    notes_tr.append(mido.MetaMessage("track_name", name="lead", time=0))
    notes_tr.append(mido.Message("note_on", channel=0, note=60, velocity=100, time=0))
    notes_tr.append(mido.Message("note_off", channel=0, note=60, velocity=0, time=8 * tpb))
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


def test_midi_export_approximates_linear_tempo_ramp_and_step_roundtrip(tmp_path: Path) -> None:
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
    tempo_msgs = [msg for msg in mid.tracks[0] if msg.is_meta and msg.type == "set_tempo"]
    # 0.0, 0.25, ..., 4.0 -> 17 discrete tempo events
    assert len(tempo_msgs) == 17
    assert mido.tempo2bpm(tempo_msgs[0].tempo) == pytest.approx(120.0, abs=0.1)
    assert mido.tempo2bpm(tempo_msgs[-1].tempo) == pytest.approx(60.0, abs=0.1)

    # Playback duration of the 8-beat note in MIDI approximates the exact integral
    expected_sec = tl.beats_to_seconds(8.0)
    assert mid.length == pytest.approx(expected_sec, abs=0.08)

    reimported = import_midi(ramp_path)
    assert reimported.to_timeline().beats_to_seconds(8.0) == pytest.approx(expected_sec, abs=0.08)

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
    assert [t for _, t in step_parsed.tempo_points] == pytest.approx([120.0, 120.0, 90.0], abs=0.1)
    assert step_parsed.to_timeline().beats_to_seconds(8.0) == pytest.approx(
        Timeline(bpm=120.0, tempo_points=step_points).beats_to_seconds(8.0),
        abs=1e-3,
    )


def test_midi_high_tempo_roundtrip_and_representability(tmp_path: Path) -> None:
    import mido
    import pytest

    notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=8.0, velocity=100)]

    # Constant high tempo above 400 BPM is preserved without clamping
    high_const_path = export_midi({"lead": notes}, tmp_path / "high_const.mid", bpm=480.0)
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
    assert [t for _, t in parsed_steps.tempo_points] == pytest.approx([480.0, 480.0, 600.0], abs=0.1)
    tl_steps = parsed_steps.to_timeline()
    # 4 beats @ 480 BPM (0.5s) + 4 beats @ 600 BPM (0.4s) = 0.9s
    assert tl_steps.beats_to_seconds(8.0) == pytest.approx(0.9, abs=1e-3)
    assert tl_steps.beats_to_seconds(8.0) == pytest.approx(mid_steps.length, abs=1e-3)

    # Unrepresentable MIDI tempos raise ValueError instead of silently clamping or overflowing
    for invalid_bpm in (0.0, -60.0, 1.0, 1e-308, 200_000_000.0, float("nan"), float("inf")):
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
    import pytest

    from vibewhl.fx.chain import ALLOWED_PRESET_STAGES

    assert isinstance(ALLOWED_PRESET_STAGES, frozenset)
    assert FXChain.stage_method_names() == ALLOWED_PRESET_STAGES
    assert len(ALLOWED_PRESET_STAGES) == 48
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
        ("parallel", {}),
        ("stage_method_names", {}),
        ("nonexistent_fx_stage", {}),
    ]
    for stage_type, params in disallowed_cases:
        preset = Preset(
            name=f"bad-{stage_type}",
            kind="fx_chain",
            effects=[FXStageSpec(type=stage_type, params=params)],
        )
        with pytest.raises(ValueError, match=stage_type):
            build_fx_chain_from_preset(preset)

    # Also verify rejection when loaded from an untrusted JSON file via load_preset.
    bad_json = tmp_path / "malicious_preset.json"
    bad_json.write_text(
        '{"name": "untrusted", "kind": "fx_chain", "effects": [{"type": "__init__", "params": {}}]}',
        encoding="utf-8",
    )
    loaded_bad = load_preset(bad_json)
    with pytest.raises(ValueError, match="__init__"):
        build_fx_chain_from_preset(loaded_bad)

    # Disallow arbitrary local filesystem paths via convolution_reverb(ir_path=...).
    ir_path_preset = Preset(
        name="bad-ir-path",
        kind="fx_chain",
        effects=[FXStageSpec(type="convolution_reverb", params={"ir_path": "/etc/passwd"})],
    )
    with pytest.raises(ValueError, match="ir_path"):
        build_fx_chain_from_preset(ir_path_preset)

    # Disallow non-JSON-safe arguments and unexpected keyword arguments.
    non_json_preset = Preset(
        name="bad-non-json",
        kind="fx_chain",
        effects=[FXStageSpec(type="gain", params={"gain_db": object()})],
    )
    with pytest.raises(ValueError, match="Non-JSON-safe"):
        build_fx_chain_from_preset(non_json_preset)

    bad_kw_preset = Preset(
        name="bad-kwarg",
        kind="fx_chain",
        effects=[FXStageSpec(type="gain", params={"gain_db": 0.0, "unexpected": 1})],
    )
    with pytest.raises(ValueError, match="unexpected"):
        build_fx_chain_from_preset(bad_kw_preset)

    # Valid presets including wrapper-level enabled/stage_mix and safe convolution_reverb continue to work.
    valid_preset = Preset(
        name="valid-chain",
        kind="fx_chain",
        effects=[
            FXStageSpec(type="lofi", params={"wow": 0.3, "tone": 0.5, "noise": 0.1}),
            FXStageSpec(type="lomm", params={"depth": 0.4, "enabled": False, "stage_mix": 0.5}),
            FXStageSpec(type="convolution_reverb", params={"preset": "concert_hall", "wet": 0.25}),
        ],
    )
    chain = build_fx_chain_from_preset(valid_preset)
    assert len(chain) == 3
    assert chain.stages[0].name == "lofi"
    assert chain.stages[1].name == "lomm"
    assert chain.stages[1].enabled is False
    assert chain.stages[1].mix == pytest.approx(0.5)
    assert chain.stages[2].name == "convolution_reverb"

