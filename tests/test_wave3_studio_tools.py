"""Wave 3 regression tests: Part E Studio Tools & Global DAW Parity (E1-E12)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from vibewhl.assembly import (
    SendRoute,
    Session,
    get_instrument_registry,
    midi_fx_catalog,
    modulator_catalog,
    replace_drums,
    studio_catalog,
)
from vibewhl.assembly.dawproject import export_dawproject, import_dawproject
from vibewhl.cli import app as cli_app
from vibewhl.core import (
    SAMPLE_RATE,
    AudioBuffer,
    AudioClip,
    AudioPitchMap,
    CCEvent,
    MathCombinerModulator,
    MidiFXChain,
    MidiFXRack,
    MSEGModulator,
    NoteEvent,
    Pattern,
    PatternClip,
    PitchBendEvent,
    PitchNote,
    Playlist,
    QuantizeModulator,
    SlewModulator,
    SmoothRandomModulator,
    Timeline,
    apply_mpe_expression,
    deserialize_modulator,
    evaluate_modulator,
    separate_stems,
    serialize_modulator,
    session_bass_player,
    session_drummer_player,
    session_keyboard_player,
)
from vibewhl.fx import (
    AudioEffectRack,
    FrequencySplitFX,
    FXChain,
    FXContainerContextProtocol,
    MasterPipeline,
    MidSideFX,
    ParallelFX,
    ParametricEQBand,
    measure_true_peak_dbtp,
    optical_leveler,
    parametric_eq,
)
from vibewhl.instruments import (
    ELECTRIC_PIANO_PRESETS,
    DrumSynth,
    ElectricPianoEngine,
    InstrumentRack,
    Synth,
)


def _sine_buf(freq: float = 440.0, dur_s: float = 0.5, amp: float = 0.5) -> AudioBuffer:
    n = int(SAMPLE_RATE * dur_s)
    t = np.arange(n, dtype=np.float32) / float(SAMPLE_RATE)
    sig = (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    return AudioBuffer(np.vstack([sig, sig]), SAMPLE_RATE)


def _pulse_buf(dur_s: float = 0.5) -> AudioBuffer:
    n = int(SAMPLE_RATE * dur_s)
    arr = np.zeros((2, n), dtype=np.float32)
    for pos in (0.05, 0.25):
        s0 = int(pos * SAMPLE_RATE)
        ln = min(1200, n - s0)
        t = np.arange(ln, dtype=np.float32) / float(SAMPLE_RATE)
        hit = (0.9 * np.sin(2.0 * np.pi * 80.0 * t) * np.exp(-t / 0.015)).astype(
            np.float32
        )
        arr[:, s0 : s0 + ln] += hit[np.newaxis, :]
    return AudioBuffer(arr, SAMPLE_RATE)


# -- E11: Shared FX container context protocol ---------------------------------


def test_e11_fx_container_context_protocol() -> None:
    buf = _sine_buf(330.0, 0.25)
    trig = _pulse_buf(0.25)
    tl = Timeline(bpm=128.0)

    for container in (
        FrequencySplitFX(
            crossovers=[400.0],
            chains=[FXChain().gain(0.0), FXChain().gain(0.0)],
        ),
        MidSideFX(mid_chain=FXChain().gain(0.0), side_chain=FXChain().gain(0.0)),
        ParallelFX(FXChain().gain(0.0), mix=0.5),
        AudioEffectRack().add_chain("main", FXChain().gain(0.0)),
    ):
        assert isinstance(container, FXContainerContextProtocol)
        assert getattr(container, "_accepts_fx_context", False) is True
        out = container.process(buf, timeline=tl, sidechain_trigger=trig)
        assert out.num_samples == buf.num_samples
        assert np.isfinite(out.data).all()


# -- E1: External sidechain DSP & track-targeted sidechain_only routing --------


def test_e1_external_sidechain_and_ghost_trigger(tmp_path: Path) -> None:
    pad = _sine_buf(220.0, 0.5, amp=0.5)
    kick_trig = _pulse_buf(0.5)

    # Direct DSP external sidechain parameter on optical_leveler & FXChain compressor
    leveled_no_sc = optical_leveler(pad, threshold_db=-24.0, ratio=6.0)
    leveled_sc = optical_leveler(
        pad, threshold_db=-24.0, ratio=6.0, sidechain=kick_trig
    )
    assert leveled_sc.num_samples == pad.num_samples
    assert not np.allclose(leveled_no_sc.data, leveled_sc.data)

    # Session track-targeted sidechain_only ghost trigger
    sess = Session(bpm=120.0, bars=1.0)
    sess.add_track(
        "ghost_kick",
        DrumSynth(),
        pattern=Pattern(
            notes=[
                NoteEvent(pitch=36, start_beat=0.0, duration_beats=0.25, velocity=120)
            ]
        ),
        sends={"pad": SendRoute(target="pad", gain_db=0.0, sidechain_only=True)},
    )
    sess.add_track(
        "pad",
        Synth("supersaw"),
        pattern=Pattern(
            notes=[NoteEvent(pitch=60, start_beat=0.0, duration_beats=4.0, velocity=90)]
        ),
        fx=FXChain().compressor(threshold_db=-24.0, ratio=6.0),
    )
    report = sess.validate()
    assert not report.errors
    bundle = sess.render(tmp_path / "e1_out", bypass_mastering=True)
    assert bundle.mix.num_samples > 0
    assert np.isfinite(bundle.mix.data).all()


# -- E10: Mastering maximizer + delivery_preset + verified 8x true peak --------


def test_e10_master_pipeline_maximizer_and_true_peak() -> None:
    buf = _sine_buf(200.0, 1.0, amp=0.6)
    pipe_base = MasterPipeline(
        delivery_preset="spotify",
        limiter_backend="maximizer",
        maximizer_character="punchy",
    )
    out_base, tp_base = pipe_base.process_with_true_peak(buf)
    measured_base = measure_true_peak_dbtp(out_base, oversample=8, quality="VHQ")
    assert out_base.num_samples == buf.num_samples
    assert tp_base is not None and abs(tp_base - measured_base) < 1e-4
    assert measured_base <= pipe_base.ceiling_dbtp + 0.3

    pipe = MasterPipeline(
        delivery_preset="spotify",
        limiter_backend="maximizer",
        maximizer_character="punchy",
        post_master_fx=FXChain().gain(2.0),
    )
    out, tp = pipe.process_with_true_peak(buf)
    measured_tp = measure_true_peak_dbtp(out, oversample=8, quality="VHQ")
    assert out.num_samples == buf.num_samples
    assert tp is not None and abs(tp - measured_tp) < 1e-4
    assert measured_tp <= pipe.ceiling_dbtp + 0.3


# -- E4: Unified Parametric EQ -------------------------------------------------


def test_e4_parametric_eq_shapes_ms_dynamic_linear() -> None:
    buf = _sine_buf(1000.0, 0.4, amp=0.4)
    bands = [
        ParametricEQBand(shape="low_cut", freq_hz=80.0, order=4),
        ParametricEQBand(shape="bell", freq_hz=1000.0, gain_db=-6.0, q=1.5),
        ParametricEQBand(
            shape="high_shelf",
            freq_hz=5000.0,
            gain_db=3.0,
            routing="side",
        ),
        ParametricEQBand(
            shape="bell",
            freq_hz=1000.0,
            gain_db=0.0,
            dynamic_range_db=-6.0,
            threshold_db=-24.0,
        ),
    ]
    out_zl = parametric_eq(buf, bands, phase_mode="zero_latency")
    out_lp = parametric_eq(buf, bands[:2], phase_mode="linear_phase", taps=257)
    out_chain = FXChain().parametric_eq(bands[:2]).process(buf)
    assert out_zl.rms_dbfs() < buf.rms_dbfs()
    assert out_lp.num_samples == buf.num_samples
    assert out_chain.num_samples == buf.num_samples


# -- E2: 6-stem separation, timeline drum replacement, and CLI commands --------


def test_e2_six_stem_separation_drum_replace_and_cli(tmp_path: Path) -> None:
    mix = _pulse_buf(1.0)
    res6 = separate_stems(mix, mode="6stem")
    assert set(res6.stems.keys()) == {
        "vocals",
        "drums",
        "bass",
        "guitar",
        "piano",
        "other",
    }
    for stem in res6.stems.values():
        assert stem.num_samples == mix.num_samples

    tl = Timeline(bpm=120.0, tempo_points=[(0.0, 120.0), (2.0, 130.0)])
    rep = replace_drums(mix, DrumSynth(), timeline=tl, phase_align=True)
    assert rep.audio.num_samples == mix.num_samples

    wav_in = tmp_path / "in.wav"
    mix.save_wav(wav_in)
    runner = CliRunner()
    r1 = runner.invoke(
        cli_app,
        [
            "separate-stems",
            str(wav_in),
            "--out-dir",
            str(tmp_path / "stems"),
            "--mode",
            "6stem",
        ],
    )
    assert r1.exit_code == 0, r1.output
    assert (tmp_path / "stems" / "guitar.wav").is_file()

    r2 = runner.invoke(
        cli_app,
        [
            "replace-drums",
            str(wav_in),
            "--out",
            str(tmp_path / "rep.wav"),
            "--bpm",
            "120",
        ],
    )
    assert r2.exit_code == 0, r2.output
    assert (tmp_path / "rep.wav").is_file()


# -- E5: AudioPitchMap & AudioClip.pitch_map -----------------------------------


def test_e5_audio_pitch_map_and_clip_integration() -> None:
    buf = _sine_buf(440.0, 0.5, amp=0.5)
    pmap = AudioPitchMap(
        notes=[
            PitchNote(
                start_sec=0.05,
                end_sec=0.45,
                detected_midi=69.0,
                pitch_shift_semitones=2.0,
                gain_db=-1.5,
            )
        ]
    )
    snapped = pmap.quantize_pitch(
        scale_pitch_classes=[0, 2, 4, 5, 7, 9, 11], amount=1.0
    )
    rendered = snapped.render(buf)
    assert rendered.num_samples == buf.num_samples
    events = snapped.to_note_events(bpm=120.0)
    assert len(events) == 1
    assert events[0].pitch == 71

    clip = AudioClip(source=buf, start_beat=0.0, pitch_map=snapped)
    seg = clip.render_segment(Timeline(bpm=120.0))
    assert seg.num_samples == buf.num_samples


def test_e5_audio_pitch_map_analyze_parity_and_edge_cases() -> None:
    """Vectorized AudioPitchMap.analyze handles sustained/alternating tones, silence, short & invalid inputs."""
    from vibewhl.core.pitch_map import _estimate_frame_f0_autocorr

    # 1. Sustained A4 (440 Hz -> MIDI 69) and clip integration
    a4 = _sine_buf(440.0, 0.8, amp=0.5)
    pm_a4 = AudioPitchMap.analyze(a4)
    assert len(pm_a4.notes) == 1
    assert pm_a4.notes[0].detected_midi == pytest.approx(69.0, abs=0.1)
    assert pm_a4.notes[0].confidence > 0.8

    clip_a4 = AudioClip(source=a4, start_beat=0.0)
    clip_pm = clip_a4.analyze_pitch_map()
    assert clip_pm.to_dict() == pm_a4.to_dict()

    # 2. Alternating two-note sequence (C4 -> G4) with silence gap
    c4 = _sine_buf(261.6256, 0.4, amp=0.5).data
    gap = np.zeros((2, int(0.15 * SAMPLE_RATE)), dtype=np.float32)
    g4 = _sine_buf(391.9954, 0.4, amp=0.5).data
    seq_buf = AudioBuffer(np.concatenate([c4, gap, g4], axis=1))
    pm_seq = AudioPitchMap.analyze(seq_buf)
    assert len(pm_seq.notes) == 2
    assert pm_seq.notes[0].detected_midi == pytest.approx(60.0, abs=0.15)
    assert pm_seq.notes[1].detected_midi == pytest.approx(67.0, abs=0.15)

    # 3. Verify exact parity against per-frame _estimate_frame_f0_autocorr on first frame
    win = 2048
    hann = np.hanning(win)
    mono = 0.5 * (a4.data[0].astype(np.float64) + a4.data[1].astype(np.float64))
    hz_ref, conf_ref = _estimate_frame_f0_autocorr(
        mono[:win] * hann, SAMPLE_RATE, 65.0, 1200.0
    )
    midi_ref = 69.0 + 12.0 * np.log2(hz_ref / 440.0)
    assert abs(pm_a4.notes[0].detected_midi - midi_ref) < 0.02
    assert abs(pm_a4.notes[0].confidence - conf_ref) < 0.02

    # 4. Silence returns empty notes
    silent = AudioBuffer(np.zeros((2, SAMPLE_RATE), dtype=np.float32))
    assert AudioPitchMap.analyze(silent).notes == []

    # 5. Short buffers: < 512 samples and 512..2047 samples
    tiny = AudioBuffer(a4.data[:, :256].copy())
    assert AudioPitchMap.analyze(tiny).notes == []
    short_ok = AudioBuffer(a4.data[:, :1024].copy())
    pm_short = AudioPitchMap.analyze(short_ok, min_note_sec=0.01)
    assert len(pm_short.notes) == 1
    assert pm_short.notes[0].detected_midi == pytest.approx(69.0, abs=0.2)

    # 6. Invalid fmin_hz >= fmax_hz returns empty notes cleanly
    assert AudioPitchMap.analyze(a4, fmin_hz=1200.0, fmax_hz=65.0).notes == []


# -- E8 & E9: MidiFXRack, MPE, Session Players, Unified MIDI FX & DAWproject ---


def test_e8_e9_midi_fx_rack_mpe_players_and_dawproject(tmp_path: Path) -> None:
    # MidiFXRack key-zone split + macro mapping
    rack = MidiFXRack(name="split_rack")
    rack.add_chain(
        "low", MidiFXChain().transpose(semitones=-12), low_note=0, high_note=59
    )
    rack.add_chain(
        "high", MidiFXChain().transpose(semitones=12), low_note=60, high_note=127
    )
    notes = [
        NoteEvent(pitch=48, start_beat=0.0, duration_beats=1.0),
        NoteEvent(pitch=64, start_beat=0.0, duration_beats=1.0),
    ]
    out_n, _, _ = rack.process(notes)
    assert sorted(n.pitch for n in out_n) == [36, 76]

    # MPE expression scaling & channel assignment
    mpe = apply_mpe_expression(
        notes,
        pitch_bend_offset=0.5,
        timbre_offset=0.4,
        pan_spread=0.5,
        assign_mpe_channels=True,
    )
    assert mpe[0].channel == 1 and mpe[1].channel == 2
    assert mpe[0].expression is not None and mpe[0].fine_pitch_cents == pytest.approx(
        50.0
    )

    # Chord-aware session players
    chords = [
        NoteEvent(pitch=60, start_beat=0.0, duration_beats=4.0),
        NoteEvent(pitch=64, start_beat=0.0, duration_beats=4.0),
        NoteEvent(pitch=67, start_beat=0.0, duration_beats=4.0),
    ]
    assert len(session_bass_player(chords)) >= 4
    assert len(session_keyboard_player(chords)) >= 3
    assert len(session_drummer_player(bars=2)) >= 4

    # E9: Dynamic midi_fx_catalog, empty-note generator support, target resolution, DAWproject round-trip
    mcat = midi_fx_catalog()
    assert "quantize" in mcat and "mpe_expression" in mcat
    sess = Session(bpm=120.0, bars=2.0)
    pl = Playlist()
    pl.add_clip(
        "lead",
        PatternClip(
            pattern=Pattern(
                notes=[NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0)]
            ),
            start_beat=0.0,
            midi_fx=MidiFXChain().transpose(semitones=2),
        ),
    )
    sess.playlist = pl
    sess.add_track(
        "lead", Synth("supersaw"), midi_fx=MidiFXChain().transpose(semitones=5)
    )
    owner_kind, owner, target_kind, detail = sess._resolve_target(
        "midi_fx:0.semitones", default_owner_kind="track", default_owner="lead"
    )
    assert (owner_kind, owner, target_kind) == ("track", "lead", "midi_fx")
    assert detail == (0, "semitones")

    dp = tmp_path / "midi_fx_rt.dawproject"
    export_dawproject(sess, dp)
    imported, _ = import_dawproject(dp)
    assert imported.tracks["lead"].midi_fx is not None
    assert len(imported.tracks["lead"].midi_fx) == 1


# -- E3: Modulator Expansion & Device-Scoped Rack Slots ------------------------


def test_e3_modulators_and_rack_preset_persistence() -> None:
    tl = Timeline(bpm=120.0)
    n = 2400
    mseg = MSEGModulator(points=[(0.0, 0.0), (0.5, 1.0), (1.0, 0.25)], length_beats=2.0)
    smooth = SmoothRandomModulator(rate_hz=4.0, seed=7)
    slew = SlewModulator(source=mseg, rise_ms=10.0, fall_ms=20.0)
    quant = QuantizeModulator(source=mseg, steps=4)
    comb = MathCombinerModulator(source_a=mseg, source_b=smooth, op="avg")

    for mod in (mseg, smooth, slew, quant, comb):
        sig = evaluate_modulator(mod, tl, n)
        assert sig.shape == (n,) and np.isfinite(sig).all()
        rt = deserialize_modulator(serialize_modulator(mod))
        assert type(rt) is type(mod)

    assert "MSEGModulator" in modulator_catalog()

    # AudioEffectRack & InstrumentRack device-scoped modulator slots + Preset round-trip
    fx_rack = AudioEffectRack().add_chain("a", FXChain().gain(0.0))
    fx_rack.add_modulator("m1", mseg).route_modulator("m1", "macro_1", amount=0.5)
    p_fx = fx_rack.to_preset()
    fx_rack2 = AudioEffectRack.from_preset(p_fx)
    assert "m1" in fx_rack2._modulators and len(fx_rack2._mod_routes) == 1

    inst_rack = InstrumentRack(name="mod_inst")
    inst_rack.add_layer(Synth("supersaw"), name="l1")
    inst_rack.add_modulator("m1", mseg).route_modulator("m1", "macro_1", amount=0.5)
    p_inst = inst_rack.to_preset()
    inst_rack2 = InstrumentRack.from_preset(p_inst)
    assert "m1" in inst_rack2.modulators and len(inst_rack2.mod_routes) == 1


# -- E6: ElectricPianoEngine ---------------------------------------------------


def test_e6_electric_piano_engine_and_registry() -> None:
    assert {"rhodes_mk1", "wurlitzer_200a", "clavinet_d6", "studio_grand"} <= set(
        ELECTRIC_PIANO_PRESETS
    )
    ep = ElectricPianoEngine(preset="rhodes_mk1")
    buf = ep.render(
        [NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=100)],
        timeline=Timeline(bpm=120.0),
        duration_seconds=0.5,
    )
    assert buf.peak_dbfs() > -60.0 and np.isfinite(buf.data).all()
    p = ep.to_preset()
    ep2 = ElectricPianoEngine.from_preset(p)
    assert ep2.model == ep.model and ep2.preset_name == "rhodes_mk1"
    assert "ElectricPianoEngine" in get_instrument_registry().list_entries()


# -- E12: DrumSynth Pro Parity -------------------------------------------------


def test_e12_drum_synth_automation_cc_choke_pad_fx_stems() -> None:
    ds = DrumSynth(name="kit_pro")
    ds.set_choke_group(42, 1).set_choke_group(46, 1)
    ds.set_pad_fx(36, FXChain().gain(1.5))
    ds.pad_output_bus[36] = "kick_bus"
    ds.pad_output_bus[38] = "snare_bus"

    tl = Timeline(bpm=120.0)
    n = SAMPLE_RATE // 2
    notes = [
        NoteEvent(pitch=36, start_beat=0.0, duration_beats=0.25, velocity=110),
        NoteEvent(pitch=38, start_beat=0.5, duration_beats=0.25, velocity=100),
        NoteEvent(pitch=46, start_beat=0.0, duration_beats=0.5, velocity=95),
        NoteEvent(pitch=42, start_beat=0.25, duration_beats=0.1, velocity=95),
    ]
    buf = ds.render(
        notes,
        timeline=tl,
        duration_seconds=0.5,
        cc_events=[CCEvent(beat=0.0, controller=7, value=110)],
        pitch_bends=[PitchBendEvent(beat=0.0, semitones=1.0)],
        param_automation={"gain_db": np.full(n, -1.0, dtype=np.float32)},
    )
    assert buf.peak_dbfs() > -60.0 and np.isfinite(buf.data).all()
    stems = ds.render_stems(notes, timeline=tl, duration_seconds=0.5)
    assert "kick_bus" in stems and "snare_bus" in stems
    assert "DrumSynth" in get_instrument_registry().list_entries()
    assert "gain_db" in DrumSynth.default_parameter_specs()


# -- E7: Channel/Bus Strip Presets & Unified studio_catalog --------------------


def test_e7_channel_bus_strips_and_studio_catalog(tmp_path: Path) -> None:
    sess = Session(bpm=120.0, bars=1.0)
    sess.add_bus("drums_bus", fx=FXChain().gain(-1.0))
    sess.add_track(
        "lead",
        Synth("supersaw"),
        fx=FXChain().highpass(100.0),
        midi_fx=MidiFXChain().transpose(semitones=3),
        pan=-0.25,
    )
    sess.add_track("lead_copy", Synth("pluck"))
    strip = sess.save_channel_strip("lead", path=tmp_path / "lead.strip.json")
    assert strip.kind == "channel_strip"
    sess.apply_channel_strip("lead_copy", tmp_path / "lead.strip.json")
    assert sess.tracks["lead_copy"].pan == pytest.approx(-0.25)
    assert sess.tracks["lead_copy"].midi_fx is not None

    bus_strip = sess.save_bus_strip("drums_bus")
    assert bus_strip.kind == "bus_strip"
    sess.add_bus("drums_bus_2")
    sess.apply_bus_strip("drums_bus_2", bus_strip)
    assert sess.buses["drums_bus_2"].fx is not None

    cat = studio_catalog(user_preset_dirs=[str(tmp_path)], query="lead")
    assert len(cat) >= 1


def test_task8_session_wrapped_modulator_context_and_preview_detection(
    tmp_path: Path,
) -> None:
    """Task 8: Session resolves trigger/gate/notes for wrapped modulators and preview marks them dynamic."""
    from vibewhl.assembly._session_preview_window import _is_dynamic_modulator
    from vibewhl.core.modulation import (
        ADSRModulator,
        EnvelopeFollower,
        MathCombinerModulator,
        SlewModulator,
        VelocityModulator,
    )

    slew_env = SlewModulator(source=EnvelopeFollower(attack_ms=2.0, release_ms=30.0))
    comb_adsr = MathCombinerModulator(
        source_a=ADSRModulator(
            attack=0.01, decay=0.05, sustain=0.5, release=0.05, unit="seconds"
        ),
        source_b=VelocityModulator(),
        op="add",
    )
    assert _is_dynamic_modulator(slew_env)
    assert _is_dynamic_modulator(comb_adsr)

    from vibewhl.core.pattern import Pattern

    sess = Session(bpm=120.0, bars=1.0)
    sess.add_track(
        "kick",
        AudioBuffer(np.full((2, SAMPLE_RATE * 2), 0.5, dtype=np.float32)),
    )
    sess.add_track(
        "pad",
        Synth("supersaw"),
        pattern=Pattern(
            notes=[
                NoteEvent(pitch=60, start_beat=0.0, duration_beats=2.0, velocity=110)
            ]
        ),
    )
    sess.add_modulation(
        "pad.gain_db",
        source=slew_env,
        trigger="kick",
        depth=-6.0,
        mode="add",
    )
    sess.add_modulation(
        "pad.pan",
        source=comb_adsr,
        depth=0.25,
        mode="add",
    )
    bundle = sess.render(tmp_path, bypass_mastering=True)
    assert bundle.mix.num_samples > 0
    assert np.all(np.isfinite(bundle.mix.data))
    prev = sess.render_preview(beats=(0.0, 2.0))
    assert prev.mix.num_samples > 0
    assert np.all(np.isfinite(prev.mix.data))
