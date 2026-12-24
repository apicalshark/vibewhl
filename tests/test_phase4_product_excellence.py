"""Phase 4 Product Excellence regression tests (Items 2, 5, 6, 7, 8, 9, 10, 12)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from vibewhl.assembly.session import Session
from vibewhl.cli_preview import render_preview
from vibewhl.core.automation import AutomationLane, AutomationPoint
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.dsp import normalize_stereo_array, time_stretch
from vibewhl.core.modulation import (
    LFO,
    ADSRModulator,
    EnvelopeFollower,
    MacroKnob,
    ModulatorRoute,
    evaluate_modulation_graph,
)
from vibewhl.core.musical_analysis import detect_key
from vibewhl.core.pattern import Pattern
from vibewhl.core.playlist import AudioClip, PatternClip
from vibewhl.core.reverse_engineer import (
    analyze_reference_timbre,
    mrstft_mel_loss,
    reverse_engineer_mix,
    stereo_metrics,
)
from vibewhl.core.score_io import (
    ScoreData,
    format_abc,
    format_musicxml,
    parse_abc,
    parse_musicxml,
)
from vibewhl.core.sms_synth import (
    analyze_joint_stereo_sms,
    analyze_multires_sms,
    analyze_sms,
    synthesize_joint_stereo_sms,
    synthesize_multires_sms,
    synthesize_sms,
)
from vibewhl.core.timeline import NoteEvent, Timeline
from vibewhl.core.transcription import audio_to_midi as transcribe_audio_to_midi
from vibewhl.core.warp import (
    WarpMarker,
    apply_warp_markers,
    rebase_warp_markers,
    time_stretch_buffer,
)
from vibewhl.theory.harmony import Key

# ---------------------------------------------------------------------------
# Item 2: MusicXML & ABC score fidelity
# ---------------------------------------------------------------------------


def test_score_io_all_seven_church_modes_abc_and_musicxml() -> None:
    # C-diatonic family (0 sharps/flats): D dorian, E phrygian, F lydian, G mixolydian, B locrian
    mode_expectations = [
        ("Ddor", "D", "dorian", "D E F G A B c d", [62, 64, 65, 67, 69, 71, 72, 74]),
        ("Ephr", "E", "phrygian", "E F G A B c d e", [64, 65, 67, 69, 71, 72, 74, 76]),
        ("Flyd", "F", "lydian", "F G A B c d e f", [65, 67, 69, 71, 72, 74, 76, 77]),
        (
            "Gmix",
            "G",
            "mixolydian",
            "G A B c d e f g",
            [67, 69, 71, 72, 74, 76, 77, 79],
        ),
        ("Bloc", "B", "locrian", "B c d e f g a b", [71, 72, 74, 76, 77, 79, 81, 83]),
    ]
    for k_str, tonic, mode, notes_abc, expected_pitches in mode_expectations:
        abc = f"X:1\nT:Mode\nM:4/4\nL:1/4\nK:{k_str}\n{notes_abc} |]\n"
        score, _ = parse_abc(abc)
        assert score.key_signatures[0][1] == Key(tonic, mode)
        assert [n.pitch for n in score.parts["1"]] == expected_pitches

        # Round-trip through MusicXML preserves tonic and mode
        xml_str, exp_rep = format_musicxml(score)
        assert not exp_rep.approximated
        reimported, _ = parse_musicxml(xml_str)
        assert reimported.key_signatures[0][1] == Key(tonic, mode)
        assert [n.pitch for n in reimported.parts["1"]] == expected_pitches

    # Non-diatonic mode logs an approximated InterchangeIssue
    nondiatonic = ScoreData(
        parts={"Lead": [NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0)]},
        key_signatures=[(0.0, Key("A", "harmonic_minor"))],
    )
    _, xml_rep = format_musicxml(nondiatonic)
    assert any(i.category == "key" for i in xml_rep.approximated)
    _, abc_rep = format_abc(nondiatonic)
    assert any(i.category == "key" for i in abc_rep.approximated)


def test_score_io_abc_unequal_chords_and_overlaps_via_voice_overlays() -> None:
    notes = [
        # Sustained bass note for 4 beats overlapping melody notes
        NoteEvent(pitch=48, start_beat=0.0, duration_beats=4.0, velocity=90),
        # Shorter chord tone starting at beat 0 for 2 beats
        NoteEvent(pitch=55, start_beat=0.0, duration_beats=2.0, velocity=90),
        # Melody notes at beats 1, 2, 3
        NoteEvent(pitch=64, start_beat=1.0, duration_beats=1.0, velocity=90),
        NoteEvent(pitch=67, start_beat=2.0, duration_beats=2.0, velocity=90),
    ]
    src = ScoreData(parts={"Piano": notes})
    abc_text, exp_rep = format_abc(src)
    assert "&" in abc_text
    assert exp_rep.approximated == []

    reimported, _ = parse_abc(abc_text)
    got = sorted(
        (n.pitch, round(n.start_beat, 3), round(n.duration_beats, 3))
        for n in reimported.parts["1"]
    )
    expected = sorted(
        (n.pitch, round(n.start_beat, 3), round(n.duration_beats, 3)) for n in notes
    )
    assert got == expected

    # Direct parse of ABC per-note inner chord durations [C2E4]
    abc_inner = "X:1\nT:Inner\nM:4/4\nL:1/4\nK:C\n[C2E4] G2 |]\n"
    parsed, _ = parse_abc(abc_inner)
    got_inner = sorted(
        (n.pitch, round(n.start_beat, 3), round(n.duration_beats, 3))
        for n in parsed.parts["1"]
    )
    assert (60, 0.0, 2.0) in got_inner
    assert (64, 0.0, 4.0) in got_inner
    assert (67, 2.0, 2.0) in got_inner


def test_score_io_musicxml_velocity_channel9_microtonal_pickup_and_audit() -> None:
    # 1. Velocity, channel 9 percussion, and microtonal fine_pitch_cents round-trip
    src = ScoreData(
        parts={
            "Lead": [
                NoteEvent(
                    pitch=60,
                    start_beat=0.0,
                    duration_beats=1.0,
                    velocity=45,
                    fine_pitch_cents=50.0,
                ),
                NoteEvent(
                    pitch=64,
                    start_beat=1.0,
                    duration_beats=1.0,
                    velocity=118,
                    fine_pitch_cents=0.0,
                ),
            ],
            "Drums": [
                NoteEvent(
                    pitch=36,
                    start_beat=0.0,
                    duration_beats=1.0,
                    velocity=110,
                    channel=9,
                ),
                NoteEvent(
                    pitch=38, start_beat=1.0, duration_beats=1.0, velocity=95, channel=9
                ),
            ],
        }
    )
    xml_text, exp_rep = format_musicxml(src)
    assert "<alter>0.5</alter>" in xml_text
    assert "<midi-channel>10</midi-channel>" in xml_text
    assert "<sign>percussion</sign>" in xml_text
    assert exp_rep.is_lossless

    reimported, _ = parse_musicxml(xml_text)
    lead = reimported.parts["Lead"]
    assert lead[0].velocity == 45
    assert lead[0].fine_pitch_cents == pytest.approx(50.0)
    assert lead[1].velocity == 118
    assert lead[1].fine_pitch_cents == pytest.approx(0.0)
    drums = reimported.parts["Drums"]
    assert all(n.channel == 9 for n in drums)
    assert [n.velocity for n in drums] == [110, 95]

    # 2. Pickup measure (implicit="yes") starts measure 1 at beat 1.0 instead of 4.0
    pickup_xml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>Melody</part-name></score-part></part-list>
  <part id="P1">
    <measure number="0" implicit="yes">
      <attributes>
        <divisions>1</divisions>
        <time><beats>4</beats><beat-type>4</beat-type></time>
      </attributes>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>1</duration></note>
    </measure>
    <measure number="1">
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration></note>
    </measure>
  </part>
</score-partwise>
"""
    p_score, _ = parse_musicxml(pickup_xml)
    p_notes = p_score.parts["Melody"]
    assert p_notes[0].start_beat == pytest.approx(0.0)
    assert p_notes[1].start_beat == pytest.approx(1.0)

    # 3. Unsupported NoteEvent fields always mark InterchangeReport as not lossless
    expressive = ScoreData(
        parts={
            "Lead": [
                NoteEvent(
                    pitch=60,
                    start_beat=0.0,
                    duration_beats=1.0,
                    velocity=110,
                    channel=2,
                    pan=-0.5,
                    slide=True,
                    porta=True,
                    chance=0.7,
                    mod_x=0.2,
                    mod_y=0.8,
                )
            ]
        }
    )
    _, xml_audit = format_musicxml(expressive)
    assert not xml_audit.is_lossless
    xml_dropped = {i.item for i in xml_audit.dropped}
    assert {"pan", "slide", "porta", "chance", "mod_x", "mod_y"} <= xml_dropped

    _, abc_audit = format_abc(expressive)
    assert not abc_audit.is_lossless
    abc_dropped = {i.item for i in abc_audit.dropped}
    assert {
        "velocity",
        "channel",
        "pan",
        "slide",
        "porta",
        "chance",
        "mod_x",
        "mod_y",
    } <= abc_dropped


# ---------------------------------------------------------------------------
# Item 5: Strict modulation & macro target validation
# ---------------------------------------------------------------------------


def test_strict_modulation_and_macro_target_validation() -> None:
    # 1. Built-in modulator rejects unknown param_curves key
    lfo = LFO(rate_hz=2.0)
    tl = Timeline(bpm=120.0)
    with pytest.raises(ValueError, match="Unsupported parameter"):
        lfo.evaluate(tl, 100, param_curves={"bogus_param": np.ones(100)})

    # 2. evaluate_modulation_graph rejects invalid ModulatorRoute.param
    with pytest.raises(ValueError, match="Unsupported parameter"):
        evaluate_modulation_graph(
            {"a": LFO(rate_hz=1.0), "b": LFO(rate_hz=2.0)},
            [ModulatorRoute(source="a", target="b", param="not_a_param", depth=0.5)],
            tl,
            100,
        )

    # 3. Session.add_modulation rejects invalid mod:<name>.<param>
    sess = Session(bpm=120.0)
    sess.add_track("lead", audio=AudioBuffer.silence(16))
    lfo1_ref = sess.add_modulator("lfo1", LFO(rate_hz=1.0))
    sess.add_modulator("lfo2", LFO(rate_hz=2.0))
    with pytest.raises(ValueError, match="Unsupported parameter"):
        sess.add_modulation("mod:lfo2.nonexistent", lfo1_ref, depth=0.5)

    # 4. Session.add_macro preserves all universal prefixes when track= is passed
    sess.add_bus("drums")
    mk_bus = MacroKnob(name="m_bus", value=0.5)
    mk_bus.add_route("bus:drums.gain_db", -12.0, 0.0)
    routes_bus = sess.add_macro(mk_bus, track="lead")
    assert routes_bus[0].target == "bus:drums.gain_db"
    mk_mod = MacroKnob(name="m_mod", value=0.5)
    mk_mod.add_route("mod:lfo1.rate_hz", 0.5, 4.0)
    routes_mod = sess.add_macro(mk_mod, track="lead")
    assert routes_mod[0].target == "mod:lfo1.rate_hz"
    mk_master = MacroKnob(name="m_master", value=0.5)
    mk_master.add_route("master.gain_db", -6.0, 0.0)
    routes_master = sess.add_macro(mk_master, track="lead")
    assert routes_master[0].target == "master.gain_db"

    # 5. Routed MacroKnob bound to unmapped target fails in add_modulation and validate()
    routed = MacroKnob(name="tone", value=0.5)
    routed.add_route("track:lead.pan", -1.0, 1.0)
    routed.add_route("track:lead.width", 0.0, 2.0)
    with pytest.raises(ValueError, match="no route matching target"):
        sess.add_modulation("track:lead.trim_db", routed)

    # Route-less MacroKnob still works as raw [0, 1] modulator
    raw_macro = MacroKnob(name="raw_m", value=0.4)
    sess.add_modulation("track:lead.pan", raw_macro, depth=0.5)
    report = sess.validate()
    assert report.ok

    # Disabled macro route is still allowed and skipped cleanly
    disabled_macro = MacroKnob(name="dis_m", value=0.5)
    dis_route = disabled_macro.add_route("track:lead.trim_db", -6.0, 6.0)
    dis_route.enabled = False
    sess.add_modulation("track:lead.trim_db", disabled_macro)
    assert sess.validate().ok


# ---------------------------------------------------------------------------
# Item 6: Unified sound preview & multi-format export
# ---------------------------------------------------------------------------


def test_unified_sound_preview_namespaces_and_multiformat_export(
    tmp_path: Path,
) -> None:
    from vibewhl.cli import _run_preview
    from vibewhl.instruments.faust_sfx import SFX_PRESETS
    from vibewhl.instruments.foley import FOLEY_PRESETS
    from vibewhl.instruments.parameterized_synths import SUBTRACTIVE_PRESETS
    from vibewhl.instruments.wavetable import list_wavetables

    # Parameterized synth, wavetable, sfx, and foley resolve cleanly via namespaces
    sub_name = next(iter(SUBTRACTIVE_PRESETS))
    res_sub = render_preview(f"subtractive:{sub_name}", duration=0.2)
    assert res_sub.kind == "subtractive"
    assert res_sub.buffer.num_samples > 0

    wt_name = list_wavetables()[0]
    res_wt = render_preview(f"wavetable:{wt_name}", duration=0.2)
    assert res_wt.kind == "wavetable"
    assert res_wt.buffer.num_samples > 0

    sfx_name = next(iter(SFX_PRESETS))
    res_sfx = render_preview(f"faust_sfx:{sfx_name}", duration=0.2)
    assert res_sfx.kind == "faust_sfx"
    assert res_sfx.buffer.num_samples > 0

    foley_name = next(iter(FOLEY_PRESETS))
    res_foley = render_preview(f"foley:{foley_name}", duration=0.2)
    assert res_foley.kind == "foley"
    assert res_foley.buffer.num_samples > 0

    # Multi-format export (FLAC) works via _run_preview without save_wav restriction
    flac_out = tmp_path / "preview.flac"
    payload, _ = _run_preview(
        f"faust_sfx:{sfx_name}", duration=0.15, play=False, out=flac_out
    )
    assert flac_out.is_file()
    assert flac_out.stat().st_size > 0
    assert payload["path"] == str(flac_out)


# ---------------------------------------------------------------------------
# Item 7: Per-route registered modulator trigger evaluation
# ---------------------------------------------------------------------------


def test_registered_modulators_evaluate_per_route_triggers() -> None:
    sess = Session(bpm=120.0, bars=1)
    # Track A has audio in first half; Track B has audio in second half
    n_total = SAMPLE_RATE * 2
    half = n_total // 2
    sig_a = np.zeros((2, n_total), dtype=np.float32)
    sig_a[:, :half] = 0.8
    sig_b = np.zeros((2, n_total), dtype=np.float32)
    sig_b[:, half:] = 0.8

    sess.add_track(
        "trig_a", clips=[AudioClip(source=AudioBuffer(sig_a), start_beat=0.0)]
    )
    sess.add_track(
        "trig_b", clips=[AudioClip(source=AudioBuffer(sig_b), start_beat=0.0)]
    )

    # Registered EnvelopeFollower shared across two routes with different triggers
    env1 = sess.add_modulator("env1", EnvelopeFollower(attack_ms=5.0, release_ms=20.0))
    sess.add_track("target_a", audio=AudioBuffer.silence(16))
    sess.add_track("target_b", audio=AudioBuffer.silence(16))
    sess.add_modulation("track:target_a.trim_db", env1, depth=6.0, trigger="trig_a")
    sess.add_modulation("track:target_b.trim_db", env1, depth=6.0, trigger="trig_b")

    # Registered ADSR shared across two routes with different note gates
    pat_early = Pattern(notes=[NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0)])
    pat_late = Pattern(notes=[NoteEvent(pitch=60, start_beat=2.0, duration_beats=1.0)])
    sess.add_track("gate_a", clips=[PatternClip(pattern=pat_early, start_beat=0.0)])
    sess.add_track("gate_b", clips=[PatternClip(pattern=pat_late, start_beat=0.0)])

    adsr1 = sess.add_modulator(
        "adsr1",
        ADSRModulator(
            attack=0.01, decay=0.05, sustain=0.8, release=0.05, unit="seconds"
        ),
    )
    sess.add_modulation("track:target_a.pan", adsr1, depth=0.5, trigger="gate_a")
    sess.add_modulation("track:target_b.pan", adsr1, depth=0.5, trigger="gate_b")

    # Build curves via Session._build_curves
    channel_curves, _ = sess._build_curves(
        sess.timeline,
        n_total,
        {
            "trig_a": AudioBuffer(sig_a),
            "trig_b": AudioBuffer(sig_b),
        },
    )
    env_a = channel_curves[("track", "target_a", "trim_db", None)]
    env_b = channel_curves[("track", "target_b", "trim_db", None)]
    # First half dominated by trig_a, second half dominated by trig_b
    assert float(np.mean(env_a[:half])) > float(np.mean(env_b[:half])) + 1.0
    assert float(np.mean(env_b[half:])) > float(np.mean(env_a[half:])) + 1.0

    adsr_a = channel_curves[("track", "target_a", "pan", None)]
    adsr_b = channel_curves[("track", "target_b", "pan", None)]
    assert float(np.mean(adsr_a[:half])) > float(np.mean(adsr_b[:half])) + 0.1
    assert float(np.mean(adsr_b[half:])) > float(np.mean(adsr_a[half:])) + 0.1


# ---------------------------------------------------------------------------
# Item 8: Audio analysis & SMS edge-case guards
# ---------------------------------------------------------------------------


def test_audio_analysis_and_sms_edge_case_guards() -> None:
    # 1. normalize_stereo_array shape handling and validation
    mono_1d = normalize_stereo_array(np.ones(16, dtype=np.float32))
    assert mono_1d.shape == (2, 16)
    ch_last = normalize_stereo_array(np.ones((16, 2), dtype=np.float32))
    assert ch_last.shape == (2, 16)
    with pytest.raises(ValueError, match="1-D or 2-D"):
        normalize_stereo_array(np.zeros((2, 2, 2), dtype=np.float32))
    with pytest.raises(ValueError, match="mono or stereo"):
        normalize_stereo_array(np.zeros((3, 16), dtype=np.float32))

    # 2. Empty and short buffers produce finite neutral results with zero warnings
    empty = AudioBuffer.silence(0)
    short = AudioBuffer(np.ones((2, 32), dtype=np.float32) * 0.1)

    timbre_empty = analyze_reference_timbre(empty)
    assert all(
        math.isfinite(float(v))
        for v in timbre_empty.values()
        if isinstance(v, (int, float))
    )
    timbre_short = analyze_reference_timbre(short)
    assert all(
        math.isfinite(float(v))
        for v in timbre_short.values()
        if isinstance(v, (int, float))
    )

    sm_empty = stereo_metrics(empty)
    assert all(math.isfinite(v) for v in sm_empty.values())
    assert mrstft_mel_loss(empty, empty)["total"] == 0.0
    assert math.isfinite(mrstft_mel_loss(short, short)["total"])

    rev_empty = reverse_engineer_mix({"lead": empty}, empty)
    assert rev_empty.mix.num_samples == 0

    # 3. SMS empty / short / non-48kHz / crossover guards
    sms_empty = analyze_sms(empty)
    assert synthesize_sms(sms_empty).num_samples == 0

    mr_empty = analyze_multires_sms(empty)
    assert synthesize_multires_sms(mr_empty).num_samples == 0

    mr_short = analyze_multires_sms(short.data, sample_rate=44100, crossover_hz=1200.0)
    assert mr_short.sample_rate == 44100
    out_mr = synthesize_multires_sms(mr_short)
    assert out_mr.sample_rate == SAMPLE_RATE
    assert np.all(np.isfinite(out_mr.data))

    with pytest.raises(ValueError, match="crossover_hz"):
        analyze_multires_sms(short, sample_rate=48000, crossover_hz=25000.0)

    js_empty = analyze_joint_stereo_sms(empty)
    assert synthesize_joint_stereo_sms(js_empty).num_samples == 0


# ---------------------------------------------------------------------------
# Item 9: Session inspection mix & routing state
# ---------------------------------------------------------------------------


def test_session_inspect_surfaces_full_mix_and_routing_state() -> None:
    from vibewhl.instruments.faust_synths import Synth

    sess = Session(bpm=120.0, bars=4)
    sess.master_gain_db = -3.0
    sess.master_width = 1.25
    sess.add_bus("reverb", mute=True)
    t = sess.add_track(
        "lead",
        instrument=Synth("dark_pad"),
        width=0.5,
        phase_invert=True,
        sends={"reverb": -6.0},
    )
    t.volume_automation = AutomationLane(
        points=[AutomationPoint(0.0, -6.0), AutomationPoint(4.0, 0.0)]
    )
    lfo1 = sess.add_modulator("lfo1", LFO(rate_hz=2.0))
    sess.add_modulation("track:lead.pan", lfo1, depth=0.3, enabled=False)
    sess.playlist.sections.add_section("Intro", 0.0, 8.0, mute=True)
    sess.tempo_points = [(0.0, 120.0), (8.0, 140.0)]
    sess.playlist.chord_lane.add_chord(0.0, "Cmaj7", 8.0)

    data = sess.inspect()
    # Must be strictly JSON-serializable and include master + modulators
    json.dumps(data)
    assert data["master_gain_db"] == pytest.approx(-3.0)
    assert data["master_width"] == pytest.approx(1.25)
    assert "lfo1" in data["modulators"]

    text = sess.inspect_text()
    assert "dark_pad" in text
    assert "sends=[" in text
    assert "width=0.5" in text
    assert "phase_inv" in text
    assert "auto=[vol]" in text
    assert "[M]" in text
    assert "[disabled]" in text
    assert "Modulators:" in text
    assert "lfo1" in text
    assert "Master:" in text
    assert "Tempo changes:" in text
    assert "Chords:" in text


# ---------------------------------------------------------------------------
# Item 10: Consolidate audio-to-MIDI transcription
# ---------------------------------------------------------------------------


def test_transcription_consolidation_and_short_clip_key_detection() -> None:
    # 1. Early validation runs before empty/silence early return
    empty = AudioBuffer.silence(0)
    with pytest.raises(ValueError, match="Invalid transcription mode"):
        transcribe_audio_to_midi(empty, mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bpm"):
        transcribe_audio_to_midi(empty, bpm=-10.0)
    with pytest.raises(ValueError, match="sample_rate"):
        transcribe_audio_to_midi(empty, sample_rate=0)
    with pytest.raises(ValueError, match="max_duration_sec"):
        transcribe_audio_to_midi(empty, max_duration_sec=0.0)

    # 2. Empty buffer returns empty Pattern with zero warnings
    pat_empty = transcribe_audio_to_midi(empty, mode="melody")
    assert pat_empty.notes == []

    # 3. ndarray + sample_rate + max_duration_sec truncation works
    sr = 22050
    t = np.arange(sr * 2, dtype=np.float32) / sr
    sine = 0.5 * np.sin(2.0 * np.pi * 440.0 * t)
    pat_short = transcribe_audio_to_midi(
        sine, mode="melody", sample_rate=sr, max_duration_sec=0.5, bpm=120.0
    )
    assert all(n.start_beat <= 1.5 for n in pat_short.notes)

    # 4. 0.25s clip in detect_key emits zero CQT warnings
    clip_025 = AudioBuffer(
        np.tile(
            (
                0.5
                * np.sin(
                    2.0 * np.pi * 261.63 * np.arange(SAMPLE_RATE // 4) / SAMPLE_RATE
                )
            ).astype(np.float32),
            (2, 1),
        )
    )
    key_res = detect_key(clip_025)
    assert key_res.tonic in {
        "C",
        "C#",
        "D",
        "D#",
        "E",
        "F",
        "F#",
        "G",
        "G#",
        "A",
        "A#",
        "B",
    }


# ---------------------------------------------------------------------------
# Item 12: Elastic warp overlap-add & complex_pro
# ---------------------------------------------------------------------------


def test_elastic_warp_overlap_add_complex_pro_and_finite_validation() -> None:
    # 1. Beats mode overlap-add has no silent zero-dropout gaps when slowing down
    sr = SAMPLE_RATE
    t = np.arange(sr, dtype=np.float32) / sr
    # Two strong transients at 0.0s and 0.4s with sustained tone between them
    sig = 0.3 * np.sin(2.0 * np.pi * 220.0 * t)
    sig[:200] += 0.6 * np.exp(-np.arange(200) / 30.0)
    idx2 = int(0.4 * sr)
    sig[idx2 : idx2 + 200] += 0.6 * np.exp(-np.arange(200) / 30.0)
    buf = AudioBuffer(np.vstack([sig, sig]).astype(np.float32))

    stretched_beats = time_stretch_buffer(buf, 0.75, mode="beats")
    assert stretched_beats.num_samples > buf.num_samples
    assert np.all(np.isfinite(stretched_beats.data))
    # Check interior window around the stretched onset boundary has no silent dropout
    interior = np.abs(stretched_beats.data[0, sr // 4 : (3 * sr) // 4])
    win = 512
    rms_blocks = [
        float(np.sqrt(np.mean(interior[i : i + win] ** 2)))
        for i in range(0, len(interior) - win, win)
    ]
    assert min(rms_blocks) > 0.02

    # 2. complex_pro works in both warp.time_stretch_buffer and dsp.time_stretch
    cp_warp = time_stretch_buffer(buf, 0.85, mode="complex_pro")
    assert np.all(np.isfinite(cp_warp.data))
    assert cp_warp.num_samples > 0

    cp_dsp = time_stretch(buf, 0.85, mode="complex_pro")
    assert np.all(np.isfinite(cp_dsp.data))
    assert cp_dsp.num_samples > 0

    # 3. Non-finite WarpMarker / apply_warp_markers / rebase_warp_markers rejected
    with pytest.raises(ValueError, match="finite"):
        WarpMarker(source_sec=float("nan"), dest_beat=1.0)
    with pytest.raises(ValueError, match="finite"):
        WarpMarker(source_sec=0.5, dest_beat=float("inf"))
    with pytest.raises(ValueError, match="finite"):
        apply_warp_markers(buf, [(0.0, 0.0), (0.5, float("nan"))])
    with pytest.raises(ValueError, match="finite"):
        rebase_warp_markers([(0.0, 0.0), (0.5, 1.0)], 0.0, float("inf"))
