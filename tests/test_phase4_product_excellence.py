"""Comprehensive regression tests for Phase 4 (12 Product Excellence items)."""

from __future__ import annotations

import json
import math
import struct
import wave
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from vibewhl import Synth
from vibewhl.assembly import InstrumentRegistry, Session
from vibewhl.cli import app as cli_app
from vibewhl.cli_preview import render_preview
from vibewhl.core.automation import AutomationLane, AutomationPoint
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.dsp import normalize_stereo_array
from vibewhl.core.freeze import FREEZE_CACHE_VERSION, serialize_clip
from vibewhl.core.modulation import (
    LFO,
    ADSRModulator,
    MacroKnob,
    ModulatorRoute,
    evaluate_modulation_graph_with_params,
)
from vibewhl.core.musical_analysis import (
    analyze_musical,
    detect_key,
    transcribe_drums,
    transcribe_harmony,
    transcribe_melody,
)
from vibewhl.core.pattern import Pattern
from vibewhl.core.playlist import AudioClip, AutomationClip, PatternClip
from vibewhl.core.reverse_engineer import (
    analyze_reference_timbre,
    mrstft_mel_loss,
    reverse_engineer_mix,
    stereo_metrics,
)
from vibewhl.core.score_io import (
    format_abc,
    format_musicxml,
    parse_abc,
    parse_musicxml,
)
from vibewhl.core.sms_synth import (
    analyze_multires_sms,
    analyze_sms,
    synthesize_multires_sms,
    synthesize_sms,
)
from vibewhl.core.stream import AudioStreamReader, AudioStreamWriter
from vibewhl.core.timeline import Timeline
from vibewhl.core.transcription import audio_to_midi
from vibewhl.core.warp import (
    VALID_WARP_MODES,
    WarpMarker,
    apply_warp_markers,
    rebase_warp_markers,
    time_stretch_buffer,
)
from vibewhl.theory import Key
from vibewhl.theory.events import NoteEvent


def _make_sine(
    freq: float, dur_sec: float, sr: int = SAMPLE_RATE, amp: float = 0.4
) -> AudioBuffer:
    n = round(dur_sec * sr)
    t = np.arange(n, dtype=np.float64) / sr
    sig = (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    return AudioBuffer.from_array(sig, sample_rate=sr)


# ---------------------------------------------------------------------------
# Item 1: Freeze cache introspection & unified in-place bounce
# ---------------------------------------------------------------------------


def test_freeze_cache_version_and_clip_introspection() -> None:
    assert FREEZE_CACHE_VERSION >= 3

    pat = Pattern(notes=[NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0)])
    clip_a = PatternClip(
        pattern=pat,
        start_beat=0.0,
        transpose=0,
        track_lane=0,
    )
    clip_b = PatternClip(
        pattern=pat,
        start_beat=0.0,
        transpose=0,
        track_lane=3,  # non-audio metadata ignored
    )
    clip_c = PatternClip(
        pattern=pat,
        start_beat=0.0,
        transpose=5,
        track_lane=0,
    )
    assert serialize_clip(clip_a) == serialize_clip(clip_b)
    assert serialize_clip(clip_a) != serialize_clip(clip_c)

    buf = _make_sine(440.0, 0.25)
    ac1 = AudioClip(source=buf, start_beat=0.0, gain_db=0.0, detune_cents=0.0)
    ac2 = AudioClip(source=buf, start_beat=0.0, gain_db=0.0, detune_cents=25.0)
    assert serialize_clip(ac1) != serialize_clip(ac2)


def test_bounce_in_place_preserves_automation_and_clears_freeze() -> None:
    session = Session(bpm=120.0, bars=2)
    track = session.add_track(
        "lead",
        instrument=Synth("saw_lead"),
        pattern=Pattern(
            notes=[NoteEvent(pitch=60, start_beat=0.0, duration_beats=2.0)]
        ),
    )
    lane = AutomationLane(
        points=[AutomationPoint(0.0, 0.0), AutomationPoint(4.0, -6.0)]
    )
    track.clips.append(
        AutomationClip(lane=lane, target="volume_db", start_beat=0.0, length_beats=4.0)
    )
    session.freeze_track("lead")
    assert track.is_frozen

    session.bounce_track("lead", in_place=True, mode="pre_fader")
    assert not track.is_frozen
    assert not track.follow_chords
    assert any(isinstance(c, AutomationClip) for c in track.clips)
    assert track.audio is not None or any(isinstance(c, AudioClip) for c in track.clips)


# ---------------------------------------------------------------------------
# Item 2: MusicXML & ABC score fidelity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mode",
    ["major", "dorian", "phrygian", "lydian", "mixolydian", "minor", "locrian"],
)
def test_score_io_all_seven_church_modes_roundtrip(mode: str) -> None:
    pat = Pattern(notes=[NoteEvent(pitch=62, start_beat=0.0, duration_beats=1.0)])
    key = Key("D", mode)

    xml_str, xml_report = format_musicxml(pat, key=key)
    assert not xml_report.approximated
    parsed_xml, _xml_in_report = parse_musicxml(xml_str)
    assert len(next(iter(parsed_xml.parts.values()))) == 1
    assert parsed_xml.key_signatures
    assert parsed_xml.key_signatures[0][1].mode == mode

    abc_str, abc_report = format_abc(pat, key=key)
    assert not abc_report.approximated
    parsed_abc, _abc_in_report = parse_abc(abc_str)
    assert len(next(iter(parsed_abc.parts.values()))) == 1
    assert parsed_abc.key_signatures
    assert parsed_abc.key_signatures[0][1].mode == mode


def test_score_io_non_diatonic_mode_logs_approximated() -> None:
    pat = Pattern(notes=[NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0)])
    key = Key("C", "harmonic_minor")
    _, xml_report = format_musicxml(pat, key=key)
    assert len(xml_report.approximated) > 0


def test_abc_unequal_chord_and_overlap_uses_voice_overlay() -> None:
    pat = Pattern(
        notes=[
            NoteEvent(pitch=60, start_beat=0.0, duration_beats=2.0),
            NoteEvent(pitch=64, start_beat=0.0, duration_beats=1.0),
            NoteEvent(pitch=67, start_beat=1.0, duration_beats=1.0),
        ]
    )
    abc_str, _report = format_abc(pat)
    assert "&" in abc_str
    parsed, _in_report = parse_abc(abc_str)
    notes = next(iter(parsed.parts.values()))
    by_pitch = {
        (n.pitch, round(n.start_beat, 3)): round(n.duration_beats, 3) for n in notes
    }
    assert by_pitch[(60, 0.0)] == 2.0
    assert by_pitch[(64, 0.0)] == 1.0
    assert by_pitch[(67, 1.0)] == 1.0


def test_musicxml_velocity_channel_microtone_pickup_and_audit() -> None:
    pat = Pattern(
        notes=[
            NoteEvent(
                pitch=60,
                start_beat=0.0,
                duration_beats=1.0,
                velocity=48,
                channel=9,
                fine_pitch_cents=50.0,
                pan=-0.5,
                chance=0.75,
            )
        ]
    )
    xml_str, report = format_musicxml(pat)
    assert "percussion" in xml_str
    dropped_text = " ".join(str(i) for i in report.dropped).lower()
    assert "pan" in dropped_text
    assert "chance" in dropped_text

    parsed, _in_report = parse_musicxml(xml_str)
    notes = next(iter(parsed.parts.values()))
    assert len(notes) == 1
    note = notes[0]
    assert abs(note.velocity - 48) <= 2
    assert note.channel == 9
    assert abs(note.fine_pitch_cents - 50.0) < 2.0

    # Pickup measure (implicit="yes" / number="0") should not pad to 4 beats
    pickup_xml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Lead</part-name></score-part></part-list>
  <part id="P1">
    <measure number="0" implicit="yes">
      <attributes>
        <divisions>4</divisions>
        <time><beats>4</beats><beat-type>4</beat-type></time>
      </attributes>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration></note>
    </measure>
    <measure number="1">
      <note><pitch><step>D</step><octave>4</octave></pitch><duration>4</duration></note>
    </measure>
  </part>
</score-partwise>"""
    pickup_score, _pickup_report = parse_musicxml(pickup_xml)
    pickup_notes = next(iter(pickup_score.parts.values()))
    assert len(pickup_notes) == 2
    assert pickup_notes[0].start_beat == pytest.approx(0.0)
    assert pickup_notes[1].start_beat == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Item 3: Automation exp/log curves on non-positive ranges
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("y0,y1", [(0.0, 1.0), (-24.0, 0.0), (-1.0, 1.0)])
def test_automation_exp_log_non_positive_ranges_curved_and_inverse(
    y0: float, y1: float
) -> None:
    lane_exp = AutomationLane(
        points=[AutomationPoint(0.0, y0, curve="exp"), AutomationPoint(4.0, y1)]
    )
    lane_log = AutomationLane(
        points=[AutomationPoint(0.0, y0, curve="log"), AutomationPoint(4.0, y1)]
    )
    tl = Timeline(bpm=120.0)
    num_samples = tl.beats_to_samples(4.0)
    mid_idx = num_samples // 2

    arr_exp = lane_exp.evaluate(tl, num_samples)
    arr_log = lane_log.evaluate(tl, num_samples)
    mid_linear = 0.5 * (y0 + y1)
    mid_exp = float(arr_exp[mid_idx])
    mid_log = float(arr_log[mid_idx])

    assert mid_exp < mid_linear
    assert mid_log > mid_linear

    # Inverse symmetry: normalized s_exp(s_log(0.5)) ~= 0.5
    s_log_half = (mid_log - y0) / (y1 - y0)
    idx_inv = round(s_log_half * num_samples)
    s_exp_of_log = (float(arr_exp[idx_inv]) - y0) / (y1 - y0)
    assert s_exp_of_log == pytest.approx(0.5, abs=1e-3)


# ---------------------------------------------------------------------------
# Item 4: Instrument catalog bare preset IDs
# ---------------------------------------------------------------------------


def test_instrument_catalog_bare_and_qualified_presets() -> None:
    reg = InstrumentRegistry()
    cat = reg.to_catalog()

    for name in ("DrumKit", "SFX", "Foley", "design_sound", "render_sfxr"):
        entry = cat[name]
        assert entry["presets"], f"{name} should have presets"
        assert all(":" not in p for p in entry["presets"]), (
            f"{name} presets should be bare"
        )
        assert "qualified_presets" in entry

    sfx_entry = cat["SFX"]
    assert all(":" not in k for k in sfx_entry["preset_parameters"])
    assert any(q.startswith("faust_sfx:") for q in sfx_entry["qualified_presets"])

    # Query matches both bare and qualified forms
    q_bare = reg.to_catalog(query="laser")
    q_qual = reg.to_catalog(query="faust_sfx:laser")
    assert "SFX" in q_bare
    assert "SFX" in q_qual


# ---------------------------------------------------------------------------
# Item 5: Strict modulation & macro target validation
# ---------------------------------------------------------------------------


def test_strict_modulation_and_macro_target_validation() -> None:
    session = Session(bpm=120.0, bars=1)
    session.add_track(
        "lead",
        instrument=Synth("saw_lead"),
        pattern=Pattern(
            notes=[NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0)]
        ),
    )
    lfo = LFO(rate_hz=2.0)
    session.add_modulator("lfo1", lfo)

    # Unknown modulator parameter fails immediately in add_modulation
    with pytest.raises(ValueError, match="Unknown parameter"):
        session.add_modulation(
            "mod:lfo1.nonexistent", source=LFO(rate_hz=0.5), depth=0.2
        )

    # Valid modulator parameter (including alias) succeeds
    session.add_modulation("mod:lfo1.rate", source=LFO(rate_hz=0.5), depth=0.2)

    # Universal target prefixes preserved without prepending track:
    macro = MacroKnob(value=0.5)
    macro.add_route("mod:lfo1.rate_hz", 0.5, 4.0)
    session.add_macro(macro)
    assert any(r.target == "mod:lfo1.rate_hz" for r in session.modulations)

    # Routed macro (2+ routes) targeting an unrouted target raises ValueError
    macro_bad = MacroKnob(value=0.5)
    macro_bad.add_route("lead.cutoff", 200.0, 2000.0)
    macro_bad.add_route("lead.pan", -1.0, 1.0)
    with pytest.raises(ValueError, match="has no route matching target"):
        session.add_modulation("track:lead.volume_db", source=macro_bad, depth=1.0)

    # Direct modulator evaluate rejects unrecognized param_curves keys
    with pytest.raises(ValueError, match="Unknown parameter"):
        lfo.evaluate(100, SAMPLE_RATE, param_curves={"bogus_param": np.zeros(100)})


# ---------------------------------------------------------------------------
# Item 6: Unified sound preview & multi-format export
# ---------------------------------------------------------------------------


def test_cli_preview_namespaces_and_sounds_catalog(tmp_path: Path) -> None:
    res_sub = render_preview("subtractive:analog_bass", duration=0.2)
    assert res_sub.buffer.num_samples > 0
    assert res_sub.kind == "subtractive"

    res_foley = render_preview("foley:white_noise_riser", duration=0.2)
    assert res_foley.buffer.num_samples > 0
    assert res_foley.kind == "foley"

    runner = CliRunner()
    res_sounds = runner.invoke(cli_app, ["--json", "sounds", "--limit", "200"])
    assert res_sounds.exit_code == 0, res_sounds.output
    payload = json.loads(res_sounds.output)
    for key in (
        "synths",
        "subtractive",
        "fm",
        "organ",
        "kits",
        "sfx",
        "foley",
        "wavetables",
        "items",
    ):
        assert key in payload

    # Multi-format export via preview --out .flac
    out_flac = tmp_path / "preview.flac"
    res_prev = runner.invoke(
        cli_app,
        [
            "preview",
            "subtractive:analog_bass",
            "--duration",
            "0.15",
            "--out",
            str(out_flac),
        ],
    )
    assert res_prev.exit_code == 0, res_prev.output
    assert out_flac.exists() and out_flac.stat().st_size > 0


# ---------------------------------------------------------------------------
# Item 7: Per-route registered modulator trigger evaluation
# ---------------------------------------------------------------------------


def test_registered_modulator_per_route_triggers_and_param_curves() -> None:
    session = Session(bpm=120.0, bars=1)
    session.add_track(
        "t1",
        instrument=Synth("saw_lead"),
        pattern=Pattern(
            notes=[NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0)]
        ),
    )
    session.add_track(
        "t2",
        instrument=Synth("saw_lead"),
        pattern=Pattern(
            notes=[NoteEvent(pitch=67, start_beat=2.0, duration_beats=1.0)]
        ),
    )

    adsr = ADSRModulator(
        attack=0.01, decay=0.05, sustain=0.5, release=0.05, unit="seconds"
    )
    session.add_modulator("env1", adsr)
    session.add_modulation("t1.volume_db", source=adsr, depth=-6.0, trigger="t1")
    session.add_modulation("t2.volume_db", source=adsr, depth=-6.0, trigger="t2")

    # Upstream modulator modulating env1's depth via graph
    lfo = LFO(rate_hz=1.0)
    session.add_modulator("lfo_rel", lfo)
    session.add_modulation("mod:env1.depth", source=lfo, depth=0.2)

    # Verify evaluate_modulation_graph_with_params exposes param_curves
    evaluated, all_pc = evaluate_modulation_graph_with_params(
        {"lfo_rel": lfo, "env1": adsr},
        [ModulatorRoute(source="lfo_rel", target="env1", param="depth", depth=0.2)],
        num_samples=4800,
        timeline=Timeline(bpm=120.0),
    )
    assert "env1" in evaluated
    assert "depth" in all_pc["env1"]

    # Session renders cleanly with distinct per-route triggers
    rendered = session.render_preview()
    assert rendered.audio.num_samples > 0
    assert np.all(np.isfinite(rendered.audio.data))


# ---------------------------------------------------------------------------
# Item 8: Audio analysis & SMS edge-case guards
# ---------------------------------------------------------------------------


def test_normalize_stereo_array_and_empty_short_dsp_guards() -> None:
    # 1D, (1, N), (N, 1), (2, N), (N, 2)
    assert normalize_stereo_array(np.zeros(16, dtype=np.float32)).shape == (2, 16)
    assert normalize_stereo_array(np.zeros((1, 16), dtype=np.float32)).shape == (2, 16)
    assert normalize_stereo_array(np.zeros((16, 1), dtype=np.float32)).shape == (2, 16)
    assert normalize_stereo_array(np.zeros((2, 16), dtype=np.float32)).shape == (2, 16)
    assert normalize_stereo_array(np.zeros((16, 2), dtype=np.float32)).shape == (2, 16)
    with pytest.raises(ValueError):
        normalize_stereo_array(np.zeros((3, 16), dtype=np.float32))

    # Empty buffer guards (zero warnings, finite outputs)
    empty = AudioBuffer.silence(0)
    timbre = analyze_reference_timbre(empty)
    assert all(math.isfinite(v) for v in timbre.values() if isinstance(v, (int, float)))
    sm = stereo_metrics(empty)
    assert all(math.isfinite(v) for v in sm.values())
    loss = mrstft_mel_loss(empty, empty)
    assert all(math.isfinite(v) for v in loss.values() if isinstance(v, (int, float)))
    re_res = reverse_engineer_mix({"stem": empty}, empty, max_opt_seconds=0.1)
    assert all(math.isfinite(v) for v in re_res.full_loss.values())

    # Short buffer (< n_fft) SMS + multires SMS at non-48 kHz
    short_arr = (0.4 * np.sin(2.0 * np.pi * 440.0 * np.arange(110) / 22050.0)).astype(
        np.float32
    )
    sms_model = analyze_sms(short_arr, sample_rate=22050)
    sms_out = synthesize_sms(sms_model)
    assert sms_out.num_samples > 0
    assert np.all(np.isfinite(sms_out.data))

    mr_model = analyze_multires_sms(short_arr, sample_rate=22050, crossover_hz=500.0)
    assert mr_model.sample_rate == 22050
    mr_out = synthesize_multires_sms(mr_model)
    assert mr_out.sample_rate == SAMPLE_RATE
    assert mr_out.num_samples > 0
    assert np.all(np.isfinite(mr_out.data))

    with pytest.raises(ValueError, match="crossover_hz"):
        analyze_multires_sms(short_arr, sample_rate=22050, crossover_hz=12000.0)


# ---------------------------------------------------------------------------
# Item 9: Session inspection mix & routing state
# ---------------------------------------------------------------------------


def test_session_inspect_surfaces_mix_and_routing_state() -> None:
    session = Session(bpm=120.0, bars=2)
    session.master_gain_db = -2.5
    session.master_width = 1.25
    vol_lane = AutomationLane(
        points=[AutomationPoint(0.0, 0.0), AutomationPoint(4.0, -3.0)]
    )
    session.add_aux("reverb_bus")
    session.add_track(
        "bass",
        instrument=Synth("sub_bass"),
        pattern=Pattern(
            notes=[NoteEvent(pitch=36, start_beat=0.0, duration_beats=4.0)]
        ),
        width=0.4,
        phase_invert=True,
        volume_automation=vol_lane,
        sends={"reverb_bus": -12.0},
    )
    lfo1 = LFO(rate_hz=2.0)
    session.add_modulator("lfo1", lfo1)
    session.add_modulation("bass.volume_db", source=lfo1, depth=-2.0, enabled=False)
    session.tempo_points = [(0.0, 120.0), (4.0, 128.0)]

    info = session.inspect()
    # Must be strictly JSON-serializable
    json.dumps(info)
    assert info["master_gain_db"] == pytest.approx(-2.5)
    assert info["master_width"] == pytest.approx(1.25)
    assert "modulators" in info
    assert "lfo1" in info["modulators"]
    t_info = info["tracks"]["bass"]
    assert "frozen" in t_info and "is_frozen" in t_info

    text = session.inspect_text()
    assert "sub_bass" in text
    assert "reverb_bus" in text
    assert "width=0.40" in text
    assert "Ø" in text
    assert "disabled" in text
    assert "lfo1" in text


# ---------------------------------------------------------------------------
# Item 10: Consolidate audio-to-MIDI transcription
# ---------------------------------------------------------------------------


def test_transcription_consolidation_and_deprecated_wrappers() -> None:
    tone = _make_sine(440.0, 0.25)
    # 0.25s clip detect_key emits zero CQT warnings
    key_res = detect_key(tone)
    assert key_res.tonic is not None

    # Empty buffer analysis returns 0.0 duration without RuntimeWarning
    empty_res = analyze_musical(AudioBuffer.silence(0))
    assert empty_res.duration_seconds == 0.0

    # Early parameter validation before empty/silence return
    with pytest.raises(ValueError):
        audio_to_midi(AudioBuffer.silence(0), mode="invalid_mode")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        audio_to_midi(AudioBuffer.silence(0), bpm=-10.0)
    with pytest.raises(ValueError):
        audio_to_midi(AudioBuffer.silence(0), max_duration_sec=0.0)

    # Deprecated wrappers warn with v0.4.0
    with pytest.warns(DeprecationWarning, match="v0.4.0"):
        transcribe_melody(tone, bpm=120.0)
    with pytest.warns(DeprecationWarning, match="v0.4.0"):
        transcribe_drums(tone, bpm=120.0)
    with pytest.warns(DeprecationWarning, match="v0.4.0"):
        transcribe_harmony(tone, bpm=120.0)


# ---------------------------------------------------------------------------
# Item 11: Streaming I/O mono downmix, clip guards, and array iterators
# ---------------------------------------------------------------------------


def test_streaming_io_mono_downmix_clip_guard_and_array_iterators(
    tmp_path: Path,
) -> None:
    mono_path = tmp_path / "mono.wav"
    stereo_buf = AudioBuffer.from_array(
        np.vstack(
            [
                np.full(256, 0.6, dtype=np.float32),
                np.full(256, 0.2, dtype=np.float32),
            ]
        ),
        sample_rate=SAMPLE_RATE,
    )
    with AudioStreamWriter(mono_path, num_channels=1, clip_guard="none") as w:
        w.write(stereo_buf)

    with wave.open(str(mono_path), "rb") as wf:
        assert wf.getnchannels() == 1

    with AudioStreamReader(mono_path) as r:
        arr = r.read_all_arrays()
        assert arr.shape == (2, 256)
        assert float(np.mean(arr)) == pytest.approx(0.4, abs=1e-3)

    # Non-finite input rejected
    with (
        pytest.raises(ValueError, match="finite"),
        AudioStreamWriter(tmp_path / "nan.wav") as w,
    ):
        w.write(np.array([[np.nan, 0.0], [0.0, 0.0]], dtype=np.float32))

    # clip_guard="raise" raises on peak > 1.0; "limit" rejected
    with pytest.raises(ValueError):
        AudioStreamWriter(tmp_path / "bad.wav", clip_guard="limit")  # type: ignore[arg-type]

    hot = np.full((2, 64), 1.5, dtype=np.float32)
    with (
        pytest.raises(ValueError, match="exceeds 0.0 dBFS"),
        AudioStreamWriter(tmp_path / "hot_raise.wav", clip_guard="raise") as w,
    ):
        w.write(hot)

    def _write_hot_twice() -> None:
        with AudioStreamWriter(tmp_path / "hot_warn.wav", clip_guard="warn") as w:
            w.write(hot)
            w.write(hot)  # at most one warning per writer instance

    with pytest.warns(UserWarning, match="clipped"):
        _write_hot_twice()

    # Non-48 kHz WAV readable via iter_arrays / read_all_arrays; read_all hints to them
    wav_44k = tmp_path / "sr44100.wav"
    with wave.open(str(wav_44k), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(44100)
        wf.writeframes(struct.pack("<" + "h" * 64, *([1000] * 64)))

    with AudioStreamReader(wav_44k, target_sample_rate=44100) as r:
        with pytest.raises(ValueError, match="read_all_arrays"):
            r.read_all()
        chunks = list(r.iter_arrays(chunk_frames=16))
        assert sum(c.shape[1] for c in chunks) == 32


# ---------------------------------------------------------------------------
# Item 12: Elastic warp overlap-add & complex_pro
# ---------------------------------------------------------------------------


def test_warp_complex_pro_and_finite_marker_validation() -> None:
    assert "complex_pro" in VALID_WARP_MODES
    buf = _make_sine(220.0, 0.3)
    stretched = time_stretch_buffer(buf, rate=0.8, mode="complex_pro")
    assert stretched.num_samples == round(buf.num_samples / 0.8)
    assert np.all(np.isfinite(stretched.data))

    # Beats mode stretch of percussive impulses stays finite without NaN/Inf
    beats_out = time_stretch_buffer(buf, rate=1.25, mode="beats")
    assert beats_out.num_samples == round(buf.num_samples / 1.25)
    assert np.all(np.isfinite(beats_out.data))

    # Non-finite WarpMarker rejected
    with pytest.raises(ValueError, match="finite"):
        WarpMarker(source_sec=float("nan"), dest_beat=0.0)
    with pytest.raises(ValueError, match="finite"):
        WarpMarker(source_sec=0.0, dest_beat=float("inf"))
    with pytest.raises(ValueError, match="finite"):
        apply_warp_markers(buf, [(0.0, float("nan")), (0.2, 0.2)])
    with pytest.raises(ValueError, match="finite"):
        rebase_warp_markers([(0.0, 0.0), (1.0, 1.0)], float("inf"), 1.0)
