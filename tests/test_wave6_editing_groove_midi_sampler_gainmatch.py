"""Wave 6 regression tests: clip slip/polarity, groove pool/track, conditional MIDI transforms, WAV acid/adtl/smpl chunks, sampler pitch auto-map, and gain-matched FX auditioning."""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pytest

from vibewhl.assembly.dawproject import export_dawproject, import_dawproject
from vibewhl.assembly.otio import export_otio, import_otio
from vibewhl.assembly.session import Session
from vibewhl.core import (
    AcidMetadata,
    AudioBuffer,
    AudioClip,
    CueMarker,
    MidiFXChain,
    NoteEvent,
    Pattern,
    PatternClip,
    SamplerLoop,
    Timeline,
    read_wav_riff_chunks,
)
from vibewhl.core._wav_chunks import append_wav_riff_chunks
from vibewhl.core.buffer import SAMPLE_RATE
from vibewhl.core.dsp import _measure_integrated_lufs
from vibewhl.core.errors import (
    LookupValidationError,
    ParameterValidationError,
    TypeValidationError,
)
from vibewhl.core.warp import quantize_audio_warp_markers
from vibewhl.fx._gain_match import apply_gain_match, compute_gain_match_db
from vibewhl.fx.chain import FXChain
from vibewhl.fx.control_room import apply_control_room_dsp
from vibewhl.fx.master import MasterPipeline
from vibewhl.instruments import SubtractiveSynth
from vibewhl.instruments.autosampler import AutoSampleConfig, auto_sample
from vibewhl.instruments.sampler import MultiZoneSampler, SampleInstrument
from vibewhl.theory.groove import GROOVE_PRESETS, GrooveTemplate


def _sine_buf(
    freq_hz: float,
    duration_s: float = 0.5,
    amp: float = 0.4,
    sr: int = SAMPLE_RATE,
) -> AudioBuffer:
    n = max(1, round(duration_s * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    wave = (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    return AudioBuffer(np.vstack([wave, wave]), sample_rate=sr)


def _pulse_train_buf(
    pulse_times_s: list[float],
    duration_s: float = 2.0,
    sr: int = SAMPLE_RATE,
) -> AudioBuffer:
    n = round(duration_s * sr)
    data = np.zeros((2, n), dtype=np.float32)
    pulse_len = min(480, n)
    t = np.arange(pulse_len, dtype=np.float32) / float(sr)
    env = np.exp(-t * 45.0).astype(np.float32)
    burst = (0.8 * env * np.sin(2.0 * np.pi * 880.0 * t)).astype(np.float32)
    for pt in pulse_times_s:
        s0 = round(pt * sr)
        s1 = min(n, s0 + pulse_len)
        if 0 <= s0 < s1:
            data[0, s0:s1] += burst[: s1 - s0]
            data[1, s0:s1] += burst[: s1 - s0]
    return AudioBuffer(data, sample_rate=sr)


# ---------------------------------------------------------------------------
# Task 1 (216f4096): Clip slip-edit & per-clip polarity invert
# ---------------------------------------------------------------------------


def test_audio_clip_slip_preserves_timeline_position_and_window() -> None:
    tl = Timeline(bpm=120.0)
    # 2 seconds of audio: ramp so every sample is distinct
    n = SAMPLE_RATE * 2
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
    src = AudioBuffer(np.vstack([ramp, ramp]))
    clip = AudioClip(
        source=src,
        start_beat=4.0,
        trim_start_sec=0.25,
        trim_end_sec=0.75,
        length_beats=1.0,
    )
    slipped = clip.slip(0.5)
    assert slipped.start_beat == pytest.approx(4.0)
    assert slipped.length_beats == pytest.approx(1.0)
    assert slipped.trim_start_sec == pytest.approx(0.75)
    assert slipped.trim_end_sec == pytest.approx(1.25)

    # Original clip is untouched (non-destructive)
    assert clip.trim_start_sec == pytest.approx(0.25)
    assert clip.trim_end_sec == pytest.approx(0.75)

    # Beat-based slip (0.5 beat at 120 BPM = 0.25 s)
    slipped_beats = clip.slip(offset_beats=0.5, timeline=tl)
    assert slipped_beats.trim_start_sec == pytest.approx(0.5)
    assert slipped_beats.trim_end_sec == pytest.approx(1.0)

    # Out-of-bounds without clamp raises ParameterValidationError
    with pytest.raises(ParameterValidationError):
        clip.slip(-1.0)
    with pytest.raises(ParameterValidationError):
        clip.slip(5.0)

    # Clamped slip stays inside [0, source_duration] preserving window width
    clamped_lo = clip.slip(-1.0, clamp=True)
    assert clamped_lo.trim_start_sec == pytest.approx(0.0)
    assert clamped_lo.trim_end_sec == pytest.approx(0.5)

    clamped_hi = clip.slip(5.0, clamp=True)
    assert clamped_hi.trim_end_sec == pytest.approx(2.0)
    assert clamped_hi.trim_start_sec == pytest.approx(1.5)


def test_audio_clip_phase_invert_nulls_cleanly() -> None:
    tl = Timeline(bpm=120.0)
    buf = _sine_buf(440.0, duration_s=0.25, amp=0.5)
    clip_pos = AudioClip(source=buf, start_beat=0.0)
    clip_neg = AudioClip(source=buf, start_beat=0.0, phase_invert=True)

    seg_pos = clip_pos.render_segment(tl)
    seg_neg = clip_neg.render_segment(tl)
    assert np.allclose(seg_pos.data + seg_neg.data, 0.0, atol=1e-6)

    with pytest.raises(ParameterValidationError):
        AudioClip(source=buf, start_beat=0.0, phase_invert="yes")  # type: ignore[arg-type]


def test_audio_clip_phase_invert_dawproject_and_otio_roundtrip(tmp_path: Path) -> None:
    wav_path = tmp_path / "loop.wav"
    _sine_buf(220.0, duration_s=0.5).save_wav(wav_path)

    sess = Session(bpm=120.0, bars=2)
    sess.add_track(
        "vox",
        clips=[AudioClip(source=wav_path, start_beat=0.0, phase_invert=True)],
    )

    dp_path = tmp_path / "phase.dawproject"
    exp_rep = export_dawproject(sess, dp_path, include_vibewhl_sidecar=True)
    assert any("phase_invert" in i.item for i in exp_rep.dropped)

    loaded, _imp_rep = import_dawproject(dp_path)
    clips = [
        c for c in loaded.playlist.clips_by_track["vox"] if isinstance(c, AudioClip)
    ]
    assert len(clips) == 1
    assert clips[0].phase_invert is True

    otio_path = tmp_path / "phase.otio"
    otio_rep = export_otio(sess, otio_path)
    assert any("phase_invert" in i.item for i in otio_rep.dropped)

    loaded_otio, _ = import_otio(otio_path, allow_external_paths=True)
    otio_clips = [
        c
        for c in loaded_otio.playlist.clips_by_track["vox"]
        if isinstance(c, AudioClip)
    ]
    assert len(otio_clips) == 1
    assert otio_clips[0].phase_invert is True


# ---------------------------------------------------------------------------
# Task 2 (db49382e): Groove Pool, Groove Track & Audio Quantize
# ---------------------------------------------------------------------------


def test_quantize_audio_warp_markers_reads_timing_offsets_beats_and_swing() -> None:
    # At 120 BPM, 1/16 note = 0.125 s so odd 16th steps sit at 0.125, 0.375, 0.625, 0.875 s.
    buf = _pulse_train_buf(
        [0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875], duration_s=1.25
    )
    swung = GrooveTemplate(
        name="custom_push",
        grid_beats=0.25,
        timing_offsets_beats=(0.0, 0.04, 0.0, 0.04),
    )
    markers_straight = quantize_audio_warp_markers(
        buf, bpm=120.0, grid="1/16", amount=1.0
    )
    markers_grooved = quantize_audio_warp_markers(
        buf,
        bpm=120.0,
        grid="1/16",
        amount=1.0,
        groove=swung,
        timing_amount=1.0,
    )
    assert len(markers_straight) == len(markers_grooved)
    # At least one off-beat marker shifted later by the groove offset
    diffs = [
        g.dest_beat - s.dest_beat
        for s, g in zip(markers_straight, markers_grooved, strict=True)
    ]
    assert any(d > 0.01 for d in diffs)

    # String preset groove also resolves without error
    markers_preset = quantize_audio_warp_markers(
        buf, bpm=120.0, grid="1/16", groove="mpc_swing"
    )
    assert len(markers_preset) > 0


def test_session_groove_pool_groove_track_playback_validate_inspect_and_roundtrip(
    tmp_path: Path,
) -> None:
    sess = Session(bpm=120.0, bars=1)
    custom_g = GrooveTemplate(
        name="pocket",
        grid_beats=0.25,
        timing_offsets_beats=(0.0, 0.05, 0.0, 0.05),
        velocity_scales=(1.0, 0.85, 1.0, 0.85),
    )
    sess.add_groove("pocket", custom_g)
    assert "pocket" in sess.list_grooves()
    assert sess.get_groove("pocket").name == "pocket"

    # Master drums track with pushed 16ths
    pat_drums = Pattern(
        notes=[
            NoteEvent(pitch=36, start_beat=0.0, duration_beats=0.2, velocity=100),
            NoteEvent(pitch=42, start_beat=0.30, duration_beats=0.2, velocity=90),
            NoteEvent(pitch=38, start_beat=0.5, duration_beats=0.2, velocity=100),
            NoteEvent(pitch=42, start_beat=0.80, duration_beats=0.2, velocity=90),
        ]
    )
    pat_bass = Pattern(
        notes=[
            NoteEvent(pitch=48, start_beat=0.0, duration_beats=0.25, velocity=100),
            NoteEvent(pitch=48, start_beat=0.25, duration_beats=0.25, velocity=100),
            NoteEvent(pitch=50, start_beat=0.5, duration_beats=0.25, velocity=100),
            NoteEvent(pitch=50, start_beat=0.75, duration_beats=0.25, velocity=100),
        ]
    )
    synth = SubtractiveSynth()
    sess.add_track(
        "drums", instrument=synth, clips=[PatternClip(pat_drums, start_beat=0.0)]
    )
    sess.add_track(
        "bass",
        instrument=synth,
        clips=[PatternClip(pat_bass, start_beat=0.0)],
        groove="pocket",
    )
    sess.add_track(
        "keys",
        instrument=synth,
        clips=[PatternClip(pat_bass, start_beat=0.0)],
        groove_sync=True,
    )
    sess.set_groove_track("drums")
    assert sess.groove_track == "drums"

    # Resolve groove for both pool-assigned track and groove-synced track
    assert sess.resolve_track_groove(sess.tracks["bass"]) is custom_g
    extracted = sess.resolve_track_groove(sess.tracks["keys"])
    assert extracted is not None
    assert len(extracted.timing_offsets_beats) > 0

    # Non-destructive groove changes bass note timing at render time without mutating pattern
    tl = sess.timeline
    grooved_notes = sess._apply_track_groove_to_notes(
        sess.tracks["bass"], pat_bass.notes, tl
    )
    assert grooved_notes[1].start_beat > pat_bass.notes[1].start_beat
    assert pat_bass.notes[1].start_beat == pytest.approx(0.25)

    # Validation passes for valid references
    rep = sess.validate()
    assert not any("groove" in i.code for i in rep.errors)

    # Validation catches dangling groove pool name
    sess.tracks["bass"].groove = "nonexistent_groove_xyz"
    bad_rep = sess.validate()
    assert any(i.code == "unknown_track_groove" for i in bad_rep.errors)
    sess.tracks["bass"].groove = "pocket"

    # Inspect exposes grooves, groove_track, and track groove fields
    info = sess.inspect()
    assert "pocket" in info["grooves"]
    assert info["groove_track"] == "drums"
    assert info["tracks"]["bass"]["groove"] == "pocket"
    assert info["tracks"]["keys"]["groove_sync"] is True

    # DAWproject sidecar v5 round-trip preserves grooves, groove_track, and track groove fields
    dp_path = tmp_path / "groove.dawproject"
    export_dawproject(sess, dp_path, include_vibewhl_sidecar=True)
    loaded, _ = import_dawproject(dp_path)
    assert "pocket" in loaded.grooves
    assert loaded.groove_track == "drums"
    assert loaded.tracks["bass"].groove == "pocket"
    assert loaded.tracks["keys"].groove_sync is True

    # Drop reporting when sidecar is disabled
    dp_nosidecar = tmp_path / "groove_no_sidecar.dawproject"
    noside_rep = export_dawproject(sess, dp_nosidecar, include_vibewhl_sidecar=False)
    dropped_locs = {i.item for i in noside_rep.dropped}
    assert "session.grooves" in dropped_locs
    assert "session.groove_track" in dropped_locs
    assert "bass.groove" in dropped_locs
    assert "keys.groove_sync" in dropped_locs

    # Cascade on rename & remove
    sess.rename_track("drums", "kit")
    assert sess.groove_track == "kit"
    sess.remove_track("kit")
    assert sess.groove_track is None

    # Remove groove from pool
    sess.remove_groove("pocket")
    assert "pocket" not in sess.list_grooves()
    with pytest.raises(LookupValidationError):
        sess.remove_groove("pocket")


def test_audio_clip_non_destructive_groove_rendering() -> None:
    tl = Timeline(bpm=120.0)
    buf = _pulse_train_buf([0.0, 0.25, 0.5, 0.75], duration_s=1.0)
    plain = AudioClip(source=buf, start_beat=0.0)
    grooved = AudioClip(
        source=buf,
        start_beat=0.0,
        groove=GROOVE_PRESETS["mpc_swing"],
        groove_timing_amount=1.0,
        groove_velocity_amount=0.8,
    )
    out_plain = plain.render_segment(tl)
    out_grooved = grooved.render_segment(tl)
    assert out_grooved.num_samples == out_plain.num_samples
    assert not np.allclose(out_plain.data, out_grooved.data)


# ---------------------------------------------------------------------------
# Task 3 (59d78856): Conditional MIDI transforms & Pattern direct edits
# ---------------------------------------------------------------------------


def test_pattern_conditional_where_transforms_and_direct_edits() -> None:
    pat = Pattern(
        notes=[
            NoteEvent(pitch=48, start_beat=0.0, duration_beats=0.5, velocity=80),
            NoteEvent(pitch=64, start_beat=0.5, duration_beats=0.5, velocity=110),
            NoteEvent(pitch=72, start_beat=1.0, duration_beats=0.5, velocity=60),
        ]
    )
    # Conditional transpose: only notes >= 60 move up an octave
    t_pat = pat.transpose(12, where=lambda n: n.pitch >= 60)
    assert [n.pitch for n in t_pat.notes] == [48, 76, 84]

    # Generic Pattern.transform with where=
    v_pat = pat.transform(
        lambda n: n.model_copy(update={"velocity": 127}),
        where=lambda n: n.velocity >= 100,
    )
    assert [n.velocity for n in v_pat.notes] == [80, 127, 60]

    # Ramp velocity across notes
    ramped = pat.ramp(
        target="velocity", start_value=40, end_value=120, start_beat=0.0, end_beat=1.0
    )
    assert ramped.notes[0].velocity == 40
    assert ramped.notes[1].velocity == 80
    assert ramped.notes[2].velocity == 120

    # Flam adds grace notes before matched notes
    flammed = pat.flam(
        offset_beats=0.05, velocity_ratio=0.5, where=lambda n: n.pitch == 64
    )
    assert len(flammed.notes) == 4
    grace = [n for n in flammed.notes if abs(n.start_beat - 0.45) < 1e-6]
    assert len(grace) == 1
    assert grace[0].velocity == 55

    # Chop splits matched notes into subdivisions
    chopped = pat.chop(divisions=4, where=lambda n: n.pitch == 48)
    assert len(chopped.notes) == 6  # 4 chopped + 2 untouched
    c48 = [n for n in chopped.notes if n.pitch == 48]
    assert len(c48) == 4
    assert all(abs(n.duration_beats - 0.125) < 1e-6 for n in c48)

    # Overlap trim prevents same-pitch overlaps
    ov_pat = Pattern(
        notes=[
            NoteEvent(pitch=60, start_beat=0.0, duration_beats=2.0, velocity=100),
            NoteEvent(pitch=60, start_beat=1.0, duration_beats=1.0, velocity=100),
            NoteEvent(pitch=64, start_beat=0.0, duration_beats=2.0, velocity=100),
        ]
    )
    trimmed = ov_pat.overlap_trim(gap_beats=0.05)
    n60 = [n for n in trimmed.notes if n.pitch == 60]
    assert n60[0].duration_beats == pytest.approx(0.95)
    n64 = [n for n in trimmed.notes if n.pitch == 64]
    assert n64[0].duration_beats == pytest.approx(2.0)


def test_midi_fx_chain_when_conditional_stage() -> None:
    notes = [
        NoteEvent(pitch=48, start_beat=0.0, duration_beats=0.5, velocity=90),
        NoteEvent(pitch=64, start_beat=0.5, duration_beats=0.5, velocity=90),
    ]
    sub_chain = MidiFXChain().transpose(semitones=12)
    chain = MidiFXChain().when(lambda n: n.pitch >= 60, sub_chain)
    out_notes, _, _ = chain.process(notes)
    assert [n.pitch for n in out_notes] == [48, 76]

    # Also supports plain callable transform
    chain2 = MidiFXChain().conditional(
        lambda n: n.pitch < 60,
        lambda ns: [n.model_copy(update={"velocity": 120}) for n in ns],
    )
    out2, _, _ = chain2.process(notes)
    assert [n.velocity for n in out2] == [120, 90]

    with pytest.raises(TypeValidationError):
        MidiFXChain().when("not_callable", sub_chain)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Task 4 (be3d67c8): WAV acid & adtl/note chunks + SampleInstrument/autosampler smpl
# ---------------------------------------------------------------------------


def test_wav_acid_and_adtl_note_chunks_roundtrip(tmp_path: Path) -> None:
    wav_path = tmp_path / "acid_cue.wav"
    _sine_buf(440.0, duration_s=0.5).save_wav(wav_path)

    written = append_wav_riff_chunks(
        wav_path,
        cue_markers=[
            CueMarker(position_samples=1000, label="Intro", note="soft entrance"),
            CueMarker(position_samples=12000, label="Drop", note="full band"),
        ],
        acid=AcidMetadata(
            tempo=128.0,
            num_beats=8,
            root_note=62,
            meter_numerator=4,
            meter_denominator=4,
        ),
        sample_rate=SAMPLE_RATE,
    )
    assert "cue_markers" in written
    assert "acid" in written

    parsed = read_wav_riff_chunks(wav_path)
    assert parsed["acid"]["tempo"] == pytest.approx(128.0)
    assert parsed["acid"]["num_beats"] == 8
    assert parsed["acid"]["root_note"] == 62
    assert parsed["acid"]["meter_numerator"] == 4
    assert parsed["acid"]["meter_denominator"] == 4
    assert parsed["cue_markers"][0]["label"] == "Intro"
    assert parsed["cue_markers"][0]["note"] == "soft entrance"
    assert parsed["cue_markers"][1]["note"] == "full band"


def test_sample_instrument_auto_reads_smpl_and_respects_explicit_overrides(
    tmp_path: Path,
) -> None:
    wav_path = tmp_path / "looped_note.wav"
    _sine_buf(329.63, duration_s=0.5).save_wav(wav_path)
    append_wav_riff_chunks(
        wav_path,
        sampler_loop=SamplerLoop(
            start_sample=2400,
            end_sample=12000,
            midi_unity_note=64,
        ),
        sample_rate=SAMPLE_RATE,
    )

    inst = SampleInstrument(wav_path)
    assert inst.root_note == 64
    assert inst.loop is True
    assert inst.loop_start == 2400
    assert inst.loop_end == 12000

    # Explicit user arguments must never be overridden
    inst_explicit = SampleInstrument(
        wav_path, root_note=60, loop=False, loop_start=100, loop_end=500
    )
    assert inst_explicit.root_note == 60
    assert inst_explicit.loop is False
    assert inst_explicit.loop_start == 100
    assert inst_explicit.loop_end == 500


def test_autosampler_embeds_smpl_chunks(tmp_path: Path) -> None:
    cfg = AutoSampleConfig(
        low_note=60,
        high_note=67,
        note_step=7,
        velocity_layers=(100,),
        note_duration_s=0.35,
        tail_s=0.05,
        detect_loop=True,
        min_loop_s=0.08,
        max_workers=1,
    )
    res = auto_sample(SubtractiveSynth(), tmp_path / "auto", config=cfg)
    assert len(res.sample_paths) == 2
    for wav_path, expected_note in zip(res.sample_paths, (60, 67), strict=True):
        chunks = read_wav_riff_chunks(wav_path)
        assert "smpl" in chunks
        assert chunks["smpl"]["midi_unity_note"] == expected_note


# ---------------------------------------------------------------------------
# Task 5 (68018c74): MultiZoneSampler pitch & velocity auto-mapping
# ---------------------------------------------------------------------------


def test_multizone_sampler_auto_map_from_folder_and_velocity_layers(
    tmp_path: Path,
) -> None:
    folder = tmp_path / "piano"
    folder.mkdir()
    # Two velocity layers at C4 (60) via filename, one sample at A4 (69) via smpl chunk,
    # and one sample at C5 (72) via pure YIN pitch detection (no chunk, no note in name).
    _sine_buf(261.63, duration_s=0.3, amp=0.15).save_wav(folder / "piano_C4_soft.wav")
    _sine_buf(261.63, duration_s=0.3, amp=0.65).save_wav(folder / "piano_C4_loud.wav")

    a4_path = folder / "mystery_a.wav"
    _sine_buf(440.0, duration_s=0.3, amp=0.4).save_wav(a4_path)
    append_wav_riff_chunks(a4_path, sampler_unity_note=69, sample_rate=SAMPLE_RATE)

    c5_path = folder / "mystery_b.wav"
    _sine_buf(523.25, duration_s=0.35, amp=0.4).save_wav(c5_path)

    sampler = MultiZoneSampler.from_folder(folder)
    assert len(sampler.zones) == 4
    roots = sorted({z.root_note for z in sampler.zones})
    assert roots == [60, 69, 72]

    # C4 has 2 contiguous non-overlapping velocity layers covering 0..127
    c4_zones = sorted(
        [z for z in sampler.zones if z.root_note == 60], key=lambda z: z.lovel
    )
    assert len(c4_zones) == 2
    assert c4_zones[0].lovel == 0
    assert c4_zones[0].hivel + 1 == c4_zones[1].lovel
    assert c4_zones[1].hivel == 127

    # Contiguous key coverage across 0..127
    unique_key_ranges = sorted({(z.lokey, z.hikey) for z in sampler.zones})
    assert unique_key_ranges[0][0] == 0
    assert unique_key_ranges[-1][1] == 127
    for (_, hi_prev), (lo_next, _) in itertools.pairwise(unique_key_ranges):
        assert hi_prev + 1 == lo_next


def test_multizone_sampler_from_recording() -> None:
    sr = SAMPLE_RATE
    gap = AudioBuffer.silence(round(0.2 * sr))
    n1 = _sine_buf(261.63, duration_s=0.35, amp=0.4, sr=sr)  # C4 = 60
    n2 = _sine_buf(440.0, duration_s=0.35, amp=0.4, sr=sr)  # A4 = 69
    rec = AudioBuffer(
        np.concatenate([gap.data, n1.data, gap.data, n2.data, gap.data], axis=1),
        sample_rate=sr,
    )
    sampler = MultiZoneSampler.from_recording(rec)
    roots = sorted({z.root_note for z in sampler.zones})
    assert roots == [60, 69]


# ---------------------------------------------------------------------------
# Task 6 (85d0fcf9): Opt-in gain-matched FX auditioning
# ---------------------------------------------------------------------------


def test_fx_chain_master_pipeline_and_control_room_gain_match(tmp_path: Path) -> None:
    dry = _sine_buf(440.0, duration_s=1.0, amp=0.2)
    dry_lufs = _measure_integrated_lufs(dry)

    # 1. FXChain.process(..., gain_match=True) matches loudness; default False does not
    boost_chain = FXChain().gain(gain_db=9.0)
    wet_unmatched = boost_chain.process(dry)
    wet_matched = boost_chain.process(dry, gain_match=True)
    assert _measure_integrated_lufs(wet_unmatched) == pytest.approx(
        dry_lufs + 9.0, abs=0.25
    )
    assert _measure_integrated_lufs(wet_matched) == pytest.approx(dry_lufs, abs=0.25)

    # Silence safety: never amplifies digital silence
    silent = AudioBuffer.silence(SAMPLE_RATE)
    assert compute_gain_match_db(silent, silent) == 0.0
    assert np.all(apply_gain_match(silent, silent).data == 0.0)

    # 2. MasterPipeline gain_match=True matches input loudness
    pipe = MasterPipeline(target_lufs=-10.0, gain_match=True)
    mastered = pipe.process(dry)
    assert _measure_integrated_lufs(mastered) == pytest.approx(dry_lufs, abs=0.3)

    # 3. Control Room gain_match + inspect + DAWproject sidecar round-trip
    cr_out = apply_control_room_dsp(dry, fx=boost_chain, gain_match=True)
    assert _measure_integrated_lufs(cr_out) == pytest.approx(dry_lufs, abs=0.25)

    sess = Session(bpm=120.0, bars=1)
    sess.add_track("pad", dry)
    sess.set_control_room(fx=boost_chain, gain_match=True)
    assert sess.inspect()["control_room"]["gain_match"] is True

    mon_out = sess.monitor(dry)
    assert _measure_integrated_lufs(mon_out) == pytest.approx(dry_lufs, abs=0.25)

    dp_path = tmp_path / "gm.dawproject"
    export_dawproject(sess, dp_path, include_vibewhl_sidecar=True)
    loaded, _ = import_dawproject(dp_path)
    assert loaded.control_room.gain_match is True
