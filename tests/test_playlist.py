"""Phase 1 acceptance tests (TODO.md Phase 1): Pattern, Playlist, inspect, presets."""

from __future__ import annotations

import numpy as np
import pytest

from vibewhl import (
    AudioBuffer,
    AudioClip,
    AutomationClip,
    AutomationLane,
    NoteEvent,
    Pattern,
    PatternClip,
    Playlist,
    Session,
)
from vibewhl.core.playlist import ChordLane, expand_pattern_clip
from vibewhl.instruments.wavetable import WavetableSynth


def test_note_event_expression_defaults_and_validation() -> None:
    n = NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0)
    assert n.fine_pitch_cents == 0.0
    assert n.pan == 0.0
    assert n.slide is False and n.porta is False
    assert n.chance == 1.0
    assert n.velocity_range == 0
    assert n.mod_x == 0.5 and n.mod_y == 0.5
    assert n.expression is None
    # Old 5-field kwargs construction still works (new fields appended after channel).
    n2 = NoteEvent(pitch=62, start_beat=1.0, duration_beats=0.5, velocity=90, channel=9)
    assert (n2.pitch, n2.start_beat, n2.velocity, n2.channel) == (62, 1.0, 90, 9)
    with pytest.raises(ValueError):
        NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, chance=1.5)
    with pytest.raises(ValueError):
        NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, pan=2.0)


def _sample_pattern() -> Pattern:
    p = Pattern(name="riff")
    p.add_note(60, 0.0, 0.5, velocity=100)
    p.add_note("E4", 0.5, 0.5, velocity=90, pan=-0.5, fine_pitch_cents=25.0)
    p.add_note(
        NoteEvent(pitch=67, start_beat=1.0, duration_beats=1.0, velocity=80, slide=True)
    )
    return p


def test_pattern_builders_and_transforms_are_pure() -> None:
    p = _sample_pattern()
    assert len(p) == 3
    assert p.end_beat == 2.0

    t = p.transpose(12)
    assert [n.pitch for n in t.notes] == [72, 76, 79]
    assert [n.pitch for n in p.notes] == [60, 64, 67]  # original untouched
    assert (
        t.notes[1].pan == -0.5 and t.notes[1].fine_pitch_cents == 25.0
    )  # expression preserved

    s = p.shift(1.5)
    assert [n.start_beat for n in s.notes] == [1.5, 2.0, 2.5]

    r = p.repeat(3)
    assert len(r) == 9
    assert r.notes[3].start_beat == 2.0  # second copy starts at first end_beat

    sliced = p.slice(0.25, 1.5)
    assert sliced.notes[0].start_beat == 0.0
    assert sliced.notes[0].duration_beats == 0.25  # trimmed at window start
    assert sliced.length_beats == 1.25

    merged = p.merge(p.transpose(7))
    assert len(merged) == 6

    c = p.clone()
    c.notes[0].pitch = 61
    assert p.notes[0].pitch == 60

    q = Pattern().add_note(60, 0.13, 0.5).add_note(62, 0.62, 0.5).quantize(0.25)
    assert [n.start_beat for n in q.notes] == [0.25, 0.5]

    h1 = p.humanize(seed=7)
    h2 = p.humanize(seed=7)
    assert [n.start_beat for n in h1.notes] == [
        n.start_beat for n in h2.notes
    ]  # deterministic
    assert h1.notes[2].slide is True  # expression fields preserved through humanize


def test_pattern_chance_resolution_is_seeded() -> None:
    p = Pattern()
    for i in range(20):
        p.add_note(60, float(i), 0.5, velocity=100, chance=0.5, velocity_range=10)
    a = p.resolve_chance(seed=3)
    b = p.resolve_chance(seed=3)
    assert [n.start_beat for n in a.notes] == [n.start_beat for n in b.notes]
    assert 0 < len(a) < 20
    assert all(90 <= n.velocity <= 110 for n in a.notes)
    certain = Pattern().add_note(60, 0.0, 1.0, chance=1.0)
    assert len(certain.resolve_chance(seed=999)) == 1


def test_pattern_from_steps_shapes() -> None:
    p = Pattern.from_steps(
        [60, None, (62, 80), 0, {"pitch": 64, "velocity": 70, "pan": 0.5}],
        step_beats=0.25,
    )
    assert [(n.pitch, n.start_beat, n.velocity) for n in p.notes] == [
        (60, 0.0, 100),
        (62, 0.5, 80),
        (64, 1.0, 70),
    ]
    assert p.notes[2].pan == 0.5

    drums = Pattern.from_steps("x..x", pitch=36, step_beats=0.5)
    assert [n.pitch for n in drums.notes] == [36, 36]

    multi = Pattern.from_steps([[60, None], [48, 48]], step_beats=1.0, rotation=1)
    assert sorted((n.pitch, n.start_beat) for n in multi.notes) == [
        (48, 0.0),
        (48, 1.0),
        (60, 1.0),
    ]


def test_default_pattern_clip_keeps_terminal_pedal_and_pitch_bend() -> None:
    pattern = Pattern().add_note(60, 0.0, 1.0)
    pattern.add_cc(64, 127, beat=0.0).add_cc(64, 0, beat=1.0)
    pattern.add_pitch_bend(1.0, beat=1.0)

    notes, cc_events, pitch_bends = expand_pattern_clip(PatternClip(pattern, 0.0))
    assert len(notes) == 1
    assert [(event.controller, event.value, event.beat) for event in cc_events] == [
        (64, 127, 0.0),
        (64, 0, 1.0),
    ]
    assert [(event.semitones, event.beat) for event in pitch_bends] == [(1.0, 1.0)]

    _, explicit_cc, explicit_bends = expand_pattern_clip(PatternClip(pattern, 0.0, 1.0))
    assert [event.beat for event in explicit_cc] == [0.0]
    assert explicit_bends == []


def test_pattern_euclidean_maximally_even_and_rotation() -> None:
    def bits(p: Pattern, steps: int) -> list[int]:
        hits = {round(n.start_beat / 0.25) for n in p.notes}
        return [1 if i in hits else 0 for i in range(steps)]

    for pulses, steps in [
        (3, 8),
        (5, 8),
        (5, 16),
        (7, 16),
        (2, 5),
        (4, 16),
        (0, 8),
        (8, 8),
    ]:
        p = Pattern.euclidean(pulses, steps, pitch=36)
        b = bits(p, steps)
        assert sum(b) == pulses
        if 0 < pulses < steps:
            hits = [i for i, v in enumerate(b) if v]
            gaps = [hits[i + 1] - hits[i] for i in range(len(hits) - 1)] + [
                steps - hits[-1] + hits[0]
            ]
            assert max(gaps) - min(gaps) <= 1, (
                f"E({pulses},{steps}) not maximally even: {b}"
            )
    assert bits(Pattern.euclidean(4, 16), 16) == [1, 0, 0, 0] * 4
    rotated = Pattern.euclidean(4, 16, rotation=1)
    assert bits(rotated, 16)[0] == 0 and bits(rotated, 16)[3] == 1
    with pytest.raises(ValueError):
        Pattern.euclidean(9, 8)


def test_pattern_cc_and_pitch_bend_lanes() -> None:
    p = _sample_pattern()
    p.add_cc(64, 127, beat=0.0).add_cc_event(11, 80, beat=1.0)
    p.add_pitch_bend(-2.0, beat=0.5)
    assert [e.controller for e in p.cc_events] == [64, 11]
    assert p.pitch_bends[0].semitones == -2.0
    shifted = p.shift(1.0)
    assert shifted.cc_events[0].beat == 1.0
    assert np.all(np.isfinite([e.beat for e in shifted.pitch_bends]))


def test_instrument_track_renders_pattern_clips_to_one_stem(tmp_path) -> None:
    session = Session(bpm=120.0, bars=2.0)
    pat = Pattern().add_note(60, 0.0, 1.0).add_note(64, 1.0, 1.0).add_note(67, 2.0, 1.0)

    class CapturingSynth:
        def __init__(self) -> None:
            self.delegate = WavetableSynth("moog")
            self.rendered_notes: list[NoteEvent] = []

        def render(self, notes, **kwargs):
            self.rendered_notes = list(notes)
            return self.delegate.render(notes, **kwargs)

    instrument = CapturingSynth()
    session.add_instrument_track(
        "keys",
        instrument,
        clips=[PatternClip(pat, 0.0, 4.0), PatternClip(pat, 4.0, 4.0, transpose=12)],
    )
    bundle = session.render(tmp_path / "out")
    assert set(bundle.stems) == {"keys"}
    stem = bundle.stems["keys"]
    tl = session.timeline
    first_half = stem.data[:, : tl.beats_to_samples(4.0)]
    second_half = stem.data[:, tl.beats_to_samples(4.0) :]
    assert np.max(np.abs(first_half)) > 0.01
    assert np.max(np.abs(second_half)) > 0.01
    # Same Pattern object reused (shared), transposed only in second placement.
    info = session.inspect()
    assert len(info["tracks"]["keys"]["clips"]) == 2
    assert info["tracks"]["keys"]["instrument"] == "CapturingSynth"
    assert [(note.start_beat, note.pitch) for note in instrument.rendered_notes] == [
        (0.0, 60),
        (1.0, 64),
        (2.0, 67),
        (4.0, 72),
        (5.0, 76),
        (6.0, 79),
    ]


def test_multi_clip_audio_track_click_free_trim(tmp_path) -> None:
    src = AudioBuffer(np.full((2, 48000), 0.5, dtype=np.float32))
    session = Session(bpm=120.0, bars=1.0)
    session.add_track(
        "sfx",
        clips=[
            AudioClip(
                src,
                1.0,
                trim_start_sec=0.1,
                trim_end_sec=0.3,
                fade_in_ms=5.0,
                fade_out_ms=5.0,
            ),
            AudioClip(src, 3.0, trim_start_sec=0.0, trim_end_sec=0.1, gain_db=-6.0),
        ],
    )
    bundle = session.render(tmp_path / "out")
    stem = bundle.stems["sfx"].data[0]
    tl = session.timeline
    start_idx = tl.beats_to_samples(1.0)
    assert stem[start_idx] == pytest.approx(
        0.0, abs=1e-6
    )  # declick fade starts at zero
    assert stem[start_idx + 4800] == pytest.approx(0.5, abs=0.01)
    # Click-free boundary: max sample-to-sample jump stays small (no step discontinuity).
    boundary = stem[start_idx - 5 : start_idx + 4800]
    assert np.max(np.abs(np.diff(boundary))) < 0.05


def test_chord_lane_follow_chords_repitches_deterministically() -> None:
    pat = Pattern()
    for beat in (0.0, 4.0, 8.0, 12.0):
        pat.add_note(62, beat, 1.0)  # D in every bar
    lane = ChordLane()
    lane.add_chord(0.0, "C", 4.0)
    lane.add_chord(4.0, "G", 4.0)
    lane.add_chord(8.0, "Am", 4.0)
    lane.add_chord(12.0, "F", 4.0)
    clip = PatternClip(pat, 0.0, 16.0, follow_chords=True)
    notes, _cc, _bends = expand_pattern_clip(clip, chord_lane=lane, follow_chords=True)
    # D -> C (tie down) under C; D stays under G; D -> C under Am and F.
    assert [n.pitch for n in notes] == [60, 62, 60, 60]
    # Non-destructive: stored pattern unchanged; no-follow expansion leaves pitches alone.
    assert [n.pitch for n in pat.notes] == [62, 62, 62, 62]
    plain, _c, _b = expand_pattern_clip(clip, chord_lane=lane, follow_chords=False)
    assert [n.pitch for n in plain] == [62, 62, 62, 62]
    # Gap in chord lane: notes pass through unchanged.
    gappy = ChordLane()
    gappy.add_chord(0.0, "G", 4.0)
    notes2, _c2, _b2 = expand_pattern_clip(clip, chord_lane=gappy, follow_chords=True)
    assert [n.pitch for n in notes2] == [62, 62, 62, 62]


def test_sections_duplicate_reorder_mute_and_slice() -> None:
    pl = Playlist()
    pl.add_section("A", 0.0, 4.0)
    pl.add_section("B", 4.0, 4.0)
    pat_a = Pattern().add_note(60, 0.0, 1.0)
    pat_b = Pattern().add_note(62, 0.0, 1.0)
    pl.add_clip("keys", PatternClip(pat_a, 0.0, 4.0))
    pl.add_clip("keys", PatternClip(pat_b, 4.0, 4.0))
    pl.add_chord(0.0, "C", 4.0)

    copy_sec = pl.duplicate_section("A")
    assert copy_sec.start_beat == 4.0
    starts = sorted(float(c.start_beat) for c in pl.clips_for("keys"))
    # Insert semantics: duplicated A at 4, original B pushed to 8.
    assert starts == [0.0, 4.0, 8.0]
    assert pl.sections.get("B").start_beat == 8.0
    assert [b.start_beat for b in pl.chord_lane.blocks] == [0.0, 4.0]

    pl.mute_section("B")
    assert pl.sections.get("B").mute is True
    pl.mute_section("B", mute=False)

    pl.reorder_sections(["B", "A", copy_sec.name])
    assert [s.name for s in pl.sections] == ["B", "A", copy_sec.name]
    assert pl.sections.get("B").start_beat == 0.0
    assert pl.sections.get("A").start_beat == 4.0
    # B's clip (D) moved to beat 0 with its section.
    assert min(float(c.start_beat) for c in pl.clips_for("keys")) == 0.0

    sliced = pl.slice_range(0.0, 2.0)
    sliced_clips = sliced.clips_for("keys")
    assert len(sliced_clips) == 1
    assert isinstance(sliced_clips[0], PatternClip)
    assert sliced_clips[0].pattern.notes[0].pitch == 62  # B content in [0,2)
    assert sliced.sections.get("B").length_beats == 2.0


def test_session_inspect_reports_playlist_and_automation_clip(tmp_path) -> None:
    session = Session(bpm=120.0, bars=1.0)
    const = AudioBuffer(np.full((2, 48000), 0.5, dtype=np.float32))
    session.add_track("tone", const)
    session.playlist.add_section("Intro", 0.0, 4.0)
    session.playlist.add_chord(0.0, "Cmaj7", 4.0)
    session.add_clip(
        "tone",
        AutomationClip(
            lane=AutomationLane.from_pairs([(0.0, 0.0), (2.0, -60.0)]),
            target="volume",
            start_beat=0.0,
            length_beats=2.0,
        ),
    )
    info = session.inspect()
    assert info["playlist"]["sections"][0]["name"] == "Intro"
    assert info["playlist"]["chord_lane"][0]["chord"] == "Cmaj7"
    assert info["playlist"]["clips"]["tone"][0]["type"] == "AutomationClip"
    assert info["tracks"]["tone"]["clips"][0]["target"] == "volume"
    assert info["tempo_points"] == []
    assert info["total_samples"] == session.total_samples

    bundle = session.render(tmp_path / "out")
    stem = bundle.stems["tone"].data[0]
    tl = session.timeline
    assert abs(stem[100]) > 0.4  # starts at 0 dB
    fade_sample = tl.beats_to_samples(0.5)
    assert (
        0.0 < abs(stem[fade_sample]) < abs(stem[100])
    )  # fade is active while source still plays


def test_preset_pattern_roundtrip_and_sfz_soundfont_kinds(tmp_path) -> None:
    from vibewhl import SFZInstrument
    from vibewhl.assembly.presets import build_instrument_from_preset
    from vibewhl.assets import get_starter_sfz
    from vibewhl.core.presets import (
        Preset,
        load_preset,
        pattern_from_preset,
        preset_from_pattern,
        save_preset,
    )

    pat = Pattern(name="riff")
    pat.add_note(
        60, 0.0, 0.5, velocity=90, pan=-0.25, fine_pitch_cents=15.0, chance=0.75
    )
    pat.add_cc(64, 127, beat=0.0)
    pat.add_pitch_bend(-1.5, beat=0.25)
    preset = preset_from_pattern(pat, tags=["test"])
    assert preset.kind == "pattern"
    path = save_preset(preset, tmp_path / "riff.json")
    pat2 = pattern_from_preset(load_preset(path))
    assert pat2.notes[0].pan == -0.25
    assert pat2.notes[0].fine_pitch_cents == 15.0
    assert pat2.notes[0].chance == 0.75
    assert pat2.cc_events[0].controller == 64
    assert pat2.pitch_bends[0].semitones == -1.5

    sfz_preset = Preset(
        name="piano", kind="sfz", instrument=str(get_starter_sfz("piano"))
    )
    inst = build_instrument_from_preset(sfz_preset)
    assert isinstance(inst, SFZInstrument)
    # Alias kind works too.
    alias = Preset(
        name="piano2", kind="sfz_instrument", instrument=str(get_starter_sfz("piano"))
    )
    assert isinstance(build_instrument_from_preset(alias), SFZInstrument)
    with pytest.raises(ValueError, match="requires"):
        build_instrument_from_preset(Preset(name="bad", kind="sfz"))
    with pytest.raises(ValueError, match="requires"):
        build_instrument_from_preset(Preset(name="bad2", kind="soundfont"))
    with pytest.raises(ValueError, match="pattern_from_preset"):
        build_instrument_from_preset(preset)


def test_expand_pattern_clip_with_offset_beats_and_slice_preserves_cc_and_bends() -> (
    None
):
    pat = Pattern(name="lead")
    pat.add_note(60, 0.0, 1.0).add_note(64, 2.0, 1.0).add_note(67, 3.0, 1.0)
    pat.add_cc(64, 127, beat=2.5)
    pat.add_pitch_bend(1.5, beat=3.25)

    clip = PatternClip(pat, start_beat=8.0, length_beats=2.0, offset_beats=2.0)
    notes, cc, bends = expand_pattern_clip(clip)
    # Offset 2.0 rebases beat 2.0 -> clip start 8.0 (not 10.0).
    assert [(n.pitch, n.start_beat) for n in notes] == [(64, 8.0), (67, 9.0)]
    assert [(e.controller, e.beat) for e in cc] == [(64, 8.5)]
    assert [(e.semitones, e.beat) for e in bends] == [(1.5, 9.25)]

    pl = Playlist()
    pl.add_clip("lead", clip)
    sliced = pl.slice_range(8.0, 10.0)
    sc = sliced.clips_for("lead")[0]
    assert isinstance(sc, PatternClip)
    assert isinstance(sc.pattern, Pattern)
    assert [(e.controller, e.beat) for e in sc.pattern.cc_events] == [(64, 0.5)]
    assert [(e.semitones, e.beat) for e in sc.pattern.pitch_bends] == [(1.5, 1.25)]


def test_pattern_transpose_shift_validation_and_from_steps_tokens() -> None:
    p = Pattern().add_note(120, 0.5, 1.0)
    with pytest.raises(ValueError):
        p.transpose(12)
    with pytest.raises(ValueError):
        p.shift(-1.0)

    # Flat list of single-char step tokens is one lane, not N 1-step lanes.
    flat = Pattern.from_steps(
        ["x", ".", ".", "x"], pitch=36, step_beats=0.5, velocities=[110, 0, 0, 80]
    )
    assert [(n.pitch, n.start_beat, n.velocity) for n in flat.notes] == [
        (36, 0.0, 110),
        (36, 1.5, 80),
    ]

    # Binary string "1010" and bool cells [True, False, True].
    binary = Pattern.from_steps("1010", pitch=42, step_beats=0.25)
    assert [n.start_beat for n in binary.notes] == [0.0, 0.5]
    bools = Pattern.from_steps([True, False, True], pitch=42, step_beats=0.5)
    assert [n.start_beat for n in bools.notes] == [0.0, 1.0]


def test_audioclip_tempo_ramp_and_slice_stretched_reversed_and_sections_reorder() -> (
    None
):
    from vibewhl import Timeline
    from vibewhl.core.playlist import SectionsLane

    # Tempo ramp: beat 0..4 at 60 BPM (1 s/beat), beat 4..8 at 120 BPM (0.5 s/beat).
    tl = Timeline(
        bpm=60.0, tempo_points=[(0.0, 60.0), (4.0, 60.0), (4.0, 120.0), (8.0, 120.0)]
    )
    src = AudioBuffer(
        np.linspace(0.0, 1.0, 48000 * 4, dtype=np.float32)[np.newaxis, :].repeat(
            2, axis=0
        )
    )
    clip = AudioClip(src, start_beat=4.0, length_beats=2.0)
    assert clip.end_beat_for(tl) == pytest.approx(6.0, abs=1e-4)
    assert clip.segment_duration_seconds(tl) == pytest.approx(1.0, abs=1e-4)
    assert clip.render_segment(tl).num_samples == 48000

    # Stretched + reversed AudioClip slicing maps timeline seconds back to source bounds.
    tl120 = Timeline(bpm=120.0)
    pl = Playlist()
    pl.add_clip(
        "fx", AudioClip(src, start_beat=0.0, stretch_rate=2.0, reverse=True)
    )  # 4s src -> 2s (4 beats)
    sliced = pl.slice_range(
        0.0, 2.0, timeline=tl120
    )  # first 1s of reversed output = last 2s of source
    sc = sliced.clips_for("fx")[0]
    assert isinstance(sc, AudioClip)
    assert sc.trim_start_sec == pytest.approx(2.0, abs=1e-3)
    assert sc.trim_end_sec == pytest.approx(4.0, abs=1e-3)

    # SectionsLane.reorder_sections updates start_beat directly.
    lane = SectionsLane()
    lane.add_section("A", 0.0, 4.0)
    lane.add_section("B", 4.0, 8.0)
    lane.reorder_sections(["B", "A"])
    assert [(s.name, s.start_beat) for s in lane.sections] == [("B", 0.0), ("A", 8.0)]


def test_apply_warp_rejects_oversized_and_non_finite_destination_times() -> None:
    from vibewhl.core.buffer import SAMPLE_RATE
    from vibewhl.core.playlist import _MAX_WARP_SAMPLES, _apply_warp

    buf = AudioBuffer.silence(4800)
    oversized_sec = (_MAX_WARP_SAMPLES / SAMPLE_RATE) + 10.0

    # Non-empty buffer with oversized destination time fails fast without allocating
    with pytest.raises(
        ValueError, match="warp output length.*exceeds maximum allowed limit"
    ):
        _apply_warp(buf, [(0.0, 0.0), (0.1, oversized_sec)])

    # Empty buffer also enforces the cap before AudioBuffer.silence(out_len)
    with pytest.raises(
        ValueError, match="warp output length.*exceeds maximum allowed limit"
    ):
        _apply_warp(AudioBuffer.silence(0), [(0.0, 0.0), (0.1, 10_000_000.0)])

    # Non-finite markers are rejected
    with pytest.raises(ValueError, match="finite"):
        _apply_warp(buf, [(0.0, 0.0), (0.1, float("inf"))])


def test_render_instrument_notes_tuning_forwarding_and_unsupported_warning() -> None:
    from vibewhl.core.playlist import render_instrument_notes
    from vibewhl.core.timeline import Timeline
    from vibewhl.theory.tuning import TuningSystem

    tl = Timeline(bpm=120.0)
    notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0)]
    tuning = TuningSystem.preset("24-TET")

    class _NoTuningInstrument:
        def __init__(self) -> None:
            self.called = False

        def render(self, notes, *, timeline=None, duration_beats=None):  # type: ignore[no-untyped-def]
            self.called = True
            return AudioBuffer.silence(tl.beats_to_samples(duration_beats or 4.0))

    class _AcceptsTuningInstrument:
        def __init__(self) -> None:
            self.received_tuning = None

        def render(self, notes, *, timeline=None, duration_beats=None, tuning=None):  # type: ignore[no-untyped-def]
            self.received_tuning = tuning
            return AudioBuffer.silence(tl.beats_to_samples(duration_beats or 4.0))

    supporting = _AcceptsTuningInstrument()
    render_instrument_notes(supporting, notes, tl, 4.0, tuning=tuning)
    assert supporting.received_tuning is tuning

    unsupported = _NoTuningInstrument()
    with pytest.warns(
        UserWarning, match=r"_NoTuningInstrument\.render\(\) does not accept 'tuning'"
    ):
        buf = render_instrument_notes(unsupported, notes, tl, 4.0, tuning=tuning)
    assert unsupported.called is True
    assert buf.num_samples == tl.beats_to_samples(4.0)

    # Playlist.add_key_marker forwards tuning to KeyMap
    pl = Playlist()
    marker = pl.add_key_marker(4.0, "D", "minor", label="mod", tuning=tuning)
    assert marker.tuning is tuning
    key = pl.key_at(4.0)
    assert key is not None
    assert key.tuning is tuning


def _sine_buf(amp: float, dur_sec: float = 0.6, freq_hz: float = 440.0) -> AudioBuffer:
    n = round(dur_sec * 48000)
    t = np.arange(n, dtype=np.float32) / 48000.0
    w = (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    return AudioBuffer(np.vstack([w, w]))


def test_audio_clip_normalize_gain_non_destructive_and_modes() -> None:
    # Build a buffer with quiet first half (0.1) and loud second half (0.8)
    quiet = _sine_buf(0.1, dur_sec=0.5)
    loud = _sine_buf(0.8, dur_sec=0.5)
    combined = AudioBuffer(np.concatenate([quiet.data, loud.data], axis=1))

    # Measure only trimmed window [0.0, 0.5) -> peak is 0.1 (-20 dBFS)
    clip = AudioClip(combined, start_beat=0.0, trim_start_sec=0.0, trim_end_sec=0.5)
    norm_peak = clip.normalize_gain(-6.0, mode="peak")
    assert norm_peak is not clip
    assert norm_peak.source is clip.source  # zero-copy: same AudioBuffer instance
    assert abs(norm_peak.gain_db - 14.0) < 0.05

    # RMS mode: 0.1 sine RMS is -23.0103 dBFS -> target -12.0 requires +11.0103 dB
    norm_rms = clip.normalize_gain(-12.0, mode="rms")
    assert norm_rms.source is clip.source
    assert abs(norm_rms.gain_db - 11.0103) < 0.15

    # LUFS mode with true-peak ceiling
    norm_lufs = clip.normalize_gain(-6.0, mode="lufs", max_true_peak_dbtp=-3.0)
    assert norm_lufs.source is clip.source
    # Peak of 0.1 (-20 dBFS) + gain_db cannot exceed -3.0 dBTP -> gain_db <= 17.0
    assert norm_lufs.gain_db <= 17.05

    # True peak mode
    norm_tp = clip.normalize_gain(target=-2.0, mode="true_peak")
    assert abs(norm_tp.gain_db - 18.0) < 0.1

    # Silent and zero-length clips remain unchanged
    silent_clip = AudioClip(AudioBuffer.silence(4800), start_beat=0.0, gain_db=-3.5)
    silent_norm = silent_clip.normalize_gain(-1.0)
    assert silent_norm.gain_db == -3.5
    assert silent_norm.source is silent_clip.source

    empty_clip = AudioClip(AudioBuffer.silence(0), start_beat=0.0, gain_db=2.0)
    empty_norm = empty_clip.normalize_gain(-1.0)
    assert empty_norm.gain_db == 2.0


def test_playlist_and_session_normalize_clips_common_gain_and_idempotency() -> None:
    b_quiet = _sine_buf(0.1, dur_sec=0.5)  # -20 dBFS
    b_mid = _sine_buf(0.25, dur_sec=0.5)  # ~-12.04 dBFS
    b_muted = _sine_buf(0.5, dur_sec=0.5)  # ~-6.02 dBFS

    pl = Playlist()
    pl.add_clip("a", AudioClip(b_quiet, start_beat=0.0, gain_db=0.0))
    pl.add_clip("a", AudioClip(b_mid, start_beat=2.0, gain_db=-2.0))
    pl.add_clip("b", AudioClip(b_muted, start_beat=0.0, gain_db=0.0, mute=True))

    # Common gain across all unmuted clips: effective levels are -20 and -14.04 -> max = -14.04
    # Target -6.0 -> delta = +8.04 dB applied to both
    counts = pl.normalize_clips(-6.0, mode="peak", common_gain=True)
    assert counts == {"a": 2}
    c0, c1 = pl.clips_for("a")
    c_muted = pl.clips_for("b")[0]
    assert isinstance(c0, AudioClip) and isinstance(c1, AudioClip)
    assert isinstance(c_muted, AudioClip)
    assert c0.source is b_quiet and c1.source is b_mid
    assert c_muted.gain_db == 0.0  # muted skipped when include_muted=False
    g0_first, g1_first = c0.gain_db, c1.gain_db
    # Relative difference preserved: (g1 - g0) == -2.0
    assert abs((g1_first - g0_first) - (-2.0)) < 1e-6

    # Second call with same args is idempotent
    pl.normalize_clips(-6.0, mode="peak", common_gain=True)
    c0_b, c1_b = pl.clips_for("a")
    assert isinstance(c0_b, AudioClip) and isinstance(c1_b, AudioClip)
    assert abs(c0_b.gain_db - g0_first) < 1e-5
    assert abs(c1_b.gain_db - g1_first) < 1e-5

    # Include muted + per_track + true-peak ceiling
    counts_pt = pl.normalize_clips(
        -1.0,
        mode="peak",
        common_gain=True,
        per_track=True,
        include_muted=True,
        max_true_peak_dbtp=-3.0,
    )
    assert counts_pt == {"a": 2, "b": 1}
    c_muted_after = pl.clips_for("b")[0]
    assert isinstance(c_muted_after, AudioClip)
    # b_muted peak is -6.02 dBFS; capped at -3.0 dBTP -> gain_db <= ~3.05 dB
    assert c_muted_after.gain_db <= 3.1

    # Session.normalize_clips delegation
    s = Session(bpm=120.0, bars=2)
    s.add_track("vox", clips=[AudioClip(b_quiet, start_beat=0.0)])
    res = s.normalize_clips(-3.0, mode="peak")
    assert res == {"vox": 1}
    vox_clip = s.playlist.clips_for("vox")[0]
    assert isinstance(vox_clip, AudioClip)
    assert abs(vox_clip.gain_db - 17.0) < 0.05
