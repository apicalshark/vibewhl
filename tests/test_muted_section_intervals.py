"""Tests for muted-section interval enforcement and section removal key_map cleanup."""

from __future__ import annotations

from pathlib import Path

import mido
import numpy as np

from vibewhl import Synth
from vibewhl.core.automation import AutomationLane, AutomationPoint
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.modulation import ADSRModulator
from vibewhl.core.pattern import Pattern
from vibewhl.core.playlist import (
    AudioClip,
    AutomationClip,
    PatternClip,
    Playlist,
    SectionsLane,
)
from vibewhl.core.session import Session
from vibewhl.core.timeline import CCEvent, NoteEvent, PitchBendEvent, Timeline
from vibewhl.fx.chain import FXChain


def _peak(buf: AudioBuffer) -> float:
    return float(np.max(np.abs(buf.data))) if buf.num_samples > 0 else 0.0


def _slice_beats(
    buf: AudioBuffer, tl: Timeline, start_beat: float, end_beat: float
) -> AudioBuffer:
    s0 = tl.beats_to_samples(start_beat)
    s1 = tl.beats_to_samples(end_beat)
    return AudioBuffer(buf.data[:, s0:s1].copy())


def _sine_buf(freq_hz: float, duration_sec: float, amp: float = 0.5) -> AudioBuffer:
    n = round(duration_sec * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    wave = (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    return AudioBuffer(np.vstack([wave, wave]))


def _dc_buf(duration_sec: float, amp: float = 0.5) -> AudioBuffer:
    n = round(duration_sec * SAMPLE_RATE)
    return AudioBuffer(np.full((2, n), amp, dtype=np.float32))


class _DryToneInstrument:
    """Deterministic zero-release test instrument for exact boundary verification."""

    def __init__(self, amp: float = 0.4) -> None:
        self.amp = amp
        self.last_notes: list[NoteEvent] = []
        self.last_cc: list[CCEvent] = []
        self.last_bends: list[PitchBendEvent] = []

    def render(
        self,
        notes: list[NoteEvent],
        *,
        timeline: Timeline,
        duration_beats: float,
        cc_events: list[CCEvent] | None = None,
        pitch_bends: list[PitchBendEvent] | None = None,
    ) -> AudioBuffer:
        self.last_notes = list(notes)
        self.last_cc = list(cc_events or [])
        self.last_bends = list(pitch_bends or [])
        total = timeline.beats_to_samples(duration_beats)
        out = np.zeros((2, total), dtype=np.float32)
        for n in notes:
            s0 = max(0, timeline.beats_to_samples(float(n.start_beat)))
            s1 = min(
                total,
                timeline.beats_to_samples(
                    float(n.start_beat) + float(n.duration_beats)
                ),
            )
            if s1 <= s0:
                continue
            freq = 440.0 * (2.0 ** ((n.pitch - 69) / 12.0))
            t = np.arange(s1 - s0, dtype=np.float64) / SAMPLE_RATE
            wave = (self.amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
            out[0, s0:s1] += wave
            out[1, s0:s1] += wave
        return AudioBuffer(out)


def test_sections_lane_muted_intervals_and_active_spans() -> None:
    lane = SectionsLane()
    lane.add_section("A", 0.0, 8.0, mute=False)
    lane.add_section("B1", 8.0, 4.0, mute=True)
    lane.add_section("B2", 12.0, 4.0, mute=True)  # adjacent to B1 -> merged
    lane.add_section("C", 16.0, 8.0, mute=False)
    lane.add_section("D", 24.0, 4.0, mute=True)

    assert lane.muted_intervals() == [(8.0, 16.0), (24.0, 28.0)]
    assert lane.muted_intervals(4.0, 20.0) == [(8.0, 16.0)]
    assert lane.muted_intervals(10.0, 14.0) == [(10.0, 14.0)]
    assert lane.muted_intervals(16.0, 24.0) == []

    assert lane.active_spans(0.0, 28.0) == [(0.0, 8.0), (16.0, 24.0)]
    assert lane.active_spans(8.0, 16.0) == []
    assert lane.active_spans(6.0, 18.0) == [(6.0, 8.0), (16.0, 18.0)]
    assert lane.has_unmuted_overlap(8.0, 16.0) is False
    assert lane.has_unmuted_overlap(8.0, 16.5) is True
    assert lane.has_unmuted_overlap(0.0, 16.0) is True
    assert lane.is_muted_at(8.0) is True
    assert lane.is_muted_at(16.0) is False


def test_spanning_clips_silent_in_muted_section_across_render_and_preview(
    tmp_path: Path,
) -> None:
    """Acceptance criterion 1: full render, render_audio_clips, and previews at 0/4 preroll all yield 0.0 peak."""
    session = Session(bpm=120.0, bars=4)  # 16 beats = 8.0s
    session.playlist.add_section("A", 0.0, 8.0, mute=False)
    session.playlist.add_section("B", 8.0, 8.0, mute=True)

    tl = session.timeline
    pad_buf = _sine_buf(220.0, 8.0, amp=0.5)
    pad_clip = AudioClip(
        source=pad_buf,
        start_beat=0.0,
        length_beats=16.0,
        fade_in_ms=0.0,
        fade_out_ms=0.0,
        declick=False,
    )
    # 16-beat pattern with notes every 2 beats (including one crossing beat 8.0 and notes inside [8, 16))
    lead_notes = [
        NoteEvent(pitch=60, start_beat=0.0, duration_beats=2.0, velocity=100),
        NoteEvent(
            pitch=64, start_beat=6.0, duration_beats=4.0, velocity=100
        ),  # crosses 8.0 -> truncated at 8.0
        NoteEvent(
            pitch=67, start_beat=8.0, duration_beats=2.0, velocity=100
        ),  # starts at 8.0 -> dropped
        NoteEvent(
            pitch=72, start_beat=12.0, duration_beats=2.0, velocity=100
        ),  # inside B -> dropped
    ]
    lead_clip = PatternClip(
        pattern=Pattern(notes=lead_notes),
        start_beat=0.0,
        length_beats=16.0,
    )

    inst = _DryToneInstrument(amp=0.4)
    session.add_track("pad", clips=[pad_clip])
    session.add_track("lead", instrument=inst, clips=[lead_clip])

    # 1. Full render (bypass_mastering=True)
    bundle = session.render(tmp_path / "full", bypass_mastering=True)
    sec_a_mix = _slice_beats(bundle.mix, tl, 0.0, 8.0)
    sec_b_mix = _slice_beats(bundle.mix, tl, 8.0, 16.0)
    assert _peak(sec_a_mix) > 0.3
    assert _peak(sec_b_mix) == 0.0

    # 2. Standalone Playlist.render_audio_clips()
    standalone = session.playlist.render_audio_clips(
        "pad", tl, tl.beats_to_samples(16.0), clips=[pad_clip]
    )
    assert _peak(_slice_beats(standalone, tl, 0.0, 8.0)) > 0.3
    assert _peak(_slice_beats(standalone, tl, 8.0, 16.0)) == 0.0

    # 3. Preview with preroll_beats=0.0
    prev0 = session.render_preview(section="B", preroll_beats=0.0)
    assert _peak(prev0.audio) == 0.0

    # 4. Preview with preroll_beats=4.0
    prev4 = session.render_preview(section="B", preroll_beats=4.0)
    assert _peak(prev4.audio) == 0.0

    # 5. Original clips were not mutated
    assert len(lead_clip.pattern.notes) == 4
    assert lead_clip.pattern.notes[1].duration_beats == 4.0
    assert _peak(pad_clip.source) == _peak(pad_buf)


def test_spanning_clips_resume_cleanly_after_muted_middle_section(
    tmp_path: Path,
) -> None:
    """Acceptance criterion 3: clean resumption with chord-following, warp timing, and click-free transitions."""
    session = Session(bpm=120.0, bars=6)  # 24 beats = 12.0s
    session.playlist.add_section("A", 0.0, 8.0, mute=False)
    session.playlist.add_section("B", 8.0, 8.0, mute=True)
    session.playlist.add_section("C", 16.0, 8.0, mute=False)
    session.playlist.add_chord(0.0, "C", 8.0)
    session.playlist.add_chord(8.0, "F", 8.0)
    session.playlist.add_chord(16.0, "G", 8.0)

    tl = session.timeline
    # Constant DC buffer makes click/discontinuity detection unambiguous at mute boundaries.
    dc_clip = AudioClip(
        source=_dc_buf(12.0, amp=0.5),
        start_beat=0.0,
        length_beats=24.0,
        fade_in_ms=0.0,
        fade_out_ms=0.0,
        declick=False,
    )
    # Warped clip spanning A, B, C
    warped_clip = AudioClip(
        source=_sine_buf(330.0, 6.0, amp=0.3),
        start_beat=0.0,
        warp_markers=[(0.0, 0.0), (6.0, 12.0)],
        fade_in_ms=0.0,
        fade_out_ms=0.0,
        declick=False,
    )
    # Chord-following pattern spanning A, B, C
    pat_notes = [
        NoteEvent(
            pitch=61, start_beat=0.0, duration_beats=2.0, velocity=100
        ),  # C# -> C (60)
        NoteEvent(
            pitch=61, start_beat=10.0, duration_beats=2.0, velocity=100
        ),  # muted in B
        NoteEvent(
            pitch=61, start_beat=18.0, duration_beats=2.0, velocity=100
        ),  # C# -> D (62) or B (59) in G major
    ]
    inst = _DryToneInstrument(amp=0.3)
    session.add_track("dc", clips=[dc_clip])
    session.add_track("warped", clips=[warped_clip])
    session.add_track(
        "lead",
        instrument=inst,
        clips=[
            PatternClip(
                pattern=Pattern(notes=pat_notes), start_beat=0.0, follow_chords=True
            )
        ],
    )

    bundle = session.render(
        tmp_path / "resume", bypass_mastering=True, mix_subtype="FLOAT"
    )
    dc_stem = bundle.stems["dc"]
    warped_stem = bundle.stems["warped"]
    lead_stem = bundle.stems["lead"]

    # Section B is strictly silent across all stems
    assert _peak(_slice_beats(dc_stem, tl, 8.0, 16.0)) == 0.0
    assert _peak(_slice_beats(warped_stem, tl, 8.0, 16.0)) == 0.0
    assert _peak(_slice_beats(lead_stem, tl, 8.0, 16.0)) == 0.0

    # Sections A and C are active
    assert _peak(_slice_beats(dc_stem, tl, 0.0, 7.0)) > 0.45
    assert _peak(_slice_beats(dc_stem, tl, 17.0, 24.0)) > 0.45
    assert _peak(_slice_beats(warped_stem, tl, 17.0, 23.0)) > 0.2
    assert _peak(_slice_beats(lead_stem, tl, 18.0, 20.0)) > 0.2

    # Anti-click check: max sample-to-sample step around boundaries 8.0 and 16.0 is tiny (not a 0.5 step)
    b_start = tl.beats_to_samples(8.0)
    b_end = tl.beats_to_samples(16.0)
    enter_diff = float(
        np.max(np.abs(np.diff(dc_stem.data[0, b_start - 200 : b_start + 50])))
    )
    exit_diff = float(
        np.max(np.abs(np.diff(dc_stem.data[0, b_end - 50 : b_end + 200])))
    )
    assert enter_diff < 0.02, (
        f"Click detected entering muted section: max diff {enter_diff}"
    )
    assert exit_diff < 0.02, (
        f"Click detected exiting muted section: max diff {exit_diff}"
    )

    # Chord-following preserved in Section A (C major: pitch 60) and Section C (G major: pitch 59 or 62)
    assert len(inst.last_notes) == 2
    assert inst.last_notes[0].start_beat == 0.0
    assert inst.last_notes[0].pitch % 12 in {0, 4, 7}
    assert inst.last_notes[1].start_beat == 18.0
    assert inst.last_notes[1].pitch % 12 in {7, 11, 2}


def test_render_preview_preserves_reverb_tail_into_muted_section() -> None:
    """Constraint 2: reverb tails from unmuted pre-roll ring into muted section."""
    session = Session(bpm=120.0, bars=4)
    session.playlist.add_section("A", 0.0, 8.0, mute=False)
    session.playlist.add_section("B", 8.0, 8.0, mute=True)

    session.add_aux(
        "verb", fx=FXChain().convolution_reverb("concert_hall", wet=1.0, dry=0.0)
    )
    session.add_track(
        "hit",
        clips=[
            AudioClip(
                source=_sine_buf(440.0, 0.5, amp=0.8),
                start_beat=6.0,
                length_beats=1.0,
            )
        ],
        sends={"verb": 0.0},
    )

    prev0 = session.render_preview(section="B", preroll_beats=0.0)
    prev4 = session.render_preview(section="B", preroll_beats=4.0)
    assert _peak(prev0.audio) == 0.0
    assert _peak(prev4.audio) > 1e-3


def test_export_midi_enforces_muted_intervals(tmp_path: Path) -> None:
    """Acceptance criterion 2: no note-on/CC/pitch-bend in muted intervals; crossing notes truncated."""
    session = Session(bpm=120.0, bars=6)
    session.playlist.add_section("A", 0.0, 8.0, mute=False)
    session.playlist.add_section("B", 8.0, 8.0, mute=True)
    session.playlist.add_section("C", 16.0, 8.0, mute=False)

    pat = Pattern(
        notes=[
            NoteEvent(pitch=60, start_beat=0.0, duration_beats=2.0, velocity=100),
            NoteEvent(
                pitch=64, start_beat=6.0, duration_beats=6.0, velocity=100
            ),  # crosses 8.0 -> ends at 8.0
            NoteEvent(
                pitch=67, start_beat=8.0, duration_beats=2.0, velocity=100
            ),  # starts at 8.0 -> dropped
            NoteEvent(
                pitch=69, start_beat=12.0, duration_beats=6.0, velocity=100
            ),  # starts in B -> dropped
            NoteEvent(
                pitch=72, start_beat=16.0, duration_beats=2.0, velocity=100
            ),  # starts at C -> kept
        ],
        cc_events=[
            CCEvent(beat=4.0, controller=1, value=64),
            CCEvent(beat=8.0, controller=1, value=100),  # muted
            CCEvent(beat=12.0, controller=1, value=120),  # muted
            CCEvent(beat=16.0, controller=1, value=32),  # unmuted
        ],
        pitch_bends=[
            PitchBendEvent(beat=2.0, semitones=0.5),
            PitchBendEvent(beat=10.0, semitones=1.0),  # muted
            PitchBendEvent(beat=18.0, semitones=-0.5),  # unmuted
        ],
    )
    clip = PatternClip(pattern=pat, start_beat=0.0, length_beats=24.0)
    session.add_track("lead", instrument=Synth("pluck"), clips=[clip])

    midi_path = session.export_midi(tmp_path / "out.mid", ticks_per_beat=480)
    mid = mido.MidiFile(midi_path)
    tpb = mid.ticks_per_beat

    note_ons: list[tuple[float, int]] = []
    note_offs: list[tuple[float, int]] = []
    cc_beats: list[float] = []
    bend_beats: list[float] = []

    for track in mid.tracks:
        tick = 0
        for msg in track:
            tick += msg.time
            beat = tick / tpb
            if msg.type == "note_on" and msg.velocity > 0:
                note_ons.append((beat, msg.note))
            elif msg.type == "note_off" or (
                msg.type == "note_on" and msg.velocity == 0
            ):
                note_offs.append((beat, msg.note))
            elif msg.type == "control_change":
                cc_beats.append(beat)
            elif msg.type == "pitchwheel":
                bend_beats.append(beat)

    assert sorted(p for _, p in note_ons) == [60, 64, 72]
    for beat, _ in note_ons:
        assert not (8.0 <= beat < 16.0), (
            f"Note-on leaked in muted section at beat {beat}"
        )
    # Pitch 64 started at 6.0 and must end at 8.0 (not 12.0)
    offs_64 = [beat for beat, p in note_offs if p == 64]
    assert len(offs_64) == 1
    assert abs(offs_64[0] - 8.0) < 1e-3

    assert [round(b, 3) for b in cc_beats] == [4.0, 16.0]
    assert [round(b, 3) for b in bend_beats] == [2.0, 18.0]


def test_validate_reports_missing_instrument_by_unmuted_overlap() -> None:
    """Acceptance criterion 4: validate() checks unmuted overlap, not just clip.start_beat."""
    # Case 1: PatternClip starts inside muted section [0, 8) but extends into unmuted [8, 16)
    s1 = Session(bpm=120.0, bars=4)
    s1.playlist.add_section("A", 0.0, 8.0, mute=True)
    s1.playlist.add_section("B", 8.0, 8.0, mute=False)
    s1.add_track(
        "lead",
        clips=[
            PatternClip(
                pattern=Pattern(
                    notes=[NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0)]
                ),
                start_beat=4.0,
                length_beats=8.0,
            )
        ],
    )
    rep1 = s1.validate()
    assert not rep1.ok
    assert any(e.code == "missing_pattern_instrument" for e in rep1.errors)

    # Case 2: PatternClip lies wholly inside muted section [0, 8)
    s2 = Session(bpm=120.0, bars=4)
    s2.playlist.add_section("A", 0.0, 8.0, mute=True)
    s2.playlist.add_section("B", 8.0, 8.0, mute=False)
    s2.add_track(
        "lead",
        clips=[
            PatternClip(
                pattern=Pattern(
                    notes=[NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0)]
                ),
                start_beat=2.0,
                length_beats=4.0,
            )
        ],
    )
    rep2 = s2.validate()
    assert rep2.ok


def test_note_gate_and_automation_clips_respect_muted_intervals(tmp_path: Path) -> None:
    """Requirement 5: _track_note_gate, universal modulation AutomationClips, and legacy AutomationClips."""
    session = Session(bpm=120.0, bars=6)
    session.playlist.add_section("A", 0.0, 8.0, mute=False)
    session.playlist.add_section("B", 8.0, 8.0, mute=True)
    session.playlist.add_section("C", 16.0, 8.0, mute=False)

    tl = session.timeline
    total = tl.beats_to_samples(24.0)

    # Note gate from spanning PatternClip
    gate_pat = Pattern(
        notes=[
            NoteEvent(pitch=60, start_beat=6.0, duration_beats=4.0),  # truncated at 8.0
            NoteEvent(pitch=60, start_beat=10.0, duration_beats=2.0),  # dropped
            NoteEvent(pitch=60, start_beat=18.0, duration_beats=2.0),  # kept
        ]
    )
    session.add_track(
        "keys",
        instrument=_DryToneInstrument(),
        clips=[PatternClip(pattern=gate_pat, start_beat=0.0, length_beats=24.0)],
    )
    gate = session._track_note_gate("keys", tl, total)
    assert gate is not None
    assert (
        float(np.max(gate[tl.beats_to_samples(6.5) : tl.beats_to_samples(7.5)])) > 0.5
    )
    assert (
        float(np.max(gate[tl.beats_to_samples(8.0) : tl.beats_to_samples(16.0)])) == 0.0
    )
    assert (
        float(np.max(gate[tl.beats_to_samples(18.5) : tl.beats_to_samples(19.5)])) > 0.5
    )

    # Universal AutomationClip starting in muted section or spanning muted section
    auto_clip = AutomationClip(
        lane=AutomationLane(
            points=[AutomationPoint(0.0, -12.0), AutomationPoint(24.0, -12.0)]
        ),
        target="tone.fader_db",
        start_beat=0.0,
        length_beats=24.0,
    )
    session.add_track(
        "tone",
        audio=_dc_buf(12.0, amp=0.5),
        clips=[auto_clip],
    )
    # Also test legacy volume AutomationClip spanning muted section
    legacy_auto = AutomationClip(
        lane=AutomationLane(
            points=[AutomationPoint(0.0, -12.0), AutomationPoint(24.0, -12.0)]
        ),
        target="volume",
        start_beat=0.0,
        length_beats=24.0,
    )
    session.add_track(
        "legacy_tone",
        audio=_dc_buf(12.0, amp=0.5),
        clips=[legacy_auto],
    )
    # Also attach ADSRModulator triggered by keys to verify note gate integration
    session.add_modulation(
        "tone.pan",
        ADSRModulator(attack=0.01, decay=0.05, sustain=1.0, release=0.05),
        trigger="keys",
    )

    bundle = session.render(
        tmp_path / "auto", bypass_mastering=True, mix_subtype="FLOAT"
    )
    # Inside muted section B [8, 16), neither the universal nor legacy AutomationClip attenuates the track audio
    for name in ("tone", "legacy_tone"):
        stem = bundle.stems[name]
        # In A and C, -12 dB (~0.251x) attenuates 0.5 -> ~0.125
        a_peak = _peak(_slice_beats(stem, tl, 2.0, 6.0))
        b_peak = _peak(_slice_beats(stem, tl, 10.0, 14.0))
        c_peak = _peak(_slice_beats(stem, tl, 18.0, 22.0))
        assert a_peak < 0.20, f"{name} in A should be attenuated, got {a_peak}"
        assert b_peak > 0.45, (
            f"{name} in muted B should NOT be attenuated, got {b_peak}"
        )
        assert c_peak < 0.20, f"{name} in C should be attenuated, got {c_peak}"


def test_remove_section_prunes_key_map_markers() -> None:
    """Acceptance criterion 5: Playlist.remove_section(..., remove_clips=True) prunes key_map.markers in [lo, hi)."""
    pl = Playlist()
    pl.add_section("A", 0.0, 8.0)
    pl.add_section("B", 8.0, 8.0)
    pl.add_section("C", 16.0, 8.0)
    pl.add_clip("lead", AudioClip(source=_sine_buf(220.0, 0.5), start_beat=0.0))
    pl.add_clip("lead", AudioClip(source=_sine_buf(220.0, 0.5), start_beat=8.0))
    pl.add_clip("lead", AudioClip(source=_sine_buf(220.0, 0.5), start_beat=16.0))
    pl.add_chord(0.0, "C", 8.0)
    pl.add_chord(8.0, "D", 8.0)
    pl.add_chord(16.0, "E", 8.0)
    pl.add_key_marker(0.0, "C", "major", label="intro")
    pl.add_key_marker(8.0, "D", "major", label="mod_b")
    pl.add_key_marker(12.0, "A", "minor", label="mid_b")
    pl.add_key_marker(16.0, "E", "major", label="sec_c")

    pl.remove_section("B", remove_clips=True)

    assert "B" not in pl.sections
    assert [c.start_beat for c in pl.clips_for("lead")] == [0.0, 16.0]
    assert [b.start_beat for b in pl.chord_lane.blocks] == [0.0, 16.0]
    assert [(m.start_beat, m.tonic) for m in pl.key_map.markers] == [
        (0.0, "C"),
        (16.0, "E"),
    ]
