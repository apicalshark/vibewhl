"""Tests for fluent MidiFXChain, MidiFXStage, and PatternClip/Track pipeline integration."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

import vibewhl
from vibewhl import (
    SAMPLE_RATE,
    AudioBuffer,
    CCEvent,
    Key,
    NoteEvent,
    Pattern,
    PatternClip,
    PitchBendEvent,
    Session,
    Synth,
    Timeline,
)
from vibewhl.core.midi_fx import MidiFXChain, MidiFXStage
from vibewhl.core.playlist import expand_pattern_clip
from vibewhl.core.workflow import chop_notes, flam_notes
from vibewhl.instruments import studio as studio_mod


class _RecordingInstrument:
    """Deterministic stub instrument that records exact received MIDI streams and emits audio."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def render(
        self,
        notes: list[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: float | None = None,
        cc_events: list[CCEvent] | None = None,
        pitch_bends: list[PitchBendEvent] | None = None,
    ) -> AudioBuffer:
        self.calls.append(
            {
                "notes": [n.model_copy(deep=True) for n in notes],
                "cc_events": [c.model_copy(deep=True) for c in (cc_events or [])],
                "pitch_bends": [b.model_copy(deep=True) for b in (pitch_bends or [])],
            }
        )
        tl = timeline or Timeline()
        beats = float(duration_beats if duration_beats is not None else 4.0)
        n_samples = max(1, tl.beats_to_samples(beats))
        buf = np.zeros((2, n_samples), dtype=np.float32)
        t = np.arange(n_samples, dtype=np.float32) / float(SAMPLE_RATE)
        for n in notes:
            start = tl.beats_to_samples(float(n.start_beat))
            end = min(
                n_samples, tl.beats_to_samples(float(n.start_beat + n.duration_beats))
            )
            if end <= start or start >= n_samples:
                continue
            freq = 440.0 * (2.0 ** ((float(n.pitch) - 69.0) / 12.0))
            amp = (float(n.velocity) / 127.0) * 0.25
            wave = (amp * np.sin(2.0 * np.pi * freq * t[start:end])).astype(np.float32)
            buf[0, start:end] += wave
            buf[1, start:end] += wave
        return AudioBuffer(buf)


def test_public_exports_and_studio_deduplication() -> None:
    assert hasattr(vibewhl.core, "MidiFXChain")
    with pytest.warns(DeprecationWarning, match=r"vibewhl\.core"):
        assert hasattr(vibewhl.fx, "MidiFXChain")
    with pytest.warns(DeprecationWarning, match=r"vibewhl\.core"):
        assert hasattr(vibewhl, "MidiFXChain")
    with pytest.warns(DeprecationWarning, match=r"vibewhl\.core"):
        assert hasattr(vibewhl, "MidiFXStage")
    assert not hasattr(studio_mod, "_humanize_notes")


def test_builtin_arpeggiator_modes_and_octaves() -> None:
    chord = [
        NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=100),
        NoteEvent(pitch=64, start_beat=0.0, duration_beats=1.0, velocity=95),
        NoteEvent(pitch=67, start_beat=0.0, duration_beats=1.0, velocity=90),
    ]
    up = (
        MidiFXChain()
        .arpeggiator(rate_beats=0.25, mode="up", octaves=1)
        .process_notes(chord)
    )
    assert [n.pitch for n in up] == [60, 64, 67, 60]
    assert [n.start_beat for n in up] == pytest.approx([0.0, 0.25, 0.5, 0.75])

    down = (
        MidiFXChain().arp(rate_beats=0.25, mode="down", octaves=1).process_notes(chord)
    )
    assert [n.pitch for n in down] == [67, 64, 60, 67]

    up_down = (
        MidiFXChain()
        .arpeggiator(rate_beats=0.25, mode="up_down", octaves=1)
        .process_notes(chord)
    )
    assert [n.pitch for n in up_down] == [60, 64, 67, 64]

    two_oct = (
        MidiFXChain()
        .arpeggiator(rate_beats=0.125, mode="up", octaves=2)
        .process_notes(chord)
    )
    assert [n.pitch for n in two_oct[:6]] == [60, 64, 67, 72, 76, 79]

    rand_a = (
        MidiFXChain(seed=99)
        .arpeggiator(rate_beats=0.25, mode="random")
        .process_notes(chord)
    )
    rand_b = (
        MidiFXChain(seed=99)
        .arpeggiator(rate_beats=0.25, mode="random")
        .process_notes(chord)
    )
    assert rand_a == rand_b


def test_builtin_chord_generator_scale_velocity_length_probability_chop_flam_humanize() -> (
    None
):
    base = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=100)]

    # Chord generator by quality & pitch clamping near 127
    chords = (
        MidiFXChain()
        .chord_generator(quality="min7", velocity_scale=0.8)
        .process_notes(base)
    )
    assert [n.pitch for n in chords] == [60, 63, 67, 70]
    assert chords[0].velocity == 100
    assert all(n.velocity == 80 for n in chords[1:])

    high = [NoteEvent(pitch=125, start_beat=0.0, duration_beats=1.0, velocity=120)]
    clamped_chords = (
        MidiFXChain().chord_generator(intervals=(0, 4, 7)).process_notes(high)
    )
    assert all(0 <= n.pitch <= 127 for n in clamped_chords)
    assert clamped_chords[-1].pitch == 127

    # Scale quantizer
    chromatic = [
        NoteEvent(
            pitch=61, start_beat=0.0, duration_beats=0.5, velocity=90
        ),  # C# -> C (nearest/down) or D (up)
        NoteEvent(
            pitch=66, start_beat=0.5, duration_beats=0.5, velocity=90
        ),  # F# -> F (nearest/down) or G (up)
    ]
    q_nearest = (
        MidiFXChain()
        .scale_quantizer(key="C", mode="major", direction="nearest")
        .process_notes(chromatic)
    )
    assert [n.pitch for n in q_nearest] == [60, 65]
    q_up = (
        MidiFXChain()
        .scale_quantizer(key=Key("C", "major"), direction="up")
        .process_notes(chromatic)
    )
    assert [n.pitch for n in q_up] == [62, 67]

    # Velocity processor clamping 1..127
    v_low = MidiFXChain().velocity_processor(scale=0.0, offset=-50).process_notes(base)
    assert v_low[0].velocity == 1
    v_high = MidiFXChain().velocity_processor(scale=2.0, offset=50).process_notes(base)
    assert v_high[0].velocity == 127
    v_fixed = MidiFXChain().velocity_processor(fixed=64).process_notes(base)
    assert v_fixed[0].velocity == 64

    # Note length scaling & safe dropping of zero/negative durations
    scaled = MidiFXChain().note_length(scale=0.5, add_beats=0.1).process_notes(base)
    assert scaled[0].duration_beats == pytest.approx(0.6)
    dropped = MidiFXChain().note_length(add_beats=-2.0).process_notes(base)
    assert dropped == []
    dropped_zero = MidiFXChain().note_length(fixed_beats=0.0).process_notes(base)
    assert dropped_zero == []

    # Random probability determinism and 0/1 bounds
    many = [
        NoteEvent(
            pitch=60 + (i % 12), start_beat=i * 0.25, duration_beats=0.2, velocity=100
        )
        for i in range(16)
    ]
    assert (
        MidiFXChain().random_probability(probability=0.0, seed=1).process_notes(many)
        == []
    )
    p1 = (
        MidiFXChain()
        .random_probability(
            probability=0.5, velocity_jitter=10, pitch_offsets=(0, 12), seed=123
        )
        .process_notes(many)
    )
    p2 = (
        MidiFXChain()
        .random_probability(
            probability=0.5, velocity_jitter=10, pitch_offsets=(0, 12), seed=123
        )
        .process_notes(many)
    )
    assert p1 == p2
    assert 0 < len(p1) < len(many)
    assert all(0 <= n.pitch <= 127 and 1 <= n.velocity <= 127 for n in p1)

    # Reuse of workflow chop_notes / flam_notes / humanize_notes
    assert MidiFXChain().note_chop(step_beats=0.25, gate=0.8).process_notes(
        base
    ) == chop_notes(base, step_beats=0.25, gate=0.8)
    assert MidiFXChain().note_flam(
        offset_beats=0.05, grace_velocity_scale=0.6
    ).process_notes(base) == flam_notes(
        base, offset_beats=0.05, grace_velocity_scale=0.6
    )
    assert (
        MidiFXChain()
        .humanizer(timing_beats=0.01, velocity_range=6, seed=7)
        .process_notes(base)
        == Pattern(notes=base)
        .humanize(timing_beats=0.01, velocity_range=6, seed=7)
        .notes
    )


def test_stage_bypass_reorder_param_tweak_and_inspect() -> None:
    root = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=100)]
    chain = (
        MidiFXChain(seed=5)
        .chord_generator(intervals=(0, 4, 7), name="triad")
        .arpeggiator(rate_beats=0.25, mode="up", name="arp")
        .velocity_processor(offset=10, name="vel")
    )

    info = chain.inspect()
    assert [s["name"] for s in info] == ["triad", "arp", "vel"]
    assert info[1]["params"]["rate_beats"] == 0.25
    assert info[0]["enabled"] is True

    # Bypassing velocity stage passes events through unchanged
    full = chain.process_notes(root)
    assert all(n.velocity == 110 for n in full)
    chain.set_enabled("vel", False)
    bypassed = chain.process_notes(root)
    assert all(n.velocity == 100 for n in bypassed)
    assert [n.pitch for n in bypassed] == [n.pitch for n in full]

    # Live parameter tweak without rebuilding chain
    chain.set_stage_param("arp", "rate_beats", 0.5)
    assert chain.get_stage("arp").get_param("rate_beats") == 0.5
    slower = chain.process_notes(root)
    assert len(slower) == 2

    # Reordering chord_generator after arpeggiator changes musical result
    chain.set_stage_param("arp", "rate_beats", 0.5)
    chain.move_stage("triad", 1)
    assert [s.name for s in chain.stages] == ["arp", "triad", "vel"]
    reordered = chain.process_notes(root)
    # Arp splits single C4 into 2 notes (0.0 and 0.5), then triad stacks 3 notes on each = 6 notes
    assert len(reordered) == 6


def test_cc_and_pitch_bend_preserved_through_all_builtin_stages() -> None:
    notes = [
        NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=100),
        NoteEvent(pitch=63, start_beat=0.0, duration_beats=1.0, velocity=95),
    ]
    cc = [
        CCEvent(controller=64, value=127, beat=0.0),
        CCEvent(controller=11, value=90, beat=0.5),
    ]
    bends = [PitchBendEvent(semitones=1.5, beat=0.25)]

    chain = (
        MidiFXChain(seed=17)
        .chord_generator(intervals=(0, 7))
        .arpeggiator(rate_beats=0.25)
        .scale_quantizer(key="C", mode="major")
        .velocity_processor(scale=0.9, offset=5)
        .note_length(scale=0.9)
        .random_probability(probability=1.0, velocity_jitter=3)
        .humanizer(timing_beats=0.005, velocity_range=2)
        .note_chop(step_beats=0.25)
        .note_flam(offset_beats=0.02)
    )
    out_notes, out_cc, out_bends = chain.process(notes, cc, bends)
    assert len(out_notes) > 0
    assert out_cc == cc
    assert out_bends == bends
    # Copies must be independent (not aliased)
    assert out_cc[0] is not cc[0]
    assert out_bends[0] is not bends[0]


def test_custom_stage_callable_sanitization_and_non_mutation() -> None:
    original = [NoteEvent(pitch=60, start_beat=0.5, duration_beats=0.5, velocity=80)]
    snapshot = [n.model_copy(deep=True) for n in original]
    cc = [CCEvent(controller=1, value=64, beat=0.25)]
    bends = [PitchBendEvent(semitones=-1.0, beat=0.5)]

    def unruly_custom(notes: list[NoteEvent]) -> list[NoteEvent]:
        # Deliberately attempt in-place mutation and return out-of-range + zero-duration notes.
        notes[0].pitch = 200
        return [
            notes[0].model_copy(
                update={"pitch": 150, "velocity": 0, "duration_beats": 0.5}
            ),
            notes[0].model_copy(
                update={"pitch": -10, "velocity": 200, "duration_beats": 0.25}
            ),
            notes[0].model_copy(
                update={"pitch": 64, "velocity": 90, "duration_beats": 0.0}
            ),
            notes[0].model_copy(
                update={"pitch": 65, "velocity": 90, "duration_beats": -0.5}
            ),
        ]

    chain = MidiFXChain().add_stage(unruly_custom, name="custom")
    out_notes, out_cc, out_bends = chain.process(original, cc, bends)

    # Original NoteEvent must never be mutated
    assert original == snapshot
    # CC and pitch bends preserved
    assert out_cc == cc
    assert out_bends == bends
    # Zero/negative duration dropped, pitches clamped 0..127, velocities clamped 1..127
    assert len(out_notes) == 2
    assert [(n.pitch, n.velocity) for n in out_notes] == [(0, 127), (127, 1)]


def test_session_clip_then_track_ordering_non_destructive_and_deterministic(
    tmp_path: Path,
) -> None:
    shared_pattern = Pattern(
        notes=[NoteEvent(pitch=60, start_beat=0.0, duration_beats=2.0, velocity=80)],
        cc_events=[CCEvent(controller=11, value=100, beat=0.0)],
        pitch_bends=[PitchBendEvent(semitones=0.5, beat=1.0)],
        name="shared_motif",
    )
    pattern_before = [n.model_copy(deep=True) for n in shared_pattern.notes]

    # Clip 1 has a chord generator + velocity boost; Clip 2 reuses shared_pattern untouched
    clip_fx = (
        MidiFXChain(seed=11)
        .chord_generator(intervals=(0, 4, 7))
        .velocity_processor(offset=20)
    )
    track_fx = (
        MidiFXChain(seed=22)
        .arpeggiator(rate_beats=0.5, mode="up")
        .scale_quantizer(key="C", mode="major")
        .humanizer(timing_beats=0.01, velocity_range=4)
    )

    # Non-commutative order verification: clip sets pitch +1 (60 -> 61 = C#),
    # track quantizes up to C major (61 -> 62 = D). Reverse order would yield 61.
    order_inst = _RecordingInstrument()
    order_session = Session(bpm=120.0, bars=2.0)
    clip_order_fx = MidiFXChain().add_stage(
        lambda ns: [n.model_copy(update={"pitch": n.pitch + 1}) for n in ns],
        name="clip_semi",
    )
    track_order_fx = (
        MidiFXChain()
        .scale_quantizer(key="C", mode="major", direction="up")
        .velocity_processor(offset=5)
    )
    order_session.add_track(
        "order",
        instrument=order_inst,
        midi_fx=track_order_fx,
        clips=[
            PatternClip(pattern=shared_pattern, start_beat=0.0, midi_fx=clip_order_fx),
            PatternClip(pattern=shared_pattern, start_beat=4.0),  # no clip midi_fx
        ],
    )
    order_session.render(tmp_path / "order_run")
    assert len(order_inst.calls) == 1
    received = order_inst.calls[0]["notes"]
    # Clip 1: 60 -> +1 (clip) -> 61 -> quantize up to C major (track) = 62
    # Clip 2: 60 -> (no clip fx) -> quantize up to C major (track) = 60
    assert [n.pitch for n in received] == [62, 60]
    assert [n.velocity for n in received] == [85, 85]
    # CC and pitch bends preserved through both clip and track chains
    assert len(order_inst.calls[0]["cc_events"]) == 2
    assert len(order_inst.calls[0]["pitch_bends"]) == 2

    # Pattern must remain bit-for-bit identical after render
    assert shared_pattern.notes == pattern_before

    # Determinism check across repeated Session.render() calls with real Synth
    def _build_session() -> Session:
        s = Session(bpm=120.0, bars=1.0)
        s.add_track(
            "lead",
            instrument=Synth("pluck"),
            midi_fx=track_fx,
            clips=[
                PatternClip(pattern=shared_pattern, start_beat=0.0, midi_fx=clip_fx)
            ],
        )
        return s

    s1 = _build_session()
    s2 = _build_session()
    inspected = s1.inspect()
    assert inspected["tracks"]["lead"]["midi_fx_stages"] == [
        "arpeggiator",
        "scale_quantizer",
        "humanizer",
    ]
    assert inspected["tracks"]["lead"]["clips"][0]["midi_fx_stages"] == [
        "chord_generator",
        "velocity_processor",
    ]

    b1 = s1.render(tmp_path / "det_1", target_lufs=-14.0)
    b2 = s2.render(tmp_path / "det_2", target_lufs=-14.0)

    assert b1.mix.data.dtype == np.float32
    assert b1.mix.data.shape[0] == 2
    assert b1.mix.sample_rate == SAMPLE_RATE
    assert np.array_equal(b1.mix.data, b2.mix.data)
    assert np.array_equal(b1.stems["lead"].data, b2.stems["lead"].data)
    assert shared_pattern.notes == pattern_before


def test_backward_compatibility_without_midi_fx_and_empty_post_fx(
    tmp_path: Path,
) -> None:
    pat = Pattern(
        notes=[NoteEvent(pitch=64, start_beat=0.0, duration_beats=1.0, velocity=90)]
    )
    # Omitting midi_fx on PatternClip and Track works identically
    n_expanded, cc, bends = expand_pattern_clip(
        PatternClip(pattern=pat, start_beat=0.0)
    )
    assert len(n_expanded) == 1
    assert n_expanded[0].pitch == 64
    assert cc == [] and bends == []

    # Track MIDI FX that drops all notes renders silence without crashing
    inst = _RecordingInstrument()
    s = Session(bpm=120.0, bars=1.0)
    s.add_track(
        "muted_by_fx",
        instrument=inst,
        pattern=pat,
        midi_fx=MidiFXChain().random_probability(probability=0.0, seed=1),
    )
    bundle = s.render(tmp_path / "empty_fx")
    assert inst.calls == []
    assert bundle.stems["muted_by_fx"].data.shape[0] == 2
    assert float(np.max(np.abs(bundle.stems["muted_by_fx"].data))) == 0.0


def test_midi_fx_stage_direct_and_error_handling() -> None:
    stage = MidiFXStage(processor=lambda ns: ns, name="noop", enabled=True, seed=7)
    assert stage.inspect()["seed"] == 7
    with pytest.raises(KeyError):
        stage.get_param("missing")

    chain = MidiFXChain().chord_generator(intervals=(0, 7))
    with pytest.raises(KeyError):
        chain.get_stage("nonexistent")
    with pytest.raises(TypeError):
        chain.add_stage("not_callable")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        MidiFXChain().scale_quantizer(key="C", mode="major", direction="sideways")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        MidiFXChain().chord_generator(quality="not_a_real_chord")
