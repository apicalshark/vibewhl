"""Unit tests for wiring MeterMap and TuningProtocol through Session and Timeline."""

from __future__ import annotations

import numpy as np
import pytest

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.meter import MeterChange, MeterMap
from vibewhl.core.pattern import Pattern
from vibewhl.core.playlist import PatternClip
from vibewhl.core.session import Session
from vibewhl.core.timeline import NoteEvent, Timeline
from vibewhl.theory.groove import GrooveTemplate
from vibewhl.theory.tuning import TuningSystem


class _RecordingInstrument:
    """Minimal deterministic instrument stub that records received notes and timing."""

    def __init__(self) -> None:
        self.calls: list[tuple[list[NoteEvent], Timeline, float]] = []

    def render(
        self,
        notes: list[NoteEvent],
        *,
        timeline: Timeline,
        duration_beats: float,
    ) -> AudioBuffer:
        self.calls.append((list(notes), timeline, float(duration_beats)))
        n = max(1, timeline.beats_to_samples(duration_beats))
        return AudioBuffer(np.zeros((2, n), dtype=np.float32))


class _UnnamedCustomTuning:
    """Custom TuningProtocol implementation without a `.name` attribute."""

    def note_to_hz(self, midi_note: int, fine_pitch_cents: float = 0.0) -> float:
        return 432.0 * (2.0 ** ((midi_note - 69.0 + fine_pitch_cents / 100.0) / 12.0))


def test_timeline_bars_to_beats_uniform_and_piecewise() -> None:
    tl_uniform = Timeline(bpm=120.0, beats_per_bar=4)
    assert tl_uniform.bars_to_beats(0) == pytest.approx(0.0)
    assert tl_uniform.bars_to_beats(3) == pytest.approx(12.0)
    assert tl_uniform.bars_to_beats(2.5) == pytest.approx(10.0)
    assert tl_uniform._bars_to_beats(2.5) == pytest.approx(10.0)

    mmap_mixed = MeterMap(
        changes=[
            MeterChange(bar=0, numerator=4, denominator=4),
            MeterChange(bar=2, numerator=7, denominator=8, accent_grouping=(2, 2, 3)),
            MeterChange(bar=4, numerator=3, denominator=4),
        ]
    )
    tl_mixed = Timeline(bpm=120.0, meter_map=mmap_mixed)
    # Bar 0..2: 2 * 4.0 = 8.0
    assert tl_mixed.bars_to_beats(2) == pytest.approx(8.0)
    # Fractional bar 2.5 lies inside bar 2 (7/8 -> 3.5 beats/bar): 8.0 + 0.5 * 3.5 = 9.75
    assert tl_mixed.bars_to_beats(2.5) == pytest.approx(9.75)
    # Bar 0..4: 8.0 + 2 * 3.5 = 15.0
    assert tl_mixed.bars_to_beats(4) == pytest.approx(15.0)
    # Fractional bar 4.5 lies inside bar 4 (3/4 -> 3.0 beats/bar): 15.0 + 0.5 * 3.0 = 16.5
    assert tl_mixed.bars_to_beats(4.5) == pytest.approx(16.5)
    # Bar 0..6: 15.0 + 2 * 3.0 = 21.0
    assert tl_mixed.bars_to_beats(6) == pytest.approx(21.0)
    assert tl_mixed._bars_to_beats(6) == pytest.approx(21.0)

    with pytest.raises(ValueError, match="bars must be >= 0"):
        tl_mixed.bars_to_beats(-0.5)


@pytest.mark.parametrize(
    ("meter_map", "bars", "expected_beats"),
    [
        (None, 4.0, 16.0),
        (MeterMap.uniform(4, 4), 4.0, 16.0),
        (MeterMap.uniform(7, 8, accent_grouping=(2, 2, 3)), 4.0, 14.0),
        (MeterMap.uniform(6, 8), 4.0, 12.0),
        (
            MeterMap(
                changes=[
                    (0, 4, 4),
                    (2, 7, 8, (2, 2, 3)),
                    (4, 3, 4),
                ]
            ),
            6.0,
            21.0,
        ),
        (
            MeterMap(
                changes=[
                    (0, 4, 4),
                    (2, 7, 8, (2, 2, 3)),
                    (4, 3, 4),
                ]
            ),
            2.5,
            9.75,
        ),
    ],
)
def test_session_total_samples_and_timeline_meter_map(
    meter_map: MeterMap | None, bars: float, expected_beats: float
) -> None:
    # At 120 BPM, 1 beat = 0.5 seconds = 24000 samples.
    sess = Session(bpm=120.0, bars=bars, meter_map=meter_map)
    assert sess.timeline.meter_map == meter_map
    assert sess.timeline.bars_to_beats(sess.bars) == pytest.approx(expected_beats)
    expected_samples = round(expected_beats * 0.5 * SAMPLE_RATE)
    assert sess.total_samples == expected_samples


def test_assemble_track_source_cutoff_beats_respects_meter_map() -> None:
    # 4 bars of 7/8 = 14.0 beats (shorter than 4 * 4 = 16.0 beats)
    mmap_78 = MeterMap.uniform(7, 8, accent_grouping=(2, 2, 3))
    sess = Session(bpm=120.0, bars=4.0, meter_map=mmap_78)
    inst = _RecordingInstrument()
    pat = Pattern(
        notes=[
            NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=100),
            NoteEvent(pitch=62, start_beat=13.5, duration_beats=0.5, velocity=100),
            NoteEvent(pitch=64, start_beat=14.0, duration_beats=0.5, velocity=100),
            NoteEvent(pitch=65, start_beat=15.0, duration_beats=0.5, velocity=100),
        ],
        length_beats=16.0,
    )
    track = sess.add_track(
        "lead",
        instrument=inst,
        clips=[PatternClip(pattern=pat, start_beat=0.0)],
    )
    buf = sess._assemble_track_source(track, sess.timeline, sess.total_samples)
    assert buf.num_samples == sess.total_samples
    assert len(inst.calls) == 1
    rendered_notes, tl, duration_beats = inst.calls[0]
    assert tl.meter_map == mmap_78
    assert duration_beats == pytest.approx(14.0)
    assert [n.pitch for n in rendered_notes] == [60, 62]

    # Mixed meter 4/4 (2 bars = 8) + 7/8 (2 bars = 7) + 3/4 (2 bars = 6) = 21.0 beats
    mmap_mixed = MeterMap(changes=[(0, 4, 4), (2, 7, 8), (4, 3, 4)])
    sess_mixed = Session(bpm=120.0, bars=6.0, meter_map=mmap_mixed)
    inst_mixed = _RecordingInstrument()
    pat_mixed = Pattern(
        notes=[
            NoteEvent(pitch=60, start_beat=20.5, duration_beats=0.5, velocity=100),
            NoteEvent(pitch=62, start_beat=21.0, duration_beats=0.5, velocity=100),
        ],
        length_beats=24.0,
    )
    track_mixed = sess_mixed.add_track(
        "mixed",
        instrument=inst_mixed,
        clips=[PatternClip(pattern=pat_mixed, start_beat=0.0)],
    )
    sess_mixed._assemble_track_source(
        track_mixed, sess_mixed.timeline, sess_mixed.total_samples
    )
    rendered_mixed, _, dur_mixed = inst_mixed.calls[0]
    assert dur_mixed == pytest.approx(21.0)
    assert [n.pitch for n in rendered_mixed] == [60]


def test_assemble_track_source_passes_meter_map_to_groove_expansion() -> None:
    mmap_78 = MeterMap.uniform(7, 8, accent_grouping=(2, 2, 3))
    sess = Session(bpm=120.0, bars=1.0, meter_map=mmap_78)
    inst = _RecordingInstrument()
    groove = GrooveTemplate(
        name="aksak_78",
        timing_jitter_beats=0.0,
        velocity_jitter=0,
        downbeat_accent=1.20,
        backbeat_accent=1.10,
        offbeat_soften=0.80,
    )
    pat = Pattern(
        notes=[
            NoteEvent(pitch=60, start_beat=i * 0.5, duration_beats=0.5, velocity=100)
            for i in range(7)
        ],
        length_beats=3.5,
    )
    track = sess.add_track(
        "perc",
        instrument=inst,
        clips=[PatternClip(pattern=pat, start_beat=0.0, groove=groove, seed=1)],
    )
    sess._assemble_track_source(track, sess.timeline, sess.total_samples)
    rendered_notes, _, _ = inst.calls[0]
    vels = [n.velocity for n in rendered_notes]
    # In 7/8 with (2, 2, 3): pulse 0 = downbeat (120), pulses 2 & 4 = group_accent (110), others = beat (100)
    assert vels == [120, 100, 110, 100, 110, 100, 100]


def test_inspect_and_inspect_text_default_4_4_preserved() -> None:
    sess = Session(bpm=120.0, bars=4.0, title="default_check")
    info = sess.inspect()
    assert info["beats_per_bar"] == 4
    assert info["timeline"]["beats_per_bar"] == 4
    assert info["meter_map"] == {"beats_per_bar": 4, "changes": []}
    assert info["tuning_system"] == {"name": "12-TET", "status": "default"}

    text = sess.inspect_text()
    assert "(4/4, 8.00s)" in text
    assert "Tuning:" not in text


def test_inspect_and_inspect_text_odd_compound_and_mixed_meters() -> None:
    # 7/8 with default beats_per_bar=4: meter_map must win over default beats_per_bar
    mmap_78 = MeterMap.uniform(7, 8, accent_grouping=(2, 2, 3))
    sess_78 = Session(bpm=120.0, bars=4.0, meter_map=mmap_78, title="seven_eight")
    info_78 = sess_78.inspect()
    assert info_78["beats_per_bar"] == pytest.approx(3.5)
    assert info_78["timeline"]["beats_per_bar"] == pytest.approx(3.5)
    assert info_78["meter_map"] == {
        "beats_per_bar": 3.5,
        "changes": [
            {
                "bar": 0,
                "numerator": 7,
                "denominator": 8,
                "accent_grouping": [2, 2, 3],
            }
        ],
    }
    text_78 = sess_78.inspect_text()
    assert "(7/8, 7.00s)" in text_78
    assert "/4" not in text_78

    # 6/8 compound meter
    mmap_68 = MeterMap.uniform(6, 8)
    sess_68 = Session(bpm=120.0, bars=4.0, meter_map=mmap_68, title="six_eight")
    info_68 = sess_68.inspect()
    assert info_68["beats_per_bar"] == pytest.approx(3.0)
    assert info_68["meter_map"]["changes"][0]["accent_grouping"] == [3, 3]
    text_68 = sess_68.inspect_text()
    assert "(6/8, 6.00s)" in text_68

    # Mixed meters: 4/4 -> 7/8 -> 3/4
    mmap_mixed = MeterMap(
        changes=[
            MeterChange(bar=0, numerator=4, denominator=4),
            MeterChange(bar=2, numerator=7, denominator=8, accent_grouping=(3, 2, 2)),
            MeterChange(bar=4, numerator=3, denominator=4),
        ]
    )
    sess_mixed = Session(bpm=120.0, bars=6.0, meter_map=mmap_mixed, title="mixed")
    info_mixed = sess_mixed.inspect()
    assert info_mixed["beats_per_bar"] == pytest.approx(4.0)
    assert info_mixed["duration_seconds"] == pytest.approx(10.5)
    assert info_mixed["meter_map"]["changes"] == [
        {"bar": 0, "numerator": 4, "denominator": 4, "accent_grouping": [2, 2]},
        {"bar": 2, "numerator": 7, "denominator": 8, "accent_grouping": [3, 2, 2]},
        {"bar": 4, "numerator": 3, "denominator": 4, "accent_grouping": [3]},
    ]
    text_mixed = sess_mixed.inspect_text()
    assert "(4/4 -> 7/8 -> 3/4, 10.50s)" in text_mixed


def test_inspect_and_inspect_text_custom_tuning_system() -> None:
    tuning = TuningSystem(
        name="19-TET",
        cents=tuple(1200.0 * i / 19.0 for i in range(1, 20)),
    )
    sess = Session(bpm=120.0, bars=2.0, tuning_system=tuning, title="microtonal")
    info = sess.inspect()
    assert info["tuning_system"] == {"name": "19-TET", "status": "custom"}
    text = sess.inspect_text()
    assert "Tuning: 19-TET" in text

    # Custom TuningProtocol without `.name` falls back to class name
    unnamed = _UnnamedCustomTuning()
    sess_unnamed = Session(bpm=120.0, bars=2.0, tuning_system=unnamed)
    info_unnamed = sess_unnamed.inspect()
    assert info_unnamed["tuning_system"] == {
        "name": "_UnnamedCustomTuning",
        "status": "custom",
    }
    assert "Tuning: _UnnamedCustomTuning" in sess_unnamed.inspect_text()
