"""Unit tests for audio-to-tempo-map beat mapping (Task 6)."""

from __future__ import annotations

import numpy as np
import pytest

from vibewhl.assembly.session import Session
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.errors import ParameterValidationError
from vibewhl.core.musical_analysis import TempoResult
from vibewhl.core.playlist import AudioClip
from vibewhl.core.timeline import Timeline


def _click_track(bpm: float, num_beats: int = 12) -> AudioBuffer:
    sec_per_beat = 60.0 / bpm
    total_sec = (num_beats + 1) * sec_per_beat
    n = round(total_sec * SAMPLE_RATE)
    data = np.zeros((2, n), dtype=np.float32)
    click_len = int(0.015 * SAMPLE_RATE)
    t = np.arange(click_len, dtype=np.float32) / float(SAMPLE_RATE)
    click = (0.8 * np.sin(2.0 * np.pi * 1000.0 * t) * np.exp(-t * 180.0)).astype(
        np.float32
    )
    for b in range(num_beats):
        s0 = round(b * sec_per_beat * SAMPLE_RATE)
        s1 = min(n, s0 + click_len)
        data[:, s0:s1] += click[: s1 - s0]
    return AudioBuffer(data)


def test_tempo_result_to_tempo_points_step_ramp_and_validation() -> None:
    # 4 beats at 120 BPM (0.5s each) then 4 beats at 150 BPM (0.4s each)
    beats = [0.0, 0.5, 1.0, 1.5, 2.0, 2.4, 2.8, 3.2, 3.6]
    res = TempoResult(
        bpm=133.3,
        beat_times=beats,
        beat_frames=[int(t * 100) for t in beats],
        confidence=0.9,
        duration_analyzed_sec=4.0,
    )

    step_pts = res.to_tempo_points(mode="step")
    tl_step = Timeline.from_beat_times(beats, mode="step")
    # Every beat timestamp matches exact seconds on the resulting Timeline
    for i, t_sec in enumerate(beats):
        assert tl_step.beats_to_seconds(float(i)) == pytest.approx(t_sec, abs=1e-4)
    # Zero-length step pair emitted at beat 4 transition (120 -> 150)
    assert any(
        b == pytest.approx(4.0) and bpm == pytest.approx(120.0) for b, bpm in step_pts
    )
    assert any(
        b == pytest.approx(4.0) and bpm == pytest.approx(150.0) for b, bpm in step_pts
    )

    # Ramp mode + beats_per_segment
    ramp_pts = res.to_tempo_points(mode="ramp", beats_per_segment=2)
    assert ramp_pts[0] == (0.0, pytest.approx(120.0))
    assert ramp_pts[-1][0] == pytest.approx(8.0)

    # Leading silence with start_beat > 0
    beats_lead = [1.0, 1.5, 2.0]  # 1.0s silence before beat 2 => 120 BPM leading
    tl_lead = Timeline.from_beat_times(beats_lead, mode="step", start_beat=2.0)
    assert tl_lead.beats_to_seconds(2.0) == pytest.approx(1.0, abs=1e-4)
    assert tl_lead.beats_to_seconds(4.0) == pytest.approx(2.0, abs=1e-4)

    # Validation errors
    with pytest.raises(ParameterValidationError):
        Timeline.from_beat_times([0.5])
    with pytest.raises(ParameterValidationError):
        Timeline.from_beat_times([0.0, 0.5, 0.5])
    with pytest.raises(ParameterValidationError):
        Timeline.from_beat_times([0.0, float("nan")])
    with pytest.raises(ParameterValidationError):
        res.to_tempo_points(mode="invalid")  # type: ignore[arg-type]


def test_timeline_from_audio_and_session_adapt_tempo_from_audio() -> None:
    click = _click_track(120.0, num_beats=12)
    tl = Timeline.from_audio(click, mode="step", beats_per_segment=2)
    assert 60.0 <= tl.bpm <= 240.0
    assert len(tl.tempo_points) >= 1

    s = Session(bpm=90.0, bars=1)
    adapted = s.adapt_tempo_from_audio(
        click,
        mode="step",
        beats_per_segment=2,
        update_bars=True,
        add_track="guide",
    )
    assert adapted.initial_bpm == pytest.approx(s.bpm)
    assert adapted.tempo_points == s.tempo_points
    assert adapted.track_name == "guide"
    assert s.bars >= 2
    assert "guide" in s.tracks
    clips = s.playlist.clips_for("guide")
    assert len(clips) == 1 and isinstance(clips[0], AudioClip)
    assert clips[0].tempo_sync is False and clips[0].follow_tempo is False
