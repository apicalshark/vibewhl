"""Tests for SampleInstrument (AudioFileProcessor), BeatSlicer (SlicerT), and stretch."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.playlist import render_instrument_notes
from vibewhl.core.timeline import (
    CCEvent,
    NoteEvent,
    NoteExpression,
    PitchBendEvent,
    Timeline,
)
from vibewhl.instruments.sampler import (
    BeatSlicer,
    SampleInstrument,
    reverse_buffer,
    time_stretch,
)


def test_sample_instrument_pitched_and_looped_bundled() -> None:
    inst = SampleInstrument(
        "basses/bass_acid01", root_note=48, loop=True, release_s=0.05
    )
    tl = Timeline(bpm=120.0)
    notes = [
        NoteEvent(pitch=48, start_beat=0.0, duration_beats=1.0, velocity=100),
        NoteEvent(pitch=55, start_beat=1.0, duration_beats=1.0, velocity=110),
        NoteEvent(pitch=60, start_beat=2.0, duration_beats=1.0, velocity=105),
    ]
    buf = inst.render(notes, timeline=tl, duration_beats=4.0)
    assert buf.sample_rate == SAMPLE_RATE
    assert buf.num_samples == tl.beats_to_samples(4.0)
    assert buf.peak_dbfs() > -20.0

    # Reverse check
    rev = reverse_buffer(inst.buffer)
    assert np.allclose(rev.data[:, 0], inst.buffer.data[:, -1])


def test_beat_slicer_grid_and_transient_modes() -> None:
    slicer_grid = BeatSlicer("beats/break01", num_slices=8, base_note=48)
    assert len(slicer_grid.slices) == 8

    tl = Timeline(bpm=120.0)
    # Rearrange slices in reverse order
    notes = [
        NoteEvent(
            pitch=48 + (7 - i), start_beat=i * 0.5, duration_beats=0.5, velocity=100
        )
        for i in range(8)
    ]
    chopped = slicer_grid.render(notes, timeline=tl, duration_beats=4.0)
    assert chopped.num_samples == tl.beats_to_samples(4.0)
    assert chopped.peak_dbfs() > -20.0

    # Transient auto-slicing mode
    slicer_auto = BeatSlicer("beats/break01")
    assert len(slicer_auto.slices) >= 2


def test_time_stretch_changes_duration() -> None:
    inst = SampleInstrument("beats/break01")
    stretched = time_stretch(inst.buffer, rate=1.25)
    expected = round(inst.buffer.num_samples / 1.25)
    assert abs(stretched.num_samples - expected) < 2048
    assert stretched.peak_dbfs() > -20.0


def test_sample_instrument_plus_48_semitone_pitch_accuracy() -> None:
    """SampleInstrument renders a +48 semitone shift within 0.01 semitones of target pitch."""
    dur_s = 2.0
    t = np.arange(round(dur_s * SAMPLE_RATE), dtype=np.float64) / SAMPLE_RATE
    # 250 Hz sine shifted +48 semitones (x16) -> 4000 Hz
    sig = (0.7 * np.sin(2.0 * np.pi * 250.0 * t)).astype(np.float32)
    buf_in = AudioBuffer(np.vstack([sig, sig]))

    inst = SampleInstrument(
        buf_in, root_note=60, loop=False, attack_s=0.001, release_s=0.005
    )
    tl = Timeline(bpm=120.0)
    out = inst.render(
        [NoteEvent(pitch=108, start_beat=0.0, duration_beats=0.25, velocity=127)],
        timeline=tl,
        duration_seconds=0.12,
    )
    seg = out.data[0, 500:4596].astype(np.float64)
    win = np.hanning(len(seg))
    spec = np.abs(np.fft.rfft(seg * win))
    k = int(np.argmax(spec))
    # Parabolic interpolation around peak bin for sub-Hz precision
    if 0 < k < len(spec) - 1:
        y0, y1, y2 = (
            np.log(spec[k - 1] + 1e-15),
            np.log(spec[k] + 1e-15),
            np.log(spec[k + 1] + 1e-15),
        )
        delta = 0.5 * (y0 - y2) / (y0 - 2.0 * y1 + y2)
    else:
        delta = 0.0
    measured_hz = (k + delta) * SAMPLE_RATE / len(seg)
    err_semitones = abs(12.0 * math.log2(measured_hz / 4000.0))
    assert err_semitones < 0.01, (
        f"+48st pitch error {err_semitones:.4f} st (measured {measured_hz:.2f} Hz)"
    )


def test_sample_instrument_loop_crossfade_eliminates_ramp_seam_jump() -> None:
    """Looped ramp waveform uses raised-cosine crossfade with zero hard seam jump (vs 1.6000 jump)."""
    ramp = np.linspace(-0.8, 0.8, 2400, dtype=np.float32)
    buf_in = AudioBuffer(np.vstack([ramp, ramp]))
    inst = SampleInstrument(
        buf_in, root_note=60, loop=True, attack_s=0.001, release_s=0.005
    )
    tl = Timeline(bpm=120.0)
    out = inst.render(
        [NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=127)],
        timeline=tl,
        duration_seconds=0.2,
    )
    # Inspect across multiple loop boundaries (past initial attack)
    interior = out.data[0, 200:7200]
    max_step = float(np.max(np.abs(np.diff(interior))))
    assert max_step < 0.05, (
        f"Loop seam discontinuity too large: max_step={max_step:.4f}"
    )


def _make_sine(
    freq_hz: float, duration_s: float = 0.6, amp: float = 0.6
) -> AudioBuffer:
    t = np.arange(round(duration_s * SAMPLE_RATE), dtype=np.float64) / SAMPLE_RATE
    sig = (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    return AudioBuffer(np.vstack([sig, sig]))


def _make_saw(freq_hz: float, duration_s: float = 0.6, amp: float = 0.5) -> AudioBuffer:
    t = np.arange(round(duration_s * SAMPLE_RATE), dtype=np.float64) / SAMPLE_RATE
    phase = (t * freq_hz) % 1.0
    sig = (amp * (2.0 * phase - 1.0)).astype(np.float32)
    return AudioBuffer(np.vstack([sig, sig]))


def _dominant_freq_hz(
    buf: AudioBuffer, start: int = 1000, end: int | None = None
) -> float:
    seg = buf.data[
        0, start : (end if end is not None else min(buf.num_samples, start + 16384))
    ].astype(np.float64)
    win = np.hanning(len(seg))
    spec = np.abs(np.fft.rfft(seg * win))
    k = int(np.argmax(spec))
    if 0 < k < len(spec) - 1:
        y0 = np.log(spec[k - 1] + 1e-15)
        y1 = np.log(spec[k] + 1e-15)
        y2 = np.log(spec[k + 1] + 1e-15)
        delta = 0.5 * (y0 - y2) / (y0 - 2.0 * y1 + y2)
    else:
        delta = 0.0
    return float((k + delta) * SAMPLE_RATE / len(seg))


def _spectral_centroid_hz(buf: AudioBuffer) -> float:
    mono = 0.5 * (buf.data[0].astype(np.float64) + buf.data[1].astype(np.float64))
    spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono))))
    freqs = np.fft.rfftfreq(len(mono), d=1.0 / SAMPLE_RATE)
    return float(np.sum(freqs * spec) / (np.sum(spec) + 1e-12))


def test_sample_instrument_explicit_loop_points_and_crossfade_samples() -> None:
    """Explicit loop_start/loop_end (< src_len) and loop_crossfade_samples loop seamlessly."""
    # Construct a 24,000-sample buffer: 0..2000 silence, 2000..6000 ramp, 6000..24000 silence
    n_total = 24000
    sig = np.zeros(n_total, dtype=np.float32)
    sig[2000:6000] = np.linspace(-0.7, 0.7, 4000, dtype=np.float32)
    buf_in = AudioBuffer(np.vstack([sig, sig]))

    inst = SampleInstrument(
        buf_in,
        root_note=60,
        loop=True,
        loop_start=2000,
        loop_end=6000,
        loop_crossfade_samples=512,
        attack_s=0.001,
        release_s=0.005,
    )
    tl = Timeline(bpm=120.0)
    # Render 16,000 samples (< src_len=24000, > loop_end=6000) to verify looping triggers at loop_end
    out = inst.render(
        [NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=127)],
        timeline=tl,
        duration_seconds=16000 / SAMPLE_RATE,
    )
    # Tail past loop_end (samples 7000..15000) must contain looped energy (not the silence after 6000)
    looped_region = out.data[0, 7000:15000]
    assert float(np.max(np.abs(looped_region))) > 0.3
    # No boundary discontinuity click across repeated loop seams
    max_step = float(np.max(np.abs(np.diff(looped_region))))
    assert max_step < 0.05, (
        f"Explicit loop_start/loop_end seam discontinuity: {max_step:.4f}"
    )


def test_sample_instrument_full_midi_and_note_expression() -> None:
    """SampleInstrument honors CC7, CC11, CC10, CC64, pitch_bends, tuning, pan, fine_pitch_cents, and NoteExpression."""
    tl = Timeline(bpm=120.0)  # 1 beat = 0.5 s = 24000 samples
    sine = _make_sine(220.0, duration_s=1.5)
    saw = _make_saw(220.0, duration_s=1.0)
    base_note = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=110)]

    inst_sine = SampleInstrument(sine, root_note=60, attack_s=0.002, release_s=0.02)
    inst_saw = SampleInstrument(saw, root_note=60, attack_s=0.002, release_s=0.02)

    dry = inst_sine.render(base_note, timeline=tl, duration_beats=1.0)

    # CC7 volume
    quiet_cc7 = inst_sine.render(
        base_note,
        timeline=tl,
        duration_beats=1.0,
        cc_events=[CCEvent(controller=7, value=32, beat=0.0)],
    )
    assert quiet_cc7.rms_dbfs() < dry.rms_dbfs() - 6.0

    # CC11 expression
    quiet_cc11 = inst_sine.render(
        base_note,
        timeline=tl,
        duration_beats=1.0,
        cc_events=[CCEvent(controller=11, value=32, beat=0.0)],
    )
    assert quiet_cc11.rms_dbfs() < dry.rms_dbfs() - 6.0

    # CC10 pan (hard right)
    panned_cc10 = inst_sine.render(
        base_note,
        timeline=tl,
        duration_beats=1.0,
        cc_events=[CCEvent(controller=10, value=127, beat=0.0)],
    )
    assert (
        float(np.sqrt(np.mean(panned_cc10.data[1] ** 2)))
        > float(np.sqrt(np.mean(panned_cc10.data[0] ** 2))) * 5.0
    )

    # CC64 sustain pedal extends a short 0.2-beat note past 0.8 beats
    short_note = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.2, velocity=110)]
    no_sus = inst_sine.render(short_note, timeline=tl, duration_beats=1.2)
    with_sus = inst_sine.render(
        short_note,
        timeline=tl,
        duration_beats=1.2,
        cc_events=[
            CCEvent(controller=64, value=127, beat=0.05),
            CCEvent(controller=64, value=0, beat=1.0),
        ],
    )
    assert float(np.max(np.abs(no_sus.data[:, 12000:20000]))) < 1e-4
    assert float(np.max(np.abs(with_sus.data[:, 12000:20000]))) > 0.1

    # Pitch bend (+4 semitones)
    bent = inst_sine.render(
        base_note,
        timeline=tl,
        duration_beats=1.0,
        pitch_bends=[PitchBendEvent(beat=0.0, semitones=4.0)],
    )
    assert abs(_dominant_freq_hz(bent) - 220.0 * (2.0 ** (4.0 / 12.0))) < 10.0

    # Microtonal tuning (+50 cents)
    tuned = inst_sine.render(
        base_note,
        timeline=tl,
        duration_beats=1.0,
        tuning=lambda midi: 440.0 * (2.0 ** ((midi + 0.5 - 69.0) / 12.0)),
    )
    assert abs(_dominant_freq_hz(tuned) - 220.0 * (2.0 ** (0.5 / 12.0))) < 5.0

    # Per-note pan (hard left) and fine_pitch_cents (+200 cents)
    pan_left = inst_sine.render(
        [
            NoteEvent(
                pitch=60, start_beat=0.0, duration_beats=1.0, velocity=110, pan=-1.0
            )
        ],
        timeline=tl,
        duration_beats=1.0,
    )
    assert (
        float(np.sqrt(np.mean(pan_left.data[0] ** 2)))
        > float(np.sqrt(np.mean(pan_left.data[1] ** 2))) * 5.0
    )

    fine_pitched = inst_sine.render(
        [
            NoteEvent(
                pitch=60,
                start_beat=0.0,
                duration_beats=1.0,
                velocity=110,
                fine_pitch_cents=200.0,
            )
        ],
        timeline=tl,
        duration_beats=1.0,
    )
    assert abs(_dominant_freq_hz(fine_pitched) - 220.0 * (2.0 ** (2.0 / 12.0))) < 5.0

    # NoteExpression: pitch (+300 cents), pressure (0.25), timbre (0.1 vs 0.9)
    expr_pitch = inst_sine.render(
        [
            NoteEvent(
                pitch=60,
                start_beat=0.0,
                duration_beats=1.0,
                velocity=110,
                expression=NoteExpression(pitch=[(0.0, 300.0), (1.0, 300.0)]),
            )
        ],
        timeline=tl,
        duration_beats=1.0,
    )
    assert abs(_dominant_freq_hz(expr_pitch) - 220.0 * (2.0 ** (3.0 / 12.0))) < 10.0

    expr_pressure = inst_sine.render(
        [
            NoteEvent(
                pitch=60,
                start_beat=0.0,
                duration_beats=1.0,
                velocity=110,
                expression=NoteExpression(pressure=[(0.0, 0.25), (1.0, 0.25)]),
            )
        ],
        timeline=tl,
        duration_beats=1.0,
    )
    assert expr_pressure.rms_dbfs() < dry.rms_dbfs() - 10.0

    expr_dark = inst_saw.render(
        [
            NoteEvent(
                pitch=60,
                start_beat=0.0,
                duration_beats=1.0,
                velocity=110,
                expression=NoteExpression(timbre=[(0.0, 0.1), (1.0, 0.1)]),
            )
        ],
        timeline=tl,
        duration_beats=1.0,
    )
    expr_bright = inst_saw.render(
        [
            NoteEvent(
                pitch=60,
                start_beat=0.0,
                duration_beats=1.0,
                velocity=110,
                expression=NoteExpression(timbre=[(0.0, 0.95), (1.0, 0.95)]),
            )
        ],
        timeline=tl,
        duration_beats=1.0,
    )
    assert _spectral_centroid_hz(expr_dark) < _spectral_centroid_hz(expr_bright) * 0.5


def test_beat_slicer_choke_exclusive_set_slice_and_expression() -> None:
    """BeatSlicer supports choke_groups, exclusive mode, set_slice, CCs, pitch_bends, tuning, and NoteExpression."""
    tl = Timeline(bpm=120.0)  # 1 beat = 0.5 s = 24000 samples
    sine_2s = _make_sine(220.0, duration_s=2.0)  # 4 slices of 0.5s (24000 samples) each
    saw_2s = _make_saw(220.0, duration_s=2.0)

    # 1. Explicit choke group with click-free cosine fade
    slicer = BeatSlicer(
        sine_2s, num_slices=4, base_note=48, one_shot=True, choke_fade_ms=5.0
    )
    slicer.set_choke_group(49, [48])
    slicer.slices[1] = AudioBuffer.silence(
        100
    )  # silent trigger so we measure slice 0 fade
    choked = slicer.render(
        [
            NoteEvent(pitch=48, start_beat=0.0, duration_beats=0.1, velocity=110),
            NoteEvent(pitch=49, start_beat=0.25, duration_beats=0.05, velocity=100),
        ],
        timeline=tl,
        duration_beats=1.0,
    )
    # Choke starts at sample 6000, fade is 5ms (240 samples) -> silent after ~6300
    assert float(np.max(np.abs(choked.data[:, 6500:20000]))) < 1e-5
    # Verify smooth fade (no hard step click at sample 6000)
    assert float(np.max(np.abs(np.diff(choked.data[0, 5950:6300])))) < 0.05

    # 2. Exclusive mono-slice mode cuts any prior ringing slice without explicit choke_groups
    slicer_excl = BeatSlicer(
        sine_2s,
        num_slices=4,
        base_note=48,
        one_shot=True,
        exclusive=True,
        choke_fade_ms=5.0,
    )
    slicer_excl.slices[2] = AudioBuffer.silence(100)
    excl_out = slicer_excl.render(
        [
            NoteEvent(pitch=48, start_beat=0.0, duration_beats=0.1, velocity=110),
            NoteEvent(pitch=50, start_beat=0.25, duration_beats=0.05, velocity=100),
        ],
        timeline=tl,
        duration_beats=1.0,
    )
    assert float(np.max(np.abs(excl_out.data[:, 6500:20000]))) < 1e-5

    # 3. Per-slice set_slice (gain_db, pan, tune_semitones)
    slicer_base = BeatSlicer(sine_2s, num_slices=4, base_note=48, one_shot=True)
    hit0 = [NoteEvent(pitch=48, start_beat=0.0, duration_beats=0.5, velocity=110)]
    base_out = slicer_base.render(hit0, timeline=tl, duration_beats=1.0)

    slicer_cfg = BeatSlicer(sine_2s, num_slices=4, base_note=48, one_shot=True)
    slicer_cfg.set_slice(0, gain_db=-12.0, pan=1.0, tune_semitones=7.0)
    cfg_out = slicer_cfg.render(hit0, timeline=tl, duration_beats=1.0)
    assert cfg_out.rms_dbfs() < base_out.rms_dbfs() - 6.0
    assert (
        float(np.sqrt(np.mean(cfg_out.data[1] ** 2)))
        > float(np.sqrt(np.mean(cfg_out.data[0] ** 2))) * 5.0
    )
    assert (
        abs(
            _dominant_freq_hz(
                AudioBuffer(np.vstack([cfg_out.data[1], cfg_out.data[1]])), 1000, 12000
            )
            - 220.0 * (2.0 ** (7.0 / 12.0))
        )
        < 15.0
    )

    # 4. CC7, CC11, CC10, pitch_bends, and NoteExpression (pitch, pressure, timbre)
    quiet_cc = slicer_base.render(
        hit0,
        timeline=tl,
        duration_beats=1.0,
        cc_events=[
            CCEvent(controller=7, value=32, beat=0.0),
            CCEvent(controller=11, value=64, beat=0.0),
        ],
    )
    assert quiet_cc.rms_dbfs() < base_out.rms_dbfs() - 10.0

    pan_cc10 = slicer_base.render(
        hit0,
        timeline=tl,
        duration_beats=1.0,
        cc_events=[CCEvent(controller=10, value=0, beat=0.0)],
    )
    assert (
        float(np.sqrt(np.mean(pan_cc10.data[0] ** 2)))
        > float(np.sqrt(np.mean(pan_cc10.data[1] ** 2))) * 5.0
    )

    bent = slicer_base.render(
        hit0,
        timeline=tl,
        duration_beats=1.0,
        pitch_bends=[PitchBendEvent(beat=0.0, semitones=5.0)],
    )
    assert (
        abs(_dominant_freq_hz(bent, 1000, 12000) - 220.0 * (2.0 ** (5.0 / 12.0))) < 15.0
    )

    expr_pitch = slicer_base.render(
        [
            NoteEvent(
                pitch=48,
                start_beat=0.0,
                duration_beats=0.5,
                velocity=110,
                expression=NoteExpression(pitch=[(0.0, 400.0), (0.5, 400.0)]),
            )
        ],
        timeline=tl,
        duration_beats=1.0,
    )
    assert (
        abs(_dominant_freq_hz(expr_pitch, 1000, 12000) - 220.0 * (2.0 ** (4.0 / 12.0)))
        < 15.0
    )

    expr_pres = slicer_base.render(
        [
            NoteEvent(
                pitch=48,
                start_beat=0.0,
                duration_beats=0.5,
                velocity=110,
                expression=NoteExpression(pressure=[(0.0, 0.2), (0.5, 0.2)]),
            )
        ],
        timeline=tl,
        duration_beats=1.0,
    )
    assert expr_pres.rms_dbfs() < base_out.rms_dbfs() - 10.0

    slicer_saw = BeatSlicer(saw_2s, num_slices=4, base_note=48, one_shot=True)
    dark_slice = slicer_saw.render(
        [
            NoteEvent(
                pitch=48,
                start_beat=0.0,
                duration_beats=0.5,
                velocity=110,
                expression=NoteExpression(timbre=[(0.0, 0.1), (0.5, 0.1)]),
            )
        ],
        timeline=tl,
        duration_beats=1.0,
    )
    bright_slice = slicer_saw.render(
        [
            NoteEvent(
                pitch=48,
                start_beat=0.0,
                duration_beats=0.5,
                velocity=110,
                expression=NoteExpression(timbre=[(0.0, 0.95), (0.5, 0.95)]),
            )
        ],
        timeline=tl,
        duration_beats=1.0,
    )
    assert _spectral_centroid_hz(dark_slice) < _spectral_centroid_hz(bright_slice) * 0.5


def test_render_instrument_notes_warns_only_for_unsupported_expression() -> None:
    """render_instrument_notes warns for custom minimal instruments but stays silent for SampleInstrument and BeatSlicer."""
    tl = Timeline(bpm=120.0)
    src = _make_sine(220.0, duration_s=1.0)
    sampler = SampleInstrument(src, root_note=60)
    slicer = BeatSlicer(src, num_slices=4, base_note=48)
    cc = [CCEvent(controller=11, value=90, beat=0.0)]
    pbs = [PitchBendEvent(semitones=2.0, beat=0.0)]
    auto = {"gain": np.full(SAMPLE_RATE, 0.8, dtype=np.float32)}

    class _CustomMinimal:
        def render(self, notes, *, timeline=None, duration_beats=None):
            n = (timeline or Timeline()).beats_to_samples(duration_beats or 1.0)
            return AudioBuffer.silence(n)

    custom = _CustomMinimal()
    notes_sampler = [
        NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=100)
    ]
    notes_slicer = [
        NoteEvent(pitch=48, start_beat=0.0, duration_beats=0.5, velocity=100)
    ]

    with pytest.warns(
        UserWarning, match=r"_CustomMinimal.*cc_events.*pitch_bends.*param_automation"
    ):
        render_instrument_notes(
            custom,
            notes_sampler,
            tl,
            total_beats=1.0,
            cc_events=cc,
            pitch_bends=pbs,
            param_automation=auto,
        )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        render_instrument_notes(
            sampler,
            notes_sampler,
            tl,
            total_beats=1.0,
            cc_events=cc,
            pitch_bends=pbs,
        )
        render_instrument_notes(
            slicer,
            notes_slicer,
            tl,
            total_beats=1.0,
            cc_events=cc,
            pitch_bends=pbs,
        )
        render_instrument_notes(
            custom,
            notes_sampler,
            tl,
            total_beats=1.0,
            cc_events=[],
            pitch_bends=[],
            param_automation={},
        )
    assert len(caught) == 0
