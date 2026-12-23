"""Tests for AudioClip looping, pitch shifting, fade curves, overlap crossfades, and AudioBuffer editing."""

from __future__ import annotations

import numpy as np
import pytest

from vibewhl import AudioBuffer, AudioClip, Playlist, Session, Timeline
from vibewhl.core.buffer import SAMPLE_RATE
from vibewhl.instruments.sampler import reverse_buffer


def _sine(freq_hz: float, duration_sec: float, amp: float = 0.5) -> AudioBuffer:
    n = round(duration_sec * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float32) / float(SAMPLE_RATE)
    wave = (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    return AudioBuffer(np.vstack([wave, wave]))


def _dominant_freq_hz(buf: AudioBuffer) -> float:
    mono = 0.5 * (buf.data[0].astype(np.float64) + buf.data[1].astype(np.float64))
    window = np.hanning(len(mono))
    spec = np.abs(np.fft.rfft(mono * window))
    freqs = np.fft.rfftfreq(len(mono), d=1.0 / SAMPLE_RATE)
    return float(freqs[int(np.argmax(spec))])


def _assert_canonical(buf: AudioBuffer) -> None:
    assert isinstance(buf, AudioBuffer)
    assert buf.sample_rate == SAMPLE_RATE
    assert buf.data.dtype == np.float32
    assert buf.data.ndim == 2
    assert buf.data.shape[0] == 2
    assert np.all(np.isfinite(buf.data))


# ---------------------------------------------------------------------------
# AudioClip looping
# ---------------------------------------------------------------------------


def test_audioclip_loop_full_source_seamless_and_no_trailing_silence() -> None:
    tl = Timeline(bpm=120.0)  # 0.5s per beat -> 2 beats = 1.0s
    # Non-integer cycle count (440.3 Hz over 0.5s) creates a step discontinuity without crossfade.
    src = _sine(440.3, 0.5, amp=0.6)
    clip = AudioClip(
        source=src,
        start_beat=0.0,
        length_beats=4.0,  # 2.0s (4x source length)
        loop=True,
        loop_crossfade_ms=2.0,
        fade_in_ms=0.0,
        fade_out_ms=0.0,
        declick=False,
    )
    rendered = clip.render_segment(tl)
    _assert_canonical(rendered)
    assert rendered.num_samples == 2 * SAMPLE_RATE

    # No trailing silence: every 0.25s quarter has strong signal energy.
    q = SAMPLE_RATE // 4
    for i in range(8):
        chunk = rendered.data[:, i * q : (i + 1) * q]
        assert float(np.max(np.abs(chunk))) > 0.4

    # Seam continuity: max sample-to-sample diff stays close to the sine's natural slope.
    natural_max_diff = float(np.max(np.abs(np.diff(src.data[0]))))
    rendered_max_diff = float(np.max(np.abs(np.diff(rendered.data[0]))))
    assert rendered_max_diff < natural_max_diff * 2.5


def test_audioclip_loop_subregion_and_bounds_validation() -> None:
    tl = Timeline(bpm=120.0)  # 1 beat = 0.5s = 24000 samples
    b = SAMPLE_RATE // 2
    # 3-beat source: beat [0,1) = 0.1, beat [1,2) = 0.7, beat [2,3) = 0.2
    seg0 = np.full((2, b), 0.1, dtype=np.float32)
    seg1 = np.full((2, b), 0.7, dtype=np.float32)
    seg2 = np.full((2, b), 0.2, dtype=np.float32)
    src = AudioBuffer(np.concatenate([seg0, seg1, seg2], axis=1))

    clip = AudioClip(
        source=src,
        start_beat=0.0,
        length_beats=4.0,
        loop=True,
        loop_start_beats=1.0,
        loop_end_beats=2.0,
        loop_crossfade_ms=0.0,
        fade_in_ms=0.0,
        fade_out_ms=0.0,
        declick=False,
    )
    rendered = clip.render_segment(tl)
    assert rendered.num_samples == 4 * b
    assert np.allclose(rendered.data, 0.7, atol=1e-6)

    # Validation in __post_init__
    with pytest.raises(ValueError, match="loop_start_beats"):
        AudioClip(src, 0.0, loop=True, loop_start_beats=-0.5)
    with pytest.raises(ValueError, match="loop_end_beats"):
        AudioClip(src, 0.0, loop=True, loop_start_beats=1.0, loop_end_beats=1.0)
    with pytest.raises(ValueError, match="loop_end_beats"):
        AudioClip(src, 0.0, loop=True, loop_start_beats=2.0, loop_end_beats=1.0)
    with pytest.raises(ValueError, match="loop_crossfade_ms"):
        AudioClip(src, 0.0, loop=True, loop_crossfade_ms=-1.0)

    # Out-of-bounds loop region at render time raises ValueError
    bad_clip = AudioClip(
        src,
        0.0,
        length_beats=4.0,
        loop=True,
        loop_start_beats=1.0,
        loop_end_beats=5.0,
    )
    with pytest.raises(ValueError, match="out of range"):
        bad_clip.render_segment(tl)


def test_audioclip_default_loop_false_still_zero_pads() -> None:
    tl = Timeline(bpm=120.0)
    src = AudioBuffer(np.full((2, SAMPLE_RATE // 2), 0.5, dtype=np.float32))
    clip = AudioClip(
        src, 0.0, length_beats=2.0, fade_in_ms=0.0, fade_out_ms=0.0, declick=False
    )
    rendered = clip.render_segment(tl)
    assert rendered.num_samples == SAMPLE_RATE
    assert np.allclose(rendered.data[:, SAMPLE_RATE // 2 :], 0.0)


def test_playlist_slice_range_rejects_looped_audioclip() -> None:
    pl = Playlist()
    src = _sine(440.0, 0.5)
    pl.add_clip("vox", AudioClip(src, start_beat=0.0, length_beats=4.0, loop=True))
    with pytest.raises(ValueError, match="looped AudioClip"):
        pl.slice_range(0.0, 2.0)


# ---------------------------------------------------------------------------
# AudioClip pitch shifting
# ---------------------------------------------------------------------------


def test_audioclip_pitch_shift_preserves_duration_and_source() -> None:
    tl = Timeline(bpm=120.0)
    src = _sine(220.0, 1.0, amp=0.5)
    orig_snapshot = src.data.copy()

    clip_up = AudioClip(
        source=src,
        start_beat=0.0,
        pitch_semitones=12.0,
        fade_in_ms=0.0,
        fade_out_ms=0.0,
        declick=False,
    )
    rendered = clip_up.render_segment(tl)
    _assert_canonical(rendered)
    assert rendered.num_samples == src.num_samples
    assert np.array_equal(src.data, orig_snapshot)

    # +12 semitones doubles 220 Hz -> ~440 Hz
    peak_hz = _dominant_freq_hz(rendered)
    assert peak_hz == pytest.approx(440.0, rel=0.05)

    # Non-finite pitch_semitones rejected
    with pytest.raises(ValueError, match="pitch_semitones"):
        AudioClip(src, 0.0, pitch_semitones=float("nan"))
    with pytest.raises(ValueError, match="pitch_semitones"):
        AudioClip(src, 0.0, pitch_semitones=float("inf"))


# ---------------------------------------------------------------------------
# AudioClip fade curves
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("curve", ["cosine", "linear", "equal_power", "exp"])
def test_audioclip_fade_curves(curve: str) -> None:
    src = AudioBuffer(np.full((2, SAMPLE_RATE // 2), 1.0, dtype=np.float32))
    clip = AudioClip(
        source=src,
        start_beat=0.0,
        fade_in_ms=50.0,
        fade_out_ms=50.0,
        fade_curve=curve,  # type: ignore[arg-type]
    )
    rendered = clip.render_segment()
    _assert_canonical(rendered)
    fade_n = round(50.0 * SAMPLE_RATE / 1000.0)
    fin = rendered.data[0, :fade_n]
    fout = rendered.data[0, -fade_n:]
    assert fin[0] == pytest.approx(0.0, abs=1e-6)
    assert fout[-1] == pytest.approx(0.0, abs=1e-6)
    assert np.all(np.diff(fin) >= -1e-6)
    assert np.all(np.diff(fout) <= 1e-6)


def test_audioclip_fade_curve_shapes_distinct_and_validated() -> None:
    src = AudioBuffer(np.full((2, SAMPLE_RATE // 2), 1.0, dtype=np.float32))
    mid = round(25.0 * SAMPLE_RATE / 1000.0)
    vals = {}
    for curve in ("cosine", "linear", "equal_power", "exp"):
        clip = AudioClip(
            source=src,
            start_beat=0.0,
            fade_in_ms=50.0,
            fade_out_ms=0.0,
            declick=False,
            fade_curve=curve,  # type: ignore[arg-type]
        )
        vals[curve] = float(clip.render_segment().data[0, mid])
    # At midpoint: exp < linear/cosine < equal_power (sin(pi/4) ~ 0.707)
    assert vals["exp"] < vals["linear"] < vals["equal_power"]
    assert vals["linear"] == pytest.approx(0.5, abs=0.01)
    assert vals["cosine"] == pytest.approx(0.5, abs=0.01)
    assert vals["equal_power"] == pytest.approx(np.sqrt(0.5), abs=0.01)

    with pytest.raises(ValueError, match="Invalid fade curve"):
        AudioClip(src, 0.0, fade_curve="invalid")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Overlapping AudioClip crossfades (Playlist & Session)
# ---------------------------------------------------------------------------


def test_playlist_render_audio_clips_overlap_crossfade_and_sum_mode() -> None:
    tl = Timeline(bpm=120.0)  # 1 beat = 0.5s = 24000 samples
    total = 2 * SAMPLE_RATE  # 4 beats
    # Two constant 0.5 buffers overlapping on beat [1.0, 2.0)
    buf_a = AudioBuffer(np.full((2, SAMPLE_RATE), 0.5, dtype=np.float32))
    buf_b = AudioBuffer(np.full((2, SAMPLE_RATE), 0.5, dtype=np.float32))
    pl = Playlist()
    # Add out of order to verify sorting by start_beat
    pl.add_clip(
        "vox",
        AudioClip(
            buf_b, start_beat=1.0, fade_in_ms=0.0, fade_out_ms=0.0, declick=False
        ),
    )
    pl.add_clip(
        "vox",
        AudioClip(
            buf_a, start_beat=0.0, fade_in_ms=0.0, fade_out_ms=0.0, declick=False
        ),
    )

    xfaded = pl.render_audio_clips("vox", tl, total)
    _assert_canonical(xfaded)
    ov_start = tl.beats_to_samples(1.0)
    ov_end = tl.beats_to_samples(2.0)
    ov_mid = (ov_start + ov_end) // 2
    # Equal-power crossfade avoids 2x amplitude doubling (peak is 0.5 * sqrt(2) ~= 0.707, not 1.0)
    assert float(np.max(np.abs(xfaded.data[:, ov_start:ov_end]))) == pytest.approx(
        0.5 * np.sqrt(2.0), abs=0.01
    )
    assert float(xfaded.data[0, ov_mid]) == pytest.approx(0.5 * np.sqrt(2.0), abs=0.01)

    # Explicit sum mode preserves raw summing (0.5 + 0.5 = 1.0)
    summed = pl.render_audio_clips("vox", tl, total, overlap_mode="sum")
    assert float(summed.data[0, ov_mid]) == pytest.approx(1.0, abs=1e-5)

    with pytest.raises(ValueError, match="Invalid overlap_mode"):
        pl.render_audio_clips("vox", tl, total, overlap_mode="invalid")  # type: ignore[arg-type]


def test_session_render_overlap_crossfade_and_sum_opt_out(tmp_path) -> None:
    buf_a = AudioBuffer(np.full((2, SAMPLE_RATE), 0.5, dtype=np.float32))
    buf_b = AudioBuffer(np.full((2, SAMPLE_RATE), 0.5, dtype=np.float32))

    # Default overlap_mode="crossfade"
    sess_xf = Session(bpm=120.0, bars=1.0)
    sess_xf.add_track(
        "vox",
        clips=[
            AudioClip(
                buf_a, start_beat=0.0, fade_in_ms=0.0, fade_out_ms=0.0, declick=False
            ),
            AudioClip(
                buf_b, start_beat=1.0, fade_in_ms=0.0, fade_out_ms=0.0, declick=False
            ),
        ],
    )
    bundle_xf = sess_xf.render(tmp_path / "xf")
    ov_mid = sess_xf.timeline.beats_to_samples(1.5)
    assert float(bundle_xf.stems["vox"].data[0, ov_mid]) == pytest.approx(
        0.5 * np.sqrt(2.0), abs=0.01
    )

    # Opt-out overlap_mode="sum"
    sess_sum = Session(bpm=120.0, bars=1.0)
    sess_sum.add_track(
        "vox",
        clips=[
            AudioClip(
                buf_a, start_beat=0.0, fade_in_ms=0.0, fade_out_ms=0.0, declick=False
            ),
            AudioClip(
                buf_b, start_beat=1.0, fade_in_ms=0.0, fade_out_ms=0.0, declick=False
            ),
        ],
        overlap_mode="sum",
    )
    bundle_sum = sess_sum.render(tmp_path / "sum")
    assert float(bundle_sum.stems["vox"].data[0, ov_mid]) == pytest.approx(
        1.0, abs=1e-5
    )


# ---------------------------------------------------------------------------
# AudioBuffer editing methods & reverse_buffer delegation
# ---------------------------------------------------------------------------


def test_audiobuffer_slice_concat_reverse_and_sampler_delegation() -> None:
    ramp = np.linspace(0.0, 1.0, SAMPLE_RATE, dtype=np.float32)
    buf = AudioBuffer(np.vstack([ramp, -ramp]))
    orig = buf.data.copy()

    sl = buf.slice(0.25, 0.75)
    _assert_canonical(sl)
    assert sl.num_samples == SAMPLE_RATE // 2
    assert float(sl.data[0, 0]) == pytest.approx(0.25, abs=1e-3)
    assert float(sl.data[0, -1]) == pytest.approx(0.75, abs=1e-3)

    # Omitted end_sec slices to end; start past end returns empty buffer
    assert buf.slice(0.5).num_samples == SAMPLE_RATE // 2
    assert buf.slice(5.0).num_samples == 0
    assert buf.slice(0.25, 0.25).num_samples == 0

    with pytest.raises(ValueError, match="start_sec"):
        buf.slice(-0.1, 0.5)
    with pytest.raises(ValueError, match="end_sec"):
        buf.slice(0.5, 0.25)

    # concat
    joined = sl.concat(AudioBuffer.silence(0), sl)
    _assert_canonical(joined)
    assert joined.num_samples == SAMPLE_RATE
    assert buf.concat().num_samples == buf.num_samples
    with pytest.raises(TypeError, match="AudioBuffer"):
        buf.concat("not_a_buffer")  # type: ignore[arg-type]

    # reverse + sampler.reverse_buffer delegation
    rev = buf.reverse()
    _assert_canonical(rev)
    assert np.array_equal(rev.data, buf.data[:, ::-1])
    assert np.array_equal(reverse_buffer(buf).data, rev.data)
    # Original buffer untouched
    assert np.array_equal(buf.data, orig)


def test_audiobuffer_fade_in_fade_out_and_crossfade_edge_cases() -> None:
    a = AudioBuffer(np.full((2, SAMPLE_RATE // 4), 0.5, dtype=np.float32))
    b = AudioBuffer(np.full((2, SAMPLE_RATE // 4), 0.8, dtype=np.float32))
    empty = AudioBuffer.silence(0)

    # fade_in & fade_out
    fi = a.fade_in(50.0, curve="linear")
    fo = a.fade_out(50.0, curve="equal_power")
    _assert_canonical(fi)
    _assert_canonical(fo)
    assert fi.data[0, 0] == pytest.approx(0.0, abs=1e-6)
    assert fo.data[0, -1] == pytest.approx(0.0, abs=1e-6)
    assert empty.fade_in(50.0).num_samples == 0
    assert empty.fade_out(50.0).num_samples == 0
    # Fade longer than buffer clamps cleanly
    assert a.fade_in(5000.0).num_samples == a.num_samples

    # crossfade normal
    xf = a.crossfade(b, duration_ms=100.0, curve="equal_power")
    _assert_canonical(xf)
    xf_n = round(100.0 * SAMPLE_RATE / 1000.0)
    assert xf.num_samples == a.num_samples + b.num_samples - xf_n
    assert float(xf.data[0, 0]) == pytest.approx(0.5, abs=1e-6)
    assert float(xf.data[0, -1]) == pytest.approx(0.8, abs=1e-6)

    # crossfade duration longer than either buffer clamps to min length
    xf_long = a.crossfade(b, duration_ms=5000.0, curve="linear")
    _assert_canonical(xf_long)
    assert xf_long.num_samples == max(a.num_samples, b.num_samples)
    assert float(xf_long.data[0, 0]) == pytest.approx(0.5, abs=1e-5)
    assert float(xf_long.data[0, -1]) == pytest.approx(0.8, abs=1e-5)

    # crossfade with empty buffer or 0ms
    assert empty.crossfade(b, 50.0).num_samples == b.num_samples
    assert a.crossfade(empty, 50.0).num_samples == a.num_samples
    assert a.crossfade(b, 0.0).num_samples == a.num_samples + b.num_samples

    with pytest.raises(TypeError, match="AudioBuffer"):
        a.crossfade("bad", 50.0)  # type: ignore[arg-type]


def test_audiobuffer_normalize_and_trim_silence() -> None:
    tone = _sine(440.0, 0.25, amp=0.25)
    norm = tone.normalize(target_dbfs=-1.0)
    _assert_canonical(norm)
    assert norm.peak_dbfs() == pytest.approx(-1.0, abs=1e-3)

    # Silent and empty buffers stay silent without NaN/Inf
    silent = AudioBuffer.silence(1000)
    norm_silent = silent.normalize(-1.0)
    _assert_canonical(norm_silent)
    assert np.all(norm_silent.data == 0.0)
    assert AudioBuffer.silence(0).normalize(-1.0).num_samples == 0

    # trim_silence strips leading and trailing silence, preserves middle
    lead = AudioBuffer.silence(2000)
    tail = AudioBuffer.silence(3000)
    padded = lead.concat(tone, tail)
    trimmed = padded.trim_silence(threshold_db=-60.0)
    _assert_canonical(trimmed)
    assert 0 < trimmed.num_samples <= tone.num_samples
    assert trimmed.num_samples > tone.num_samples - 200

    # Entirely silent or empty buffer trims to 0 samples
    assert silent.trim_silence(-60.0).num_samples == 0
    assert AudioBuffer.silence(0).trim_silence(-60.0).num_samples == 0

    # Fluent chaining preserves immutability
    chained = (
        padded.trim_silence(-60.0)
        .slice(0.0, 0.1)
        .normalize(-3.0)
        .reverse()
        .fade_in(5.0)
        .fade_out(5.0)
    )
    _assert_canonical(chained)
    assert chained.num_samples == round(0.1 * SAMPLE_RATE)
