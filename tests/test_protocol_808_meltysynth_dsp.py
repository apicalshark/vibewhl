"""Regression tests for protocol DSP helpers, synth_bass808 envelope, and MeltySynth oscillator."""

from __future__ import annotations

import math
from array import array
from types import SimpleNamespace

import numpy as np
import pytest

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.timeline import NoteEvent, Timeline
from vibewhl.instruments._vendor.meltysynth import LoopMode, _Oscillator
from vibewhl.instruments.drum_kit import DrumKit, synth_bass808
from vibewhl.instruments.protocol import apply_block_lowpass, apply_pitch_bend_resample
from vibewhl.instruments.sampler import (
    BeatSlicer,
    MultiZoneSampler,
    SampleInstrument,
)


def _measure_sfdr_db(
    x: np.ndarray, target_hz: float, *, exclude_hz: float = 100.0
) -> float:
    seg = x[2048:-2048].astype(np.float64)
    win = np.blackman(len(seg))
    spec = np.abs(np.fft.rfft(seg * win))
    spec_db = 20.0 * np.log10(spec / (np.max(spec) + 1e-15) + 1e-15)
    freqs = np.fft.rfftfreq(len(seg), 1.0 / SAMPLE_RATE)
    spurs = spec_db[np.abs(freqs - target_hz) > exclude_hz]
    return float(-np.max(spurs))


def _block_boundary_ratio(x: np.ndarray, block_size: int = 128) -> float:
    """Max ratio of |third diff| at block_size boundaries vs immediate local interior neighbors."""
    d3 = np.abs(np.diff(x.astype(np.float64), n=3))
    start = block_size * 2
    end = len(d3) - block_size
    ratios: list[float] = []
    for b in range(start, end, block_size):
        # Boundary index in d3 corresponds to transitions across sample b
        b_peak = float(np.max(d3[b - 2 : b + 2]))
        local_ref = float(
            max(
                np.max(d3[b - 16 : b - 3]),
                np.max(d3[b + 3 : b + 16]),
            )
        )
        if local_ref > 1e-6:
            ratios.append(b_peak / local_ref)
    return max(ratios) if ratios else 1.0


def _measure_808_50ms_jump_ratio(buf: AudioBuffer) -> float:
    """Compute slope jump ratio at 50 ms relative to local neighborhood max slope."""
    x = buf.data[0].astype(np.float64)
    diffs = np.abs(np.diff(x))
    hold_idx = round(0.05 * SAMPLE_RATE)
    # Peak |diff| in a tight ±8 sample window around 50 ms vs max |diff| in surrounding 20 ms
    near = diffs[hold_idx - 8 : hold_idx + 8]
    left = diffs[hold_idx - 480 : hold_idx - 16]
    right = diffs[hold_idx + 16 : hold_idx + 480]
    ref_max = float(max(np.max(left), np.max(right))) + 1e-12
    return float(np.max(near)) / ref_max


# ---------------------------------------------------------------------------
# 1. protocol.apply_pitch_bend_resample
# ---------------------------------------------------------------------------


def test_protocol_pitch_bend_resample_suppresses_14khz_foldback() -> None:
    """+12 st bend of 14 kHz sine stays well below -50 dBFS foldback (constant & time-varying)."""
    n = SAMPLE_RATE
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    sig_14k = np.sin(2.0 * np.pi * 14000.0 * t).astype(np.float32)
    stereo_14k = np.vstack([sig_14k, sig_14k])

    out_len = 16000
    pb_const = np.full(out_len, 12.0, dtype=np.float32)
    y_const = apply_pitch_bend_resample(stereo_14k, pb_const, out_len)
    fb_const_db = 20.0 * math.log10(
        float(np.max(np.abs(y_const[0, 2048:-2048]))) + 1e-15
    )
    assert fb_const_db <= -50.0, (
        f"Constant +12 st 14 kHz foldback too high: {fb_const_db:.2f} dBFS"
    )

    pb_var = np.linspace(11.5, 12.5, out_len, dtype=np.float32)
    y_var = apply_pitch_bend_resample(stereo_14k, pb_var, out_len)
    fb_var_db = 20.0 * math.log10(float(np.max(np.abs(y_var[0, 2048:-2048]))) + 1e-15)
    assert fb_var_db <= -50.0, (
        f"Time-varying +12 st 14 kHz foldback too high: {fb_var_db:.2f} dBFS"
    )


def test_protocol_pitch_bend_resample_10khz_sfdr() -> None:
    """+12 st bend of 10 kHz in-band sine achieves >= 100 dB SFDR (constant & time-varying)."""
    n = SAMPLE_RATE
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    sig_10k = np.sin(2.0 * np.pi * 10000.0 * t).astype(np.float32)
    stereo_10k = np.vstack([sig_10k, sig_10k])

    out_len = 16000
    pb_const = np.full(out_len, 12.0, dtype=np.float32)
    y_const = apply_pitch_bend_resample(stereo_10k, pb_const, out_len)
    sfdr_const = _measure_sfdr_db(y_const[0], 20000.0)
    assert sfdr_const >= 100.0, (
        f"Constant +12 st 10 kHz SFDR too low: {sfdr_const:.2f} dB"
    )

    # Micro-ramped curve forces the time-varying Kaiser-sinc LUT path
    pb_var = np.linspace(11.9995, 12.0005, out_len, dtype=np.float32)
    y_var = apply_pitch_bend_resample(stereo_10k, pb_var, out_len)
    sfdr_var = _measure_sfdr_db(y_var[0], 20000.0)
    assert sfdr_var >= 100.0, (
        f"Time-varying +12 st 10 kHz SFDR too low: {sfdr_var:.2f} dB"
    )


def test_protocol_pitch_bend_resample_edge_cases() -> None:
    """Handles short pb curves, empty pb curves, zero out_len, and tiny input buffers safely."""
    stereo = np.ones((2, 64), dtype=np.float32) * 0.5
    assert apply_pitch_bend_resample(
        stereo, np.array([2.0], dtype=np.float32), 0
    ).shape == (2, 0)
    out_empty_pb = apply_pitch_bend_resample(stereo, np.array([], dtype=np.float32), 32)
    assert out_empty_pb.shape == (2, 32)
    assert np.allclose(out_empty_pb, 0.5, atol=1e-5)

    # Short pb curve padded with edge mode
    out_short_pb = apply_pitch_bend_resample(
        stereo, np.array([0.0, 2.0], dtype=np.float32), 32
    )
    assert out_short_pb.shape[0] == 2
    assert out_short_pb.shape[1] > 0
    assert np.all(np.isfinite(out_short_pb))

    # Very short stereo (< 16 samples) bypasses soxr and uses sinc LUT safely
    tiny = np.ones((2, 8), dtype=np.float32) * 0.25
    out_tiny = apply_pitch_bend_resample(tiny, np.full(8, 2.0, dtype=np.float32), 8)
    assert out_tiny.shape[0] == 2
    assert np.all(np.isfinite(out_tiny))


# ---------------------------------------------------------------------------
# 2. protocol.apply_block_lowpass
# ---------------------------------------------------------------------------


def test_protocol_apply_block_lowpass_eliminates_375hz_block_zipper() -> None:
    """Swept cutoff_curve_hz runs per-sample biquad without 128-sample (375 Hz) zipper spikes."""
    n = SAMPLE_RATE // 2
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    # Rich signal with low and mid-high harmonics
    sig = (
        0.5 * np.sin(2.0 * np.pi * 220.0 * t) + 0.4 * np.sin(2.0 * np.pi * 2800.0 * t)
    ).astype(np.float32)
    stereo = np.vstack([sig, sig])
    fc_sweep = np.geomspace(250.0, 12000.0, n, dtype=np.float32)

    # Backward-compatible block_size kwarg must still be accepted (with deprecation warning)
    from vibewhl.core.errors import VibewhlDeprecationWarning

    with pytest.warns(VibewhlDeprecationWarning, match="block_size"):
        out = apply_block_lowpass(stereo, fc_sweep, resonance_q=4.0, block_size=128)
    assert out.shape == stereo.shape
    assert out.dtype == np.float32
    assert np.all(np.isfinite(out))

    # Per-sample biquad must have no 128-sample (375 Hz) block-boundary spikes
    ratio = _block_boundary_ratio(out[0], block_size=128)
    assert ratio < 1.5, (
        f"Detected 128-sample block-boundary discontinuity: ratio={ratio:.2f}"
    )

    # Verify 375 Hz harmonic spur is absent on a swept lowpass of a 100 Hz tone
    sig_100 = (0.7 * np.sin(2.0 * np.pi * 100.0 * t)).astype(np.float32)
    out_100 = apply_block_lowpass(
        np.vstack([sig_100, sig_100]), fc_sweep, resonance_q=4.0
    )
    seg = out_100[0, 2048:-2048].astype(np.float64)
    spec = np.abs(np.fft.rfft(seg * np.blackman(len(seg))))
    spec_db = 20.0 * np.log10(spec / (np.max(spec) + 1e-15) + 1e-15)
    freqs = np.fft.rfftfreq(len(seg), 1.0 / SAMPLE_RATE)
    spur_375_db = float(np.max(spec_db[(freqs >= 365.0) & (freqs <= 385.0)]))
    assert spur_375_db < -60.0, (
        f"375 Hz block-boundary zipper spur detected: {spur_375_db:.2f} dB"
    )

    # Verify static fast path and transparent high-cutoff bypass are preserved
    high_fc = np.full(n, SAMPLE_RATE * 0.45, dtype=np.float32)
    bypassed = apply_block_lowpass(stereo, high_fc, resonance_q=0.707)
    assert bypassed is stereo

    static_fc = np.full(n, 1000.0, dtype=np.float32)
    static_out = apply_block_lowpass(stereo, static_fc, resonance_q=0.707)
    assert static_out.shape == stereo.shape
    assert np.all(np.isfinite(static_out))


def test_swept_cutoff_automation_smooth_across_protocol_instruments() -> None:
    """Swept cutoff_hz automation stays finite and free of 128-sample spikes across instruments."""
    n_src = SAMPLE_RATE
    t = np.arange(n_src, dtype=np.float64) / SAMPLE_RATE
    tone = (
        0.45 * np.sin(2.0 * np.pi * 220.0 * t) + 0.35 * np.sin(2.0 * np.pi * 2400.0 * t)
    ).astype(np.float32)
    src_buf = AudioBuffer(np.vstack([tone, tone]))
    tl = Timeline(bpm=120.0)
    dur_s = 0.5
    n_out = round(dur_s * SAMPLE_RATE)
    fc_curve = np.geomspace(300.0, 10000.0, n_out, dtype=np.float32)

    end_to_end_instruments = [
        SampleInstrument(src_buf, root_note=60),
        BeatSlicer(src_buf, num_slices=1, base_note=60),
        DrumKit({36: src_buf}),
    ]
    for inst in end_to_end_instruments:
        note_pitch = 36 if isinstance(inst, DrumKit) else 60
        out = inst.render(
            [
                NoteEvent(
                    pitch=note_pitch, start_beat=0.0, duration_beats=1.0, velocity=110
                )
            ],
            timeline=tl,
            duration_seconds=dur_s,
            tail_seconds=0.0,
            param_automation={"cutoff_hz": fc_curve},
        )
        assert np.all(np.isfinite(out.data))
        assert float(np.max(np.abs(out.data))) > 1e-3
        ratio = _block_boundary_ratio(out.data[0], block_size=128)
        assert ratio < 1.5, (
            f"{type(inst).__name__} showed 128-sample zipper spike: ratio={ratio:.2f}"
        )

    # Verify MultiZoneSampler and SoundFont inherit the same per-sample _apply_block_lowpass
    from vibewhl.instruments.soundfont import SoundFont

    seg = src_buf.data[:, :n_out]
    for cls in (MultiZoneSampler, SoundFont):
        filtered = cls._apply_block_lowpass(seg, fc_curve, 4.0)
        assert np.all(np.isfinite(filtered))
        ratio = _block_boundary_ratio(filtered[0], block_size=128)
        assert ratio < 1.5, (
            f"{cls.__name__} showed 128-sample zipper spike: ratio={ratio:.2f}"
        )


# ---------------------------------------------------------------------------
# 3. drum_kit.synth_bass808 envelope continuity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("decay", [0.15, 0.40, 1.80])
def test_synth_bass808_envelope_continuous_at_50ms(decay: float) -> None:
    """synth_bass808 has a continuous attack-hold-decay envelope with jump ratio <= 1.05x at 50 ms."""
    buf = synth_bass808(note=36, decay=decay, punch=0.6, drive=0.3, click=0.0)
    assert np.all(np.isfinite(buf.data))
    jump_ratio = _measure_808_50ms_jump_ratio(buf)
    assert jump_ratio <= 1.05, (
        f"synth_bass808(decay={decay}) 50 ms jump ratio={jump_ratio:.3f}x > 1.05x"
    )


# ---------------------------------------------------------------------------
# 4. meltysynth._Oscillator windowed-sinc interpolation & bounds safety
# ---------------------------------------------------------------------------


def _render_oscillator(
    data: list[float],
    *,
    loop_mode: LoopMode,
    pitch_ratio: float,
    n_out: int,
    start: int = 0,
    end: int | None = None,
    start_loop: int = 0,
    end_loop: int | None = None,
    block_size: int = 64,
) -> np.ndarray:
    synth = SimpleNamespace(sample_rate=SAMPLE_RATE)
    osc = _Oscillator(synth)  # type: ignore[arg-type]
    end_idx = len(data) if end is None else end
    end_loop_idx = len(data) if end_loop is None else end_loop
    osc.start(
        data=data,
        loop_mode=loop_mode,
        sample_rate=SAMPLE_RATE,
        start=start,
        end=end_idx,
        start_loop=start_loop,
        end_loop=end_loop_idx,
        root_key=60,
        coarse_tune=0,
        fine_tune=0,
        scale_tuning=100,
    )
    out: list[float] = []
    block = array("d", [0.0] * block_size)
    while len(out) < n_out:
        ok = osc.fill_block(block, pitch_ratio)
        if not ok:
            break
        out.extend(block)
    return np.asarray(out[:n_out], dtype=np.float64)


@pytest.mark.parametrize("loop_mode", [LoopMode.NO_LOOP, LoopMode.CONTINUOUS])
def test_meltysynth_oscillator_14khz_foldback_and_10khz_sfdr(
    loop_mode: LoopMode,
) -> None:
    """MeltySynth _Oscillator suppresses +12 st 14 kHz foldback <= -50 dBFS and 10 kHz SFDR >= 80 dB."""
    n = SAMPLE_RATE
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    # 14 kHz and 10 kHz have exact integer periods in 48000 samples (seamless for continuous loop)
    s14 = np.sin(2.0 * np.pi * 14000.0 * t).tolist()
    s10 = np.sin(2.0 * np.pi * 10000.0 * t).tolist()

    n_out = 16000
    for ratio in (2.0, 2.0 ** (11.7 / 12.0)):
        y14 = _render_oscillator(
            s14, loop_mode=loop_mode, pitch_ratio=ratio, n_out=n_out
        )
        fb_db = 20.0 * math.log10(float(np.max(np.abs(y14[2048:-2048]))) + 1e-15)
        assert fb_db <= -50.0, (
            f"MeltySynth ({loop_mode.name}, ratio={ratio:.4f}) 14 kHz foldback={fb_db:.2f} dBFS"
        )

        y10 = _render_oscillator(
            s10, loop_mode=loop_mode, pitch_ratio=ratio, n_out=n_out
        )
        sfdr_db = _measure_sfdr_db(y10, 10000.0 * ratio)
        assert sfdr_db >= 80.0, (
            f"MeltySynth ({loop_mode.name}, ratio={ratio:.4f}) 10 kHz SFDR={sfdr_db:.2f} dB"
        )


def test_meltysynth_oscillator_bounds_and_loop_wrap_safety() -> None:
    """No-loop and continuous oscillators never read out of bounds on tight buffers or tiny loops."""
    # Tight no-loop buffer (no SF2 46-sample zero padding)
    short_data = [math.sin(2.0 * math.pi * i / 16.0) for i in range(48)]
    y_no_loop = _render_oscillator(
        short_data,
        loop_mode=LoopMode.NO_LOOP,
        pitch_ratio=2.37,
        n_out=256,
        start=4,
        end=44,
    )
    assert y_no_loop.size > 0
    assert np.all(np.isfinite(y_no_loop))

    # Tiny continuous loop with pre-loop attack and high pitch ratio (> loop length wrap)
    loop_data = [math.sin(2.0 * math.pi * i / 8.0) for i in range(40)]
    y_loop = _render_oscillator(
        loop_data,
        loop_mode=LoopMode.CONTINUOUS,
        pitch_ratio=3.25,
        n_out=512,
        start=0,
        end=40,
        start_loop=16,
        end_loop=24,
    )
    assert y_loop.size == 512
    assert np.all(np.isfinite(y_loop))

    # Exact 1:1 fast path in continuous loop
    y_unity = _render_oscillator(
        loop_data,
        loop_mode=LoopMode.CONTINUOUS,
        pitch_ratio=1.0,
        n_out=128,
        start=0,
        end=40,
        start_loop=16,
        end_loop=24,
    )
    assert y_unity.size == 128
    assert np.allclose(y_unity[:16], loop_data[:16], atol=1e-12)
    assert np.allclose(y_unity[16:24], loop_data[16:24], atol=1e-12)
    assert np.allclose(y_unity[24:32], loop_data[16:24], atol=1e-12)


def test_meltysynth_biquad_filter_initializes_coefficients_when_inactive() -> None:
    """Fresh _BiQuadFilter must have _a0.._a4 initialized even when cutoff bypasses filtering."""
    from types import SimpleNamespace

    from vibewhl.instruments._vendor.meltysynth import _BiQuadFilter

    flt = _BiQuadFilter(SimpleNamespace(sample_rate=48000))  # type: ignore[arg-type]
    flt.clear_buffer()
    # Cutoff >= 0.499 * sample_rate leaves the filter inactive without calling set_coefficients().
    flt.set_low_pass_filter(24000.0, 1.0)
    assert flt._active is False
    for attr in ("_a0", "_a1", "_a2", "_a3", "_a4", "_x1", "_x2", "_y1", "_y2"):
        assert isinstance(getattr(flt, attr), float)
