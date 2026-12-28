"""Wave 4 (Render Speed & Latency — loop 6YlSlR0SxfI) regression & parity tests."""

from __future__ import annotations

import ast
import inspect
import tracemalloc
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.dsp import istft_f32, stft_f32
from vibewhl.core.timeline import NoteEvent, Timeline


def _make_sine_buf(
    freq_hz: float = 220.0,
    dur_s: float = 1.0,
    amp: float = 0.5,
    sr: int = SAMPLE_RATE,
) -> AudioBuffer:
    n = round(dur_s * sr)
    t = np.arange(n, dtype=np.float32) / np.float32(sr)
    sig = np.float32(amp) * np.sin(np.float32(2.0 * np.pi * freq_hz) * t)
    return AudioBuffer(np.stack([sig, sig]), sample_rate=sr)


# ---------------------------------------------------------------------------
# Task 1: Shared chunked float32 STFT helpers & spectral FX migration
# ---------------------------------------------------------------------------


def test_task1_stft_f32_roundtrip_and_scipy_scaling() -> None:
    rng = np.random.default_rng(123)
    n = 16384
    x = rng.standard_normal((3, n)).astype(np.float32) * np.float32(0.25)

    for scipy_scaling in (False, True):
        for zero_pad in (1, 2):
            Z, fft_sz = stft_f32(
                x,
                n_fft=1024,
                hop=256,
                zero_pad=zero_pad,
                scipy_scaling=scipy_scaling,
            )
            assert Z.dtype == np.complex64
            assert Z.shape[0] == 3
            assert Z.shape[2] == (1024 * zero_pad) // 2 + 1
            rec = istft_f32(
                Z,
                n,
                fft_sz,
                hop=256,
                scipy_scaling=scipy_scaling,
            )
            assert rec.dtype == np.float32
            assert rec.shape == (3, n)
            # Interior away from boundary edges reconstructs accurately
            err = float(np.max(np.abs(rec[:, 1024:-1024] - x[:, 1024:-1024])))
            assert err < 1e-4, (
                f"roundtrip err={err} (scipy={scipy_scaling}, zp={zero_pad})"
            )


def test_task1_spectral_fx_smoke_and_finiteness() -> None:
    from vibewhl.fx.restoration import de_reverb, spectral_denoise
    from vibewhl.fx.spectral_dynamics import spectral_sidechain_duck

    buf = _make_sine_buf(440.0, dur_s=0.6, amp=0.4)
    key = _make_sine_buf(440.0, dur_s=0.6, amp=0.6)

    out_dn = spectral_denoise(buf, reduction_db=12.0)
    out_dr = de_reverb(buf, amount=0.5)
    out_sd = spectral_sidechain_duck(buf, sidechain=key, threshold_db=-30.0)

    for res in (out_dn, out_dr, out_sd):
        assert res.shape == buf.shape
        assert np.all(np.isfinite(res.data))
    # Sidechain ducking on identical 440 Hz key must reduce RMS
    assert out_sd.rms_dbfs() < buf.rms_dbfs() - 1.0


# ---------------------------------------------------------------------------
# Task 2: Master bus redundant limiter, scan, and LUFS pass elimination
# ---------------------------------------------------------------------------


def test_task2_master_bus_eliminates_redundant_lufs_and_peak_scans() -> None:
    from vibewhl.core import _loudness as loudness_mod
    from vibewhl.core import dsp as dsp_mod
    from vibewhl.fx.master import master_bus

    # Moderately loud stereo mix that does not saturate the limiter
    buf = _make_sine_buf(330.0, dur_s=1.0, amp=0.18)

    lufs_calls = 0
    orig_lufs = loudness_mod.measure_integrated_lufs_array

    def _count_lufs(*args: object, **kwargs: object) -> float:
        nonlocal lufs_calls
        lufs_calls += 1
        return orig_lufs(*args, **kwargs)  # type: ignore[arg-type]

    tp_calls = 0
    orig_tp = dsp_mod.measure_true_peak_dbtp

    def _count_tp(*args: object, **kwargs: object) -> float:
        nonlocal tp_calls
        tp_calls += 1
        return orig_tp(*args, **kwargs)  # type: ignore[arg-type]

    with (
        patch.object(
            loudness_mod, "measure_integrated_lufs_array", side_effect=_count_lufs
        ),
        patch.object(dsp_mod, "measure_true_peak_dbtp", side_effect=_count_tp),
    ):
        out = master_bus(buf, target_lufs=-14.0, ceiling_dbtp=-1.0)

    assert out.shape == buf.shape
    assert np.all(np.isfinite(out.data))
    # Analytic post-trim LUFS tracking keeps LUFS scans bounded (<= 2)
    assert lufs_calls <= 2, f"Expected <= 2 LUFS scans, got {lufs_calls}"
    # True-peak scan skips throwaway 4x pre-scan when not needed
    assert tp_calls <= 2, f"Expected <= 2 true-peak scans, got {tp_calls}"
    # True peak must still obey ceiling
    final_tp = orig_tp(out, oversample=4)
    assert final_tp <= -0.8


# ---------------------------------------------------------------------------
# Task 3: Bounded pitch-shift resampling in SFZInstrument & SampleInstrument
# ---------------------------------------------------------------------------


def test_task3_bounded_pitch_resample_parity_and_prefix_growth() -> None:
    from vibewhl.instruments.sampler import SampleInstrument, _pitch_resample_stereo

    long_buf = _make_sine_buf(261.63, dur_s=4.0, amp=0.5)
    full = _pitch_resample_stereo(long_buf.data, 5.0)
    bounded = _pitch_resample_stereo(long_buf.data, 5.0, max_output_frames=12000)

    assert bounded.shape[1] < full.shape[1] // 2
    assert bounded.shape[1] >= 12000
    err = float(np.max(np.abs(bounded[:, :11800] - full[:, :11800])))
    assert err < 1e-4, f"Bounded resample diverged from full: max_err={err}"

    # Verify SampleInstrument caches bounded prefix and grows on longer note
    inst = SampleInstrument(long_buf, root_note=60, release_s=0.05)
    tl = Timeline(bpm=120.0)
    short_out = inst.render(
        [NoteEvent(pitch=65, start_beat=0.0, duration_beats=0.25)], timeline=tl
    )
    assert short_out.num_samples > 0
    cached_short = next(iter(inst._pitch_cache.values()))
    assert cached_short.shape[1] < full.shape[1]

    long_out = inst.render(
        [NoteEvent(pitch=65, start_beat=0.0, duration_beats=4.0)], timeline=tl
    )
    assert long_out.num_samples > short_out.num_samples
    cached_grown = next(iter(inst._pitch_cache.values()))
    assert cached_grown.shape[1] > cached_short.shape[1]


# ---------------------------------------------------------------------------
# Task 4: Faust high-SR polyphony routing & coarse block size
# ---------------------------------------------------------------------------


def test_task4_faust_high_sr_routes_chord_to_mono_lanes_with_coarse_block() -> None:
    from vibewhl.instruments.faust_synths import Synth

    synth = Synth("supersaw", num_voices=16, oversample=4)
    tl = Timeline(bpm=120.0)
    notes = [
        NoteEvent(pitch=p, start_beat=0.0, duration_beats=1.0, velocity=100)
        for p in (60, 64, 67, 71)
    ]

    seen_coarse: list[bool] = []
    orig_expr = synth._render_expressive_lanes

    def _spy_expr(*args: object, **kwargs: object) -> np.ndarray:
        seen_coarse.append(bool(kwargs.get("use_coarse_block", False)))
        return orig_expr(*args, **kwargs)  # type: ignore[arg-type]

    with patch.object(synth, "_render_expressive_lanes", side_effect=_spy_expr):
        out = synth.render(notes, timeline=tl, duration_beats=1.5)

    assert seen_coarse == [True], (
        f"Expected coarse mono-lane dispatch, got {seen_coarse}"
    )
    assert out.num_samples > 0
    assert np.all(np.isfinite(out.data))
    assert out.peak_dbfs() > -40.0


# ---------------------------------------------------------------------------
# Task 5: Batched DrumSynth metallic bank & drumsynth scalar dt fast path
# ---------------------------------------------------------------------------


def test_task5_drum_synth_metallic_cache_and_osc_wave_scalar_dt() -> None:
    from vibewhl.instruments.drum_synth import DrumSynth, ds_patch
    from vibewhl.instruments.drumsynth import _osc_wave

    # 1. drumsynth._osc_wave scalar dt vs array dt parity
    n = 4096
    t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
    freq = 1760.0
    phase = 2.0 * np.pi * freq * t
    dt_val = freq / float(SAMPLE_RATE)
    dt_arr = np.full(n, dt_val, dtype=np.float64)
    for wtype in (2, 3, 4):
        y_scalar = _osc_wave(phase, wtype, dt=dt_val)
        y_array = _osc_wave(phase, wtype, dt=dt_arr)
        err = float(np.max(np.abs(y_scalar - y_array)))
        assert err < 1e-5, f"wave_type={wtype} scalar vs array dt err={err}"

    # 2. DrumSynth hat renders repeated hits using cached metallic bank
    kit = DrumSynth(patches={42: ds_patch("hat", decay_ms=120.0)})
    tl = Timeline(bpm=120.0)
    notes = [
        NoteEvent(pitch=42, start_beat=i * 0.25, duration_beats=0.2, velocity=100)
        for i in range(8)
    ]
    out = kit.render(notes, timeline=tl)
    assert out.num_samples > 0
    assert np.all(np.isfinite(out.data))
    assert out.peak_dbfs() > -30.0


# ---------------------------------------------------------------------------
# Task 6: Bounded float32 modal decay in downspout_physical_drums
# ---------------------------------------------------------------------------


def test_task6_modal_strike_float32_and_decay_horizon_parity() -> None:
    from vibewhl.instruments.downspout_physical_drums import _modal_strike

    n_samples = SAMPLE_RATE * 2  # 2 seconds
    ratios = (1.0, 2.76, 5.40, 8.93)
    decays = (0.35, 0.08, 0.03, 0.015)
    amps = (1.0, 0.5, 0.25, 0.1)

    sig = _modal_strike(
        220.0,
        n_samples,
        ratios,
        decays,
        amps,
        strike_noise=0.0,
        rng=np.random.default_rng(7),
    )
    assert sig.dtype == np.float32
    assert sig.shape == (n_samples,)

    # Reference full-length float64 calculation
    t = np.arange(n_samples, dtype=np.float64) / float(SAMPLE_RATE)
    ref = np.zeros(n_samples, dtype=np.float64)
    for r, d_s, a in zip(ratios, decays, amps, strict=True):
        ref += a * np.sin(2.0 * np.pi * (220.0 * r) * t) * np.exp(-t / d_s)

    err = float(np.max(np.abs(sig.astype(np.float64) - ref)))
    assert err < 2e-4, f"Modal strike parity error too large: {err}"


# ---------------------------------------------------------------------------
# Task 7: Auto-sampler signature hoisting & bounded ThreadPoolExecutor
# ---------------------------------------------------------------------------


def test_task7_autosampler_hoists_signature_and_matches_parallel_vs_serial(
    tmp_path: Path,
) -> None:
    from vibewhl.core.errors import ParameterValidationError
    from vibewhl.instruments.autosampler import AutoSampleConfig, auto_sample

    with pytest.raises(ParameterValidationError):
        AutoSampleConfig(max_workers=0)
    with pytest.raises(ParameterValidationError):
        AutoSampleConfig(max_workers=True)  # type: ignore[arg-type]

    class _FastSynth:
        _thread_safe = True

        def render(
            self,
            notes: list[NoteEvent],
            *,
            timeline: Timeline | None = None,
            total_samples: int = 4800,
        ) -> AudioBuffer:
            n = notes[0]
            freq = 440.0 * (2.0 ** ((n.pitch - 69) / 12.0))
            t = np.arange(total_samples, dtype=np.float32) / np.float32(SAMPLE_RATE)
            amp = np.float32(n.velocity / 127.0 * 0.5)
            s = amp * np.sin(np.float32(2.0 * np.pi * freq) * t)
            return AudioBuffer(np.stack([s, s]))

    inst = _FastSynth()
    sig_calls = 0
    orig_sig = inspect.signature

    def _count_sig(*args: object, **kwargs: object) -> inspect.Signature:
        nonlocal sig_calls
        sig_calls += 1
        return orig_sig(*args, **kwargs)  # type: ignore[arg-type]

    cfg_serial = AutoSampleConfig(
        low_note=60,
        high_note=72,
        note_step=6,
        velocity_layers=(64, 112),
        note_duration_s=0.1,
        tail_s=0.05,
        normalize_peak_db=-1.0,
        max_workers=1,
    )
    cfg_par = AutoSampleConfig(
        low_note=60,
        high_note=72,
        note_step=6,
        velocity_layers=(64, 112),
        note_duration_s=0.1,
        tail_s=0.05,
        normalize_peak_db=-1.0,
        max_workers=2,
    )

    with patch(
        "vibewhl.instruments.autosampler.inspect.signature", side_effect=_count_sig
    ):
        res1 = auto_sample(inst, tmp_path / "serial", cfg_serial)
    assert sig_calls == 1, f"Expected 1 inspect.signature call, got {sig_calls}"

    res2 = auto_sample(inst, tmp_path / "parallel", cfg_par)
    assert len(res1.sample_paths) == len(res2.sample_paths) == 6
    assert [p.name for p in res1.sample_paths] == [p.name for p in res2.sample_paths]
    for p1, p2 in zip(res1.sample_paths, res2.sample_paths, strict=True):
        b1 = AudioBuffer.load_wav(p1)
        b2 = AudioBuffer.load_wav(p2)
        assert float(np.max(np.abs(b1.data - b2.data))) < 1e-5


# ---------------------------------------------------------------------------
# Task 8: Vocal DSP sparse Hann CDF, native YIN-Viterbi F0, zero librosa
# ---------------------------------------------------------------------------


def test_task8_vocal_dsp_no_librosa_sparse_crossfade_and_yin_f0() -> None:
    import vibewhl.fx.vocal_dsp as vocal_mod

    # 1. Zero librosa imports in vocal_dsp.py AST
    src_text = Path(vocal_mod.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src_text)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("librosa")
        elif isinstance(node, ast.ImportFrom):
            assert not (node.module or "").startswith("librosa")

    # 2. Sparse Hann CDF crossfade matches dense np.convolve exactly
    n = 4800
    hop = 256
    voiced = np.array(
        [False, True, True, True, False, False, True, True, False], dtype=bool
    )
    sparse = vocal_mod._voiced_crossfade_mask(voiced, n, hop, crossfade_ms=10.0)

    # Dense reference matching original rint-indexed Hann convolution
    frame_idx = np.clip(
        np.rint(np.arange(n, dtype=np.float64) / float(hop)).astype(np.int64),
        0,
        len(voiced) - 1,
    )
    raw = voiced[frame_idx].astype(np.float64)
    xf_len = max(3, round(10.0 * 1e-3 * SAMPLE_RATE) | 1)
    k = np.hanning(xf_len + 2)[1:-1]
    k /= np.sum(k)
    dense = np.clip(np.convolve(raw, k, mode="same"), 0.0, 1.0)
    assert float(np.max(np.abs(sparse - dense))) < 1e-6

    # 3. Native YIN-Viterbi tracks a 220 Hz -> 330 Hz stepped sine cleanly
    sr = SAMPLE_RATE
    half = sr // 2
    t1 = np.arange(half, dtype=np.float64) / sr
    t2 = np.arange(half, dtype=np.float64) / sr
    mono = np.concatenate(
        [0.4 * np.sin(2.0 * np.pi * 220.0 * t1), 0.4 * np.sin(2.0 * np.pi * 330.0 * t2)]
    )
    f0, vf = vocal_mod._track_f0_downsampled(
        mono,
        n_fft=2048,
        hop_length=256,
        n_frames=1 + len(mono) // 256,
        fmin=80.0,
        fmax=600.0,
    )
    mid1 = len(f0) // 4
    mid2 = (3 * len(f0)) // 4
    assert vf[mid1] and abs(f0[mid1] - 220.0) / 220.0 < 0.015
    assert vf[mid2] and abs(f0[mid2] - 330.0) / 330.0 < 0.015


# ---------------------------------------------------------------------------
# Task 9: Fast 1D HPSS median & scratch reuse in stems.py
# ---------------------------------------------------------------------------


def test_task9_stems_median_parity_and_energy_conservation() -> None:
    from scipy.ndimage import median_filter

    from vibewhl.core.stems import _dsp_separate_stems, _median_filter_1d_axis1_f32

    rng = np.random.default_rng(99)
    x = rng.random((64, 128)).astype(np.float32)
    fast = _median_filter_1d_axis1_f32(x, 9)
    ref = median_filter(x, size=(1, 9), mode="reflect")
    assert float(np.max(np.abs(fast - ref))) < 1e-6

    buf = _make_sine_buf(300.0, dur_s=1.0, amp=0.4)
    for mode in ("2stem", "4stem", "6stem"):
        res = _dsp_separate_stems(buf, mode=mode)  # type: ignore[arg-type]
        acc = np.zeros_like(buf.data)
        for st in res.stems.values():
            acc += st.data
        assert float(np.max(np.abs(acc - buf.data))) <= 1e-6


# ---------------------------------------------------------------------------
# Task 10: Creative media octaver & bbd_delay bounded memory & stability
# ---------------------------------------------------------------------------


def test_task10_creative_media_octaver_and_bbd_delay_low_memory() -> None:
    from vibewhl.fx.creative_media import bbd_delay, octaver

    # Warm up JIT compilation before measuring runtime allocations
    warm = _make_sine_buf(220.0, dur_s=0.1, amp=0.5)
    octaver(warm, sub1_level=0.6, sub2_level=0.2, up1_level=0.3, mix=1.0)
    bbd_delay(warm, delay_ms=240.0, feedback=0.45, clock_noise=0.002, mix=0.5)

    buf = _make_sine_buf(220.0, dur_s=5.0, amp=0.5)

    tracemalloc.start()
    tracemalloc.reset_peak()
    out_oct = octaver(buf, sub1_level=0.6, sub2_level=0.2, up1_level=0.3, mix=1.0)
    _, peak_oct = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert out_oct.shape == buf.shape
    assert np.all(np.isfinite(out_oct.data))
    assert peak_oct < 45 * 1024 * 1024, (
        f"octaver 5s peak {peak_oct / (1024**2):.1f} MiB"
    )

    tracemalloc.start()
    tracemalloc.reset_peak()
    out_bbd = bbd_delay(buf, delay_ms=240.0, feedback=0.45, clock_noise=0.002, mix=0.5)
    _, peak_bbd = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert out_bbd.shape == buf.shape
    assert np.all(np.isfinite(out_bbd.data))
    assert peak_bbd < 45 * 1024 * 1024, (
        f"bbd_delay 5s peak {peak_bbd / (1024**2):.1f} MiB"
    )


# ---------------------------------------------------------------------------
# Task 11: Session.compare_ab single-pass analysis reuse & skip true-peak
# ---------------------------------------------------------------------------


def test_task11_session_compare_ab_reuses_reports_and_skips_true_peak() -> None:
    from vibewhl.assembly.session import Session
    from vibewhl.core import analysis as analysis_mod
    from vibewhl.core import dsp as dsp_mod

    mix = _make_sine_buf(440.0, dur_s=1.0, amp=0.4)
    ref = _make_sine_buf(440.0, dur_s=1.0, amp=0.2)
    sess = Session(bpm=120.0)

    ab_calls = 0
    orig_ab = analysis_mod._analyze_ab_metrics

    def _count_ab(*args: object, **kwargs: object) -> object:
        nonlocal ab_calls
        ab_calls += 1
        return orig_ab(*args, **kwargs)  # type: ignore[arg-type]

    analyze_calls = 0
    orig_analyze = analysis_mod.analyze_audio

    def _count_analyze(*args: object, **kwargs: object) -> object:
        nonlocal analyze_calls
        analyze_calls += 1
        return orig_analyze(*args, **kwargs)  # type: ignore[arg-type]

    tp_calls = 0
    orig_tp = dsp_mod.measure_true_peak_dbtp

    def _count_tp(*args: object, **kwargs: object) -> float:
        nonlocal tp_calls
        tp_calls += 1
        return orig_tp(*args, **kwargs)  # type: ignore[arg-type]

    with (
        patch.object(analysis_mod, "_analyze_ab_metrics", side_effect=_count_ab),
        patch.object(analysis_mod, "analyze_audio", side_effect=_count_analyze),
        patch.object(dsp_mod, "measure_true_peak_dbtp", side_effect=_count_tp),
    ):
        ab = sess.compare_ab(mix, reference=ref, match_loudness=True)

    assert ab_calls == 2, f"Expected 2 _analyze_ab_metrics calls, got {ab_calls}"
    assert analyze_calls == 0, (
        f"Expected 0 full analyze_audio calls, got {analyze_calls}"
    )
    assert tp_calls == 0, f"Expected 0 true-peak scans in compare_ab, got {tp_calls}"
    assert ab.loudness_matched is True
    assert abs(ab.gain_offset_db - 6.02) < 0.2
    assert ab.comparison.target_label == "reference_buffer"
    assert abs(ab.comparison.integrated_lufs_delta) < 0.05
