"""Wave 6 consolidated verification tests (5 tasks; 52/62 total).

Covers audio integrity (finite output, determinism, zero block-boundary seams,
functional DSP behavior) and bounded peak memory / runtime across:
1. 49391f95 — Aquanode spectral FX bounded STFT intermediates (`aquanode_spectral.py`)
2. 04f0abde — Downspout spectral FX chunked/bounded STFT (`downspout_filters_spectral.py`)
3. b1c0e852 — Polyphonic pitch rendering lazy power masks & windowed ISTFT (`AudioPitchMap`)
4. cc3387a0 — Vocal formant shifting chunked float32 STFT (`formant_shift` & `vocal_doubler`)
5. f9c2a0b0 — `ZahnarztFX` chunked float32 STFT & fast resonance smoothing
"""

from __future__ import annotations

import gc
import math
import time
import tracemalloc

import numpy as np

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.dsp import (
    istft_stereo_f32,
    process_stft_chunks_f32,
    stft_stereo_f32,
)
from vibewhl.core.pitch_map import AudioPitchMap, PitchNote
from vibewhl.fx.aquanode_spectral import SpecDiff, SpectralCompress, SpectralResolve
from vibewhl.fx.downspout_filters_spectral import InterleaverFX, PrismFX, SinevoxFX
from vibewhl.fx.swtd_fx_dynamics_drive import ZahnarztFX
from vibewhl.fx.vocal_dsp import formant_shift, vocal_doubler


def _make_sine_buffer(
    freq_hz: float, duration_sec: float, amp: float = 0.35
) -> AudioBuffer:
    n = round(duration_sec * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
    sig = (amp * np.sin(2.0 * math.pi * freq_hz * t)).astype(np.float32)
    return AudioBuffer(np.vstack([sig, sig]))


def _make_rich_stereo_buffer(duration_sec: float, seed: int = 42) -> AudioBuffer:
    n = round(duration_sec * SAMPLE_RATE)
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
    tone_l = 0.25 * np.sin(2.0 * math.pi * 220.0 * t) + 0.12 * np.sin(
        2.0 * math.pi * 1320.0 * t
    )
    tone_r = 0.25 * np.sin(2.0 * math.pi * 220.0 * t + 0.3) + 0.12 * np.sin(
        2.0 * math.pi * 1760.0 * t
    )
    noise = rng.standard_normal((2, n)) * 0.05
    data = np.vstack([tone_l + noise[0], tone_r + noise[1]]).astype(np.float32)
    return AudioBuffer(data)


def _measure_peak_mib(fn) -> tuple[AudioBuffer, float, float]:
    gc.collect()
    tracemalloc.start()
    t0 = time.perf_counter()
    out = fn()
    elapsed = time.perf_counter() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return out, peak_bytes / (1024.0 * 1024.0), elapsed


def _max_boundary_jump_ratio(
    sig: np.ndarray, hop: int, chunk_frames: int = 256
) -> float:
    """Compare max first-difference around chunk boundaries against interior median."""
    n = sig.shape[1]
    diffs = np.abs(np.diff(sig, axis=1))
    interior_med = float(np.median(diffs[:, 2048 : n - 2048])) + 1e-7
    boundary_max = 0.0
    stride = chunk_frames * hop
    for pos in range(stride, n - 2048, stride):
        lo = max(0, pos - 64)
        hi = min(diffs.shape[1], pos + 64)
        boundary_max = max(boundary_max, float(np.max(diffs[:, lo:hi])))
    return boundary_max / interior_med


# ------------------------------------------------------------------ Shared streaming STFT


def test_process_stft_chunks_matches_full_stft_identity() -> None:
    """Chunked STFT/ISTFT identity reconstruction matches full-buffer stft/istft."""
    buf = _make_rich_stereo_buffer(3.0, seed=7)
    spec, fft = stft_stereo_f32(buf.data, n_fft=1024, hop=256, zero_pad=2)
    ref = istft_stereo_f32(spec, buf.num_samples, fft, hop=256)
    chunked = process_stft_chunks_f32(
        buf.data,
        lambda s, _st, _nf, _f, _h: s,
        n_fft=1024,
        hop=256,
        chunk_frames=64,
        zero_pad=2,
    )
    assert chunked.shape == ref.shape
    assert np.all(np.isfinite(chunked))
    assert float(np.max(np.abs(chunked - ref))) < 1e-5


# ------------------------------------------------------------------ Task 1: Aquanode spectral FX


def test_task1_aquanode_spectral_bounded_memory_and_integrity() -> None:
    """SpectralCompress, SpectralResolve, and SpecDiff run cleanly with bounded memory and no seams."""
    # Warm up JIT kernels on a tiny buffer
    warm = _make_rich_stereo_buffer(0.25, seed=1)
    for fx in (SpectralCompress(), SpectralResolve(), SpecDiff()):
        _ = fx(warm)

    # 10s stereo buffer (~3.66 MiB input); previously peaked at 135-223 MiB
    buf10 = _make_rich_stereo_buffer(10.0, seed=11)
    sine3 = _make_sine_buffer(440.0, 3.0)

    for fx_cls, kwargs in (
        (SpectralCompress, {"threshold_db": -24.0, "ratio": 4.0}),
        (SpectralResolve, {"sharpness": 0.65, "tonal_balance": 0.6}),
        (SpecDiff, {"sensitivity": 1.2}),
    ):
        fx = fx_cls(**kwargs)
        out1, peak_mib, _ = _measure_peak_mib(lambda _fx=fx: _fx(buf10))
        out2 = fx(buf10)
        assert out1.shape == buf10.shape
        assert np.all(np.isfinite(out1.data))
        assert np.array_equal(out1.data, out2.data), (
            f"{fx_cls.__name__} not deterministic"
        )
        assert peak_mib < 65.0, (
            f"{fx_cls.__name__} peak memory {peak_mib:.1f} MiB exceeded 65 MiB budget"
        )

        # Verify seamless chunk boundaries on a steady 440 Hz sine (multiple 256-frame chunks)
        sine_out = fx(sine3)
        assert np.all(np.isfinite(sine_out.data))
        ratio = _max_boundary_jump_ratio(sine_out.data, hop=256, chunk_frames=256)
        assert ratio < 5.0, f"{fx_cls.__name__} chunk boundary seam ratio={ratio:.2f}"

    # External sidechain path for SpectralCompress
    sc = _make_sine_buffer(1000.0, 3.0, amp=0.5)
    sc_out = SpectralCompress(threshold_db=-30.0, ratio=6.0).process(
        sine3, sidechain=sc
    )
    assert sc_out.shape == sine3.shape
    assert np.all(np.isfinite(sc_out.data))


# ------------------------------------------------------------------ Task 2: Downspout spectral FX


def test_task2_downspout_spectral_bounded_memory_and_integrity() -> None:
    """InterleaverFX, PrismFX, and SinevoxFX run in bounded memory with seamless boundaries."""
    warm = _make_rich_stereo_buffer(0.25, seed=2)
    for fx in (InterleaverFX(), PrismFX(), SinevoxFX()):
        _ = fx(warm)

    # 15s stereo buffer (~5.5 MiB input); previously peaked at >180 MiB (354-399 MiB on 30s)
    buf15 = _make_rich_stereo_buffer(15.0, seed=22)
    sine3 = _make_sine_buffer(440.0, 3.0)

    for fx_cls, kwargs in (
        (InterleaverFX, {"group_size": 2, "depth": 0.85, "mix": 1.0}),
        (PrismFX, {"dispersion": 0.65, "tilt_db": 2.0, "mix": 1.0}),
        (SinevoxFX, {"partials": 16, "threshold_db": -48.0, "mix": 1.0}),
    ):
        fx = fx_cls(**kwargs)
        out1, peak_mib, _ = _measure_peak_mib(lambda _fx=fx: _fx(buf15))
        out2 = fx(buf15)
        assert out1.shape == buf15.shape
        assert np.all(np.isfinite(out1.data))
        assert np.array_equal(out1.data, out2.data), (
            f"{fx_cls.__name__} not deterministic"
        )
        assert peak_mib < 65.0, (
            f"{fx_cls.__name__} peak memory {peak_mib:.1f} MiB exceeded 65 MiB budget"
        )

        # Verify seamless chunk boundaries on steady tone
        sine_out = fx(sine3)
        assert np.all(np.isfinite(sine_out.data))
        ratio = _max_boundary_jump_ratio(sine_out.data, hop=256, chunk_frames=256)
        assert ratio < 5.0, f"{fx_cls.__name__} chunk boundary seam ratio={ratio:.2f}"


# ------------------------------------------------------------------ Task 3: AudioPitchMap polyphonic


def test_task3_polyphonic_pitch_map_lazy_masks_and_windowed_istft() -> None:
    """Polyphonic AudioPitchMap renders many notes with bounded memory and accurate pitch edit."""
    # Build a 10s stereo chord clip with 90 detected notes where only 2 are edited
    dur = 10.0
    n = round(dur * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
    sig = (
        0.25 * np.sin(2.0 * math.pi * 261.63 * t)
        + 0.25 * np.sin(2.0 * math.pi * 329.63 * t)
        + 0.25 * np.sin(2.0 * math.pi * 392.00 * t)
    ).astype(np.float32)
    buf = AudioBuffer(np.vstack([sig, sig]))

    notes: list[PitchNote] = []
    for i in range(90):
        t0 = (i // 3) * (dur / 30.0)
        t1 = min(dur, t0 + (dur / 30.0) * 0.9)
        midi = (60.0, 64.0, 67.0)[i % 3]
        shift = 2.0 if i in (10, 45) else 0.0
        notes.append(
            PitchNote(
                start_sec=t0,
                end_sec=t1,
                detected_midi=midi,
                confidence=0.95,
                pitch_shift_semitones=shift,
                voice_id=i % 3,
            )
        )
    pmap = AudioPitchMap(notes=notes, sample_rate=SAMPLE_RATE, mode="polyphonic")

    out, peak_mib, elapsed = _measure_peak_mib(lambda: pmap.render(buf))
    assert out.shape == buf.shape
    assert np.all(np.isfinite(out.data))
    # Previously 90 full-clip float64 note_powers alone would exceed ~1.4 GiB on 10s
    assert peak_mib < 160.0, (
        f"Polyphonic render peak {peak_mib:.1f} MiB exceeded budget"
    )
    assert elapsed < 10.0, f"Polyphonic render took {elapsed:.2f}s (expected < 10s)"

    # Verify untouched regions stay closely aligned with input and edited region changes
    untouched_diff = float(
        np.sqrt(np.mean((out.data[:, 1000:5000] - buf.data[:, 1000:5000]) ** 2))
    )
    assert untouched_diff < 0.05

    e_s0 = round(notes[10].start_sec * SAMPLE_RATE) + 512
    e_s1 = round(notes[10].end_sec * SAMPLE_RATE) - 512
    edited_diff = float(
        np.sqrt(np.mean((out.data[:, e_s0:e_s1] - buf.data[:, e_s0:e_s1]) ** 2))
    )
    assert edited_diff > 0.01, "Edited polyphonic note did not alter target span"


# ------------------------------------------------------------------ Task 4: formant_shift & vocal_doubler


def test_task4_formant_shift_and_vocal_doubler_bounded_memory() -> None:
    """formant_shift and vocal_doubler run in bounded float32 chunks with seamless output."""
    buf15 = _make_rich_stereo_buffer(15.0, seed=44)
    out_fmt, peak_fmt, _ = _measure_peak_mib(
        lambda: formant_shift(buf15, semitones=4.0, mix=1.0)
    )
    assert out_fmt.shape == buf15.shape
    assert np.all(np.isfinite(out_fmt.data))
    # Previously ~145+ MiB on 15s (~291 MiB on 30s)
    assert peak_fmt < 65.0, f"formant_shift peak {peak_fmt:.1f} MiB exceeded 65 MiB"

    out_dbl, peak_dbl, _ = _measure_peak_mib(
        lambda: vocal_doubler(buf15, voices=2, formant_offset=2.5, mix=0.5)
    )
    assert out_dbl.shape == buf15.shape
    assert np.all(np.isfinite(out_dbl.data))
    assert peak_dbl < 85.0, f"vocal_doubler peak {peak_dbl:.1f} MiB exceeded 85 MiB"

    # Verify seamless chunk boundaries on steady harmonic tone
    sine3 = _make_sine_buffer(220.0, 3.0)
    fmt_sine = formant_shift(sine3, semitones=3.0, mix=1.0)
    assert np.all(np.isfinite(fmt_sine.data))
    ratio = _max_boundary_jump_ratio(fmt_sine.data, hop=512, chunk_frames=128)
    assert ratio < 5.0, f"formant_shift chunk boundary seam ratio={ratio:.2f}"


# ------------------------------------------------------------------ Task 5: ZahnarztFX


def test_task5_zahnarzt_chunked_fast_resonance_suppression() -> None:
    """ZahnarztFX suppresses narrowband resonances with low memory, low latency, and no seams."""
    warm = _make_rich_stereo_buffer(0.25, seed=5)
    _ = ZahnarztFX()(warm)

    # 15s stereo buffer (~5.5 MiB input); previously ~275+ MiB (~550 MiB / 7.2s on 30s)
    buf15 = _make_rich_stereo_buffer(15.0, seed=55)
    fx = ZahnarztFX(depth=0.65, sharpness=0.7, flow_hz=200.0, fhigh_hz=12000.0)
    out15, peak_mib, elapsed = _measure_peak_mib(lambda: fx(buf15))
    assert out15.shape == buf15.shape
    assert np.all(np.isfinite(out15.data))
    assert peak_mib < 65.0, f"ZahnarztFX peak {peak_mib:.1f} MiB exceeded 65 MiB"
    assert elapsed < 3.0, (
        f"ZahnarztFX took {elapsed:.2f}s on 15s stereo (expected < 3s)"
    )

    # Functional resonance suppression check: broadband noise + strong 3 kHz resonance peak
    n = 2 * SAMPLE_RATE
    rng = np.random.default_rng(99)
    t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
    noise = rng.standard_normal((2, n)) * 0.04
    res = 0.35 * np.sin(2.0 * math.pi * 3000.0 * t)
    resonant_buf = AudioBuffer((noise + res[np.newaxis, :]).astype(np.float32))
    suppressed = ZahnarztFX(depth=0.8, sharpness=0.7, flow_hz=500.0, fhigh_hz=10000.0)(
        resonant_buf
    )

    # Measure 3 kHz bin energy reduction in steady interior
    sl = slice(SAMPLE_RATE // 2, n - SAMPLE_RATE // 4)
    in_fft = np.abs(np.fft.rfft(resonant_buf.data[0, sl]))
    out_fft = np.abs(np.fft.rfft(suppressed.data[0, sl]))
    freqs = np.fft.rfftfreq(in_fft.size * 2 - 2, d=1.0 / float(SAMPLE_RATE))
    res_band = (freqs >= 2950.0) & (freqs <= 3050.0)
    reduction_db = 20.0 * math.log10(
        (float(np.max(out_fft[res_band])) + 1e-12)
        / (float(np.max(in_fft[res_band])) + 1e-12)
    )
    assert reduction_db < -6.0, (
        f"Expected >6 dB resonance attenuation at 3 kHz, got {reduction_db:.2f} dB"
    )

    # Verify seamless chunk boundaries on steady 3 kHz tone
    sine3 = _make_sine_buffer(3000.0, 3.0)
    z_sine = fx(sine3)
    ratio = _max_boundary_jump_ratio(z_sine.data, hop=256, chunk_frames=256)
    assert ratio < 5.0, f"ZahnarztFX chunk boundary seam ratio={ratio:.2f}"
