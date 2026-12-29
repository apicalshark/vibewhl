"""Wave 4 of 7 (9 tasks): Mastering, Dynamics, ADAA1 Nonlinear FX & Studio Audio Quality."""

from __future__ import annotations

import numpy as np
import pytest
import soxr

from vibewhl.core._loudness import measure_true_peak_dbtp_array
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.delivery import (
    DELIVERY_PRESETS,
    analyze_all_loudness_penalties,
    analyze_loudness_penalty,
)
from vibewhl.core.dsp import (
    _adaa1_eval,
    _f1_log_cosh,
    _measure_integrated_lufs,
    adaa1_abs,
    adaa1_asym_tanh,
    adaa1_hard_clip,
    adaa1_sin_fold,
    adaa1_spline_fold,
    adaa1_tanh,
    measure_true_peak_dbtp,
)
from vibewhl.fx._dynamics import StereoCompressor
from vibewhl.fx.aquanode_mod_dynamics import ClipPreserve, SplineFolder, TapeStop
from vibewhl.fx.control_room import apply_binaural_crossfeed
from vibewhl.fx.effects import tape_stop
from vibewhl.fx.master import master_bus


def _sine_buf(
    freq_hz: float,
    dur_sec: float = 1.0,
    amp: float = 0.5,
    *,
    left_scale: float = 1.0,
    right_scale: float = 1.0,
    phase: float = 0.0,
) -> AudioBuffer:
    n = round(dur_sec * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
    sig = amp * np.sin(2.0 * np.pi * freq_hz * t + phase)
    data = np.vstack(
        [(sig * left_scale).astype(np.float32), (sig * right_scale).astype(np.float32)]
    )
    return AudioBuffer(data)


def _rich_stereo_mix(dur_sec: float = 2.0, seed: int = 7) -> AudioBuffer:
    rng = np.random.default_rng(seed)
    n = round(dur_sec * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
    bass = 0.25 * np.sin(2.0 * np.pi * 65.0 * t)
    chord = (
        0.14 * np.sin(2.0 * np.pi * 261.63 * t)
        + 0.12 * np.sin(2.0 * np.pi * 329.63 * t)
        + 0.10 * np.sin(2.0 * np.pi * 392.0 * t)
    )
    env = 0.5 + 0.5 * np.sin(2.0 * np.pi * 2.0 * t)
    noise_l = 0.06 * rng.standard_normal(n)
    noise_r = 0.06 * rng.standard_normal(n)
    left = (bass + chord * env + noise_l).astype(np.float32)
    right = (bass + chord * env + noise_r).astype(np.float32)
    return AudioBuffer(np.vstack([left, right]))


# ---------------------------------------------------------------------------
# Task 1: Master glue Pedalboard fusion (23165dfe)
# ---------------------------------------------------------------------------


def test_master_bus_default_glue_uses_fused_pedalboard_and_converges(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default stereo_link=1.0 glue stage must fuse into Pedalboard on balanced mixes."""
    buf = _rich_stereo_mix(dur_sec=2.0, seed=11)

    comp_calls = 0
    orig_process = StereoCompressor.process

    def _spy_comp(
        self: StereoCompressor, b: AudioBuffer, *, reset: bool = True
    ) -> AudioBuffer:
        nonlocal comp_calls
        comp_calls += 1
        return orig_process(self, b, reset=reset)

    monkeypatch.setattr(StereoCompressor, "process", _spy_comp)

    mastered = master_bus(buf, target_lufs=-10.5, ceiling_dbtp=-1.0)
    assert comp_calls == 0, (
        f"Expected fused Pedalboard glue path on default balanced mix, "
        f"but StereoCompressor.process was called {comp_calls} times"
    )
    lufs = _measure_integrated_lufs(mastered)
    tp = measure_true_peak_dbtp(mastered, oversample=8, quality="VHQ")
    assert abs(lufs - (-10.5)) <= 0.15
    assert tp <= -1.0 + 1e-3


def test_master_bus_asymmetric_mix_preserves_stereo_link_balance() -> None:
    """Strongly L/R-asymmetric mix still preserves stereo link balance."""
    buf = _sine_buf(220.0, dur_sec=1.5, amp=0.5, left_scale=1.0, right_scale=0.25)
    in_lr_db = 20.0 * np.log10(
        float(np.sqrt(np.mean(buf.data[0] ** 2)))
        / float(np.sqrt(np.mean(buf.data[1] ** 2)))
    )
    mastered = master_bus(buf, target_lufs=-12.0, ceiling_dbtp=-1.0)
    mid_s = SAMPLE_RATE // 2
    out_lr_db = 20.0 * np.log10(
        float(np.sqrt(np.mean(mastered.data[0, mid_s:] ** 2)))
        / (float(np.sqrt(np.mean(mastered.data[1, mid_s:] ** 2))) + 1e-12)
    )
    assert abs(out_lr_db - in_lr_db) < 1.5


# ---------------------------------------------------------------------------
# Task 2: Float32 StereoCompressor optimization (e1f12a16)
# ---------------------------------------------------------------------------


def test_stereo_compressor_float32_fast_and_character_paths() -> None:
    """StereoCompressor operates in float32, skips log below threshold, and preserves streaming state."""
    quiet = _sine_buf(440.0, dur_sec=0.5, amp=0.05)  # ~-26 dBFS
    comp_below = StereoCompressor(threshold_db=-10.0, ratio=4.0, stereo_link=1.0)
    out_below = comp_below.process(quiet)
    assert out_below.data.dtype == np.float32
    # Below threshold: exact unity pass-through
    np.testing.assert_allclose(out_below.data, quiet.data, atol=1e-6)

    # Above threshold: linked vs unlinked and chunked streaming continuity
    loud = _sine_buf(440.0, dur_sec=0.5, amp=0.8, left_scale=1.0, right_scale=0.1)
    comp_full = StereoCompressor(
        threshold_db=-18.0, ratio=6.0, attack_ms=5.0, release_ms=60.0, stereo_link=1.0
    )
    y_full = comp_full.process(loud)
    assert y_full.data.dtype == np.float32
    assert float(np.max(np.abs(y_full.data[0]))) < float(np.max(np.abs(loud.data[0])))

    comp_stream = StereoCompressor(
        threshold_db=-18.0, ratio=6.0, attack_ms=5.0, release_ms=60.0, stereo_link=1.0
    )
    half = loud.num_samples // 2
    y_a = comp_stream.process(AudioBuffer(loud.data[:, :half]), reset=True)
    y_b = comp_stream.process(AudioBuffer(loud.data[:, half:]), reset=False)
    y_stream = np.hstack([y_a.data, y_b.data])
    np.testing.assert_allclose(y_full.data, y_stream, atol=1e-5)

    # Non-fast character/knee/M-S path
    comp_char = StereoCompressor(
        threshold_db=-16.0,
        ratio=3.0,
        model="vca_glue",
        knee_db=4.0,
        mid_side=True,
        mix=0.75,
        sc_hpf_hz=100.0,
    )
    y_char = comp_char.process(loud)
    assert y_char.data.dtype == np.float32
    assert np.all(np.isfinite(y_char.data))


# ---------------------------------------------------------------------------
# Task 3: Master bus limiter & true-peak guard optimization (82e09f26)
# ---------------------------------------------------------------------------


def test_master_bus_avoids_redundant_true_peak_scans_on_hot_mix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hot mix mastering converges with bounded true-peak scans and no wasted duplicate passes."""
    import vibewhl.fx.master as master_mod

    tp_calls = 0
    orig_tp = master_mod.measure_true_peak_dbtp

    def _spy_tp(buf: AudioBuffer, oversample: int = 8, quality: str = "VHQ") -> float:
        nonlocal tp_calls
        tp_calls += 1
        return orig_tp(buf, oversample=oversample, quality=quality)

    monkeypatch.setattr(master_mod, "measure_true_peak_dbtp", _spy_tp)

    hot = _rich_stereo_mix(dur_sec=2.0, seed=19).apply_gain_db(6.0)
    mastered = master_bus(hot, target_lufs=-9.0, ceiling_dbtp=-1.0)
    lufs = _measure_integrated_lufs(mastered)
    tp = orig_tp(mastered, oversample=8, quality="VHQ")

    assert tp <= -1.0 + 1e-3
    assert abs(lufs - (-9.0)) <= 0.15
    # Should require at most 2 true-peak scans total (Phase 2 + at most 1 compensation pass)
    assert tp_calls <= 2, f"Expected <= 2 true-peak scans on hot mix, got {tp_calls}"


def test_measure_true_peak_dbtp_array_multichunk_matches_single_pass() -> None:
    """Parallel multi-chunk 8x VHQ true-peak scan matches reference single-pass soxr exactly."""
    rng = np.random.default_rng(123)
    # 200,000 samples (> _TRUE_PEAK_CHUNK_SAMPLES = 131,072) to exercise chunked parallel path
    n = 200_000
    t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
    sig = (
        0.55 * np.sin(2.0 * np.pi * 6000.0 * t) + 0.25 * rng.standard_normal(n)
    ).astype(np.float32)
    sig = np.clip(sig, -0.88, 0.88)
    data = np.vstack([sig, np.roll(sig, 17)])

    tp_chunked = measure_true_peak_dbtp_array(
        data, SAMPLE_RATE, oversample=8, quality="VHQ"
    )

    # Single-pass reference with same reflection padding
    pad = 512
    frames_ch = np.empty((n + 2 * pad, 2), dtype=np.float32)
    frames_ch[pad : pad + n, 0] = data[0]
    frames_ch[pad : pad + n, 1] = data[1]
    frames_ch[:pad, 0] = data[0, pad:0:-1]
    frames_ch[:pad, 1] = data[1, pad:0:-1]
    frames_ch[pad + n :, 0] = data[0, n - 2 : n - 2 - pad : -1]
    frames_ch[pad + n :, 1] = data[1, n - 2 : n - 2 - pad : -1]
    os_ref = soxr.resample(frames_ch, SAMPLE_RATE, SAMPLE_RATE * 8, quality="VHQ")
    os_ref = os_ref[pad * 8 : len(os_ref) - pad * 8]
    ref_peak = max(float(os_ref.max()), float(-os_ref.min()))
    tp_ref = float(20.0 * np.log10(ref_peak))

    assert abs(tp_chunked - tp_ref) < 1e-4


# ---------------------------------------------------------------------------
# Task 4: Loudness penalty single-pass shared metering (8ee6dade)
# ---------------------------------------------------------------------------


def test_analyze_all_loudness_penalties_single_pass_shared_metering(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """analyze_all_loudness_penalties measures TP once and integrated/dialogue LUFS at most once."""
    import vibewhl.core.delivery as delivery_mod

    counts = {"tp": 0, "lufs": 0, "dlg": 0}
    orig_tp = delivery_mod.measure_true_peak_dbtp_array
    orig_lufs = delivery_mod.measure_integrated_lufs_array
    orig_dlg = delivery_mod.measure_dialogue_gated_lkfs_array

    def _spy_tp(*args: object, **kwargs: object) -> float:
        counts["tp"] += 1
        return orig_tp(*args, **kwargs)  # type: ignore[arg-type]

    def _spy_lufs(*args: object, **kwargs: object) -> float:
        counts["lufs"] += 1
        return orig_lufs(*args, **kwargs)  # type: ignore[arg-type]

    def _spy_dlg(*args: object, **kwargs: object) -> float:
        counts["dlg"] += 1
        return orig_dlg(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(delivery_mod, "measure_true_peak_dbtp_array", _spy_tp)
    monkeypatch.setattr(delivery_mod, "measure_integrated_lufs_array", _spy_lufs)
    monkeypatch.setattr(delivery_mod, "measure_dialogue_gated_lkfs_array", _spy_dlg)

    buf = _rich_stereo_mix(dur_sec=1.5, seed=33)
    all_reports = analyze_all_loudness_penalties(buf)

    assert len(all_reports) == len(DELIVERY_PRESETS)
    assert counts["tp"] == 1
    assert counts["lufs"] == 1
    assert counts["dlg"] == 1

    # Verify exact match with individual analyze_loudness_penalty calls
    monkeypatch.undo()
    for name in ("spotify", "apple_music", "netflix", "ebu_r128"):
        single = analyze_loudness_penalty(buf, name)
        assert all_reports[name] == single


# ---------------------------------------------------------------------------
# Task 5: ClipPreserve post-decimation ceiling enforcement (37655258)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("threshold_db", [-6.0, -3.0, -1.0])
@pytest.mark.parametrize("knee", [0.0, 0.35, 1.0])
def test_clip_preserve_enforces_post_decimation_ceiling_on_bright_audio(
    threshold_db: float, knee: float
) -> None:
    """ClipPreserve must not overshoot threshold_db via decimation filter ringing on bright signals."""
    t = np.arange(SAMPLE_RATE, dtype=np.float64) / float(SAMPLE_RATE)
    bright = (
        0.75 * np.sin(2.0 * np.pi * 10_000.0 * t)
        + 0.55 * np.sin(2.0 * np.pi * 7_130.0 * t)
    ).astype(np.float32)
    buf = AudioBuffer(np.vstack([bright, bright]))

    out = ClipPreserve(
        threshold_db=threshold_db, knee=knee, drive_db=12.0, oversample=4, mix=1.0
    ).process(buf)
    sample_peak_db = 20.0 * np.log10(max(float(np.max(np.abs(out.data))), 1e-12))
    tp_db = measure_true_peak_dbtp(out, oversample=8, quality="VHQ")

    assert sample_peak_db <= threshold_db + 1e-3
    assert tp_db <= threshold_db + 1e-3


# ---------------------------------------------------------------------------
# Task 6: Fused/fast _adaa1_eval and built-in kernels (66323d0d)
# ---------------------------------------------------------------------------


def test_adaa1_fused_kernels_match_reference_and_handle_zero_delta() -> None:
    """Fused ADAA1 kernels match _adaa1_eval across shapes, streaming state, and |dx| -> 0."""
    rng = np.random.default_rng(77)
    x_2d = (rng.standard_normal((2048, 2)) * 2.5).astype(np.float32)

    # Compare fused adaa1_tanh against generic _adaa1_eval
    y_fused = adaa1_tanh(x_2d, axis=0)
    y_ref = _adaa1_eval(x_2d, np.tanh, _f1_log_cosh, axis=0)
    assert y_fused.dtype == np.float32
    np.testing.assert_allclose(y_fused, y_ref, atol=1e-5)

    # Streaming state continuity across split chunks (both axis=0 and axis=-1)
    for fn in (
        adaa1_hard_clip,
        adaa1_tanh,
        adaa1_asym_tanh,
        adaa1_sin_fold,
        adaa1_abs,
        adaa1_spline_fold,
    ):
        full = fn(x_2d, axis=0)
        p1, st = fn(x_2d[:700], axis=0, return_state=True)
        p2 = fn(x_2d[700:], axis=0, x_prev=st)
        np.testing.assert_allclose(full, np.vstack([p1, p2]), atol=1e-5)

        x_cf = np.ascontiguousarray(x_2d.T)
        full_cf = fn(x_cf, axis=-1)
        np.testing.assert_allclose(full_cf, full.T, atol=1e-5)

        # Near-zero delta stability (constant and tiny 1e-8 ramp)
        const = np.full(128, 0.75, dtype=np.float32)
        y_const = fn(const, axis=-1)
        assert np.all(np.isfinite(y_const))
        ramp = (0.5 + np.arange(128, dtype=np.float32) * 1e-8).astype(np.float32)
        y_ramp = fn(ramp, axis=-1)
        assert np.all(np.isfinite(y_ramp))


# ---------------------------------------------------------------------------
# Task 7: SplineFolder ADAA1 anti-aliasing (d391cc33)
# ---------------------------------------------------------------------------


def test_spline_folder_adaa1_suppresses_foldback_aliasing_on_5khz_sine() -> None:
    """SplineFolder with ADAA1 strongly suppresses foldback aliasing on a 5 kHz sine at 48 kHz."""
    buf = _sine_buf(5000.0, dur_sec=1.0, amp=0.8)
    out = SplineFolder(drive=3.0, folds=2.0, oversample=8, mix=1.0).process(buf)

    sig = out.data[0, 4800:-4800].astype(np.float64)
    win = np.hanning(len(sig))
    spec = np.abs(np.fft.rfft(sig * win))
    freqs = np.fft.rfftfreq(len(sig), 1.0 / float(SAMPLE_RATE))

    fund_pk = float(np.max(spec[np.abs(freqs - 5000.0) < 30.0]))
    harm_mask = freqs < 50.0
    for k in range(1, 5):  # 5k, 10k, 15k, 20k Hz true harmonics below Nyquist
        harm_mask |= np.abs(freqs - 5000.0 * k) < 30.0
    spur_pk = float(np.max(spec[~harm_mask]))
    spur_dbc = 20.0 * np.log10(max(spur_pk, 1e-12) / max(fund_pk, 1e-12))

    # Previously ~-39 dBc; with ADAA1 + 8x oversampling must be <= -70 dBc
    assert spur_dbc <= -70.0, f"SplineFolder foldback spur too high: {spur_dbc:.2f} dBc"


# ---------------------------------------------------------------------------
# Task 8: Control Room crossfeed mono tonal balance (d78bb8ab)
# ---------------------------------------------------------------------------


def test_binaural_crossfeed_preserves_flat_mono_response_and_bleeds_stereo() -> None:
    """apply_binaural_crossfeed must keep mono response flat across frequencies without comb notches."""
    for freq_hz in (100.0, 300.0, 700.0, 1200.0, 2500.0, 5000.0, 10_000.0, 16_000.0):
        mono = _sine_buf(freq_hz, dur_sec=0.5, amp=0.5)
        out = apply_binaural_crossfeed(
            mono, cutoff_hz=700.0, feed_db=-4.5, delay_us=250.0
        )
        in_rms = float(np.sqrt(np.mean(mono.data[0, 4800:] ** 2)))
        out_rms = float(np.sqrt(np.mean(out.data[0, 4800:] ** 2)))
        diff_db = 20.0 * np.log10(out_rms / in_rms)
        assert abs(diff_db) < 0.05, (
            f"Mono tonal imbalance at {freq_hz} Hz: {diff_db:+.3f} dB"
        )

    # Hard-panned Left signal still bleeds into Right ear with head-shadow HF rolloff
    lf_left = _sine_buf(200.0, dur_sec=0.5, amp=0.5, left_scale=1.0, right_scale=0.0)
    hf_left = _sine_buf(8000.0, dur_sec=0.5, amp=0.5, left_scale=1.0, right_scale=0.0)
    lf_out = apply_binaural_crossfeed(
        lf_left, cutoff_hz=700.0, feed_db=-4.5, delay_us=250.0
    )
    hf_out = apply_binaural_crossfeed(
        hf_left, cutoff_hz=700.0, feed_db=-4.5, delay_us=250.0
    )
    lf_bleed = float(np.sqrt(np.mean(lf_out.data[1, 4800:] ** 2)))
    hf_bleed = float(np.sqrt(np.mean(hf_out.data[1, 4800:] ** 2)))
    assert lf_bleed > 0.1
    assert hf_bleed < lf_bleed * 0.25


# ---------------------------------------------------------------------------
# Task 9: Tape stop DC offset & halt click elimination (7cff306f)
# ---------------------------------------------------------------------------


def test_tape_stop_class_and_function_eliminate_dc_plateau_and_halt_clicks() -> None:
    """Both TapeStop and tape_stop decay smoothly to zero with no DC plateau or halt click."""
    # Non-zero-crossing phase so naive speed->0 stalling would park on a large DC offset
    buf = _sine_buf(220.0, dur_sec=1.0, amp=0.7, phase=1.2)

    # 1. TapeStop(mode="stop")
    out_stop = TapeStop(mode="stop", curve=2.0, mix=1.0).process(buf)
    tail_50ms = out_stop.data[:, -round(0.05 * SAMPLE_RATE) :]
    assert abs(float(np.mean(tail_50ms))) < 0.01
    assert abs(float(out_stop.data[0, -1])) < 1e-5
    assert abs(float(out_stop.data[1, -1])) < 1e-5
    assert float(np.max(np.abs(np.diff(tail_50ms, axis=1)))) < 0.05

    # 2. TapeStop(mode="start")
    out_start = TapeStop(mode="start", curve=2.0, mix=1.0).process(buf)
    head_50ms = out_start.data[:, : round(0.05 * SAMPLE_RATE)]
    assert abs(float(np.mean(head_50ms))) < 0.01
    assert abs(float(out_start.data[0, 0])) < 1e-5
    assert abs(float(out_start.data[1, 0])) < 1e-5

    # 3. tape_stop() functional effect
    out_fn = tape_stop(
        buf, start_sec=0.1, duration_sec=0.65, curve=2.0, mute_after=True
    )
    stop_end = round(0.75 * SAMPLE_RATE)
    fn_tail = out_fn.data[:, stop_end - round(0.05 * SAMPLE_RATE) : stop_end]
    assert abs(float(np.mean(fn_tail))) < 0.01
    assert abs(float(out_fn.data[0, stop_end - 1])) < 1e-5
    assert abs(float(out_fn.data[1, stop_end - 1])) < 1e-5
    assert float(np.max(np.abs(np.diff(fn_tail, axis=1)))) < 0.05
