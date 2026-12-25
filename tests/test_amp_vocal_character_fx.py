"""Tests for standalone amp, cabinet IR, vocal DSP, and character modulation FX stages."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest
from scipy import signal

import vibewhl
from vibewhl.assembly.catalog import effect_catalog
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.fx import (
    AMP_MODELS,
    CABINET_PRESETS,
    FXChain,
    cabinet_ir,
    formant_shift,
    generate_cabinet_ir,
    guitar_amp,
    pitch_correct,
    rotary_speaker,
    tape_delay,
    vibrato,
    vocoder,
)


def _sine_buf(
    freq_hz: float, duration_sec: float = 0.5, amp: float = 0.5
) -> AudioBuffer:
    n = round(duration_sec * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    s = (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    return AudioBuffer(np.vstack([s, s]))


def _noise_buf(
    duration_sec: float = 0.5, amp: float = 0.25, seed: int = 42
) -> AudioBuffer:
    rng = np.random.default_rng(seed)
    n = round(duration_sec * SAMPLE_RATE)
    data = rng.uniform(-amp, amp, size=(2, n)).astype(np.float32)
    return AudioBuffer(data)


def _band_rms(buf: AudioBuffer, lo_hz: float, hi_hz: float) -> float:
    sos = signal.butter(
        4, [lo_hz, hi_hz], btype="bandpass", fs=SAMPLE_RATE, output="sos"
    )
    filt = signal.sosfilt(sos, buf.data.astype(np.float64), axis=1)
    return float(np.sqrt(np.mean(filt**2)))


def _estimate_f0_fft(
    buf: AudioBuffer, fmin: float = 80.0, fmax: float = 1200.0
) -> float:
    x = 0.5 * (buf.data[0].astype(np.float64) + buf.data[1].astype(np.float64))
    # Trim edges slightly to avoid boundary transients
    trim = min(x.size // 8, 2048)
    if x.size > 2 * trim + 1024:
        x = x[trim:-trim]
    win = np.hanning(x.size)
    n_fft = 1 << int(np.ceil(np.log2(max(4096, x.size * 2))))
    spec = np.abs(np.fft.rfft(x * win, n=n_fft))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / SAMPLE_RATE)
    mask = (freqs >= fmin) & (freqs <= fmax)
    sub_freqs = freqs[mask]
    sub_spec = spec[mask]
    return float(sub_freqs[int(np.argmax(sub_spec))])


def _thd_ratio(buf: AudioBuffer, fundamental_hz: float) -> float:
    """Measure non-fundamental harmonic energy ratio for a steady sine input."""
    x = buf.data[0].astype(np.float64)
    trim = x.size // 6
    x = x[trim:-trim]
    win = np.hanning(x.size)
    spec = np.abs(np.fft.rfft(x * win)) ** 2
    freqs = np.fft.rfftfreq(x.size, d=1.0 / SAMPLE_RATE)
    fund_mask = np.abs(freqs - fundamental_hz) <= 25.0
    harm_mask = (freqs > fundamental_hz + 35.0) & (freqs <= fundamental_hz * 10.0)
    fund_e = float(np.sum(spec[fund_mask]))
    harm_e = float(np.sum(spec[harm_mask]))
    return float(np.sqrt(harm_e / max(fund_e, 1e-18)))


# ---------------------------------------------------------------------------
# 1. Canonical contract & empty buffer safety
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "fn",
    [
        lambda b: guitar_amp(b),
        lambda b: cabinet_ir(b),
        lambda b: vocoder(b),
        lambda b: pitch_correct(b),
        lambda b: formant_shift(b, semitones=-2.0),
        lambda b: tape_delay(b),
        lambda b: rotary_speaker(b),
        lambda b: vibrato(b),
    ],
    ids=[
        "guitar_amp",
        "cabinet_ir",
        "vocoder",
        "pitch_correct",
        "formant_shift",
        "tape_delay",
        "rotary_speaker",
        "vibrato",
    ],
)
def test_all_new_stages_handle_empty_and_canonical_buffers(fn) -> None:
    empty = AudioBuffer.silence(0)
    out_empty = fn(empty)
    assert out_empty.shape == (2, 0)
    assert out_empty.data.dtype == np.float32
    assert out_empty.sample_rate == SAMPLE_RATE

    tone = _sine_buf(220.0, duration_sec=0.15)
    out = fn(tone)
    assert out.shape == tone.shape
    assert out.data.dtype == np.float32
    assert out.sample_rate == SAMPLE_RATE
    assert np.all(np.isfinite(out.data))


# ---------------------------------------------------------------------------
# 2. Guitar Amp & Cabinet IR
# ---------------------------------------------------------------------------


def test_guitar_amp_models_add_harmonic_saturation() -> None:
    dry = _sine_buf(220.0, duration_sec=0.4, amp=0.4)
    dry_thd = _thd_ratio(dry, 220.0)
    assert dry_thd < 0.01

    thds: dict[str, float] = {}
    for model in AMP_MODELS:
        out = guitar_amp(dry, model=model, gain=0.75)  # type: ignore[arg-type]
        assert out.shape == dry.shape
        assert np.all(np.isfinite(out.data))
        thds[model] = _thd_ratio(out, 220.0)
        assert thds[model] > dry_thd + 0.02, (
            f"{model} did not add measurable harmonic saturation"
        )

    assert thds["modern_high_gain"] > thds["clean_twin"]


def test_guitar_amp_4x_oversampling_suppresses_aliasing() -> None:
    # A high-frequency 5200 Hz sine heavily driven creates harmonics > Nyquist (24 kHz)
    # that fold back into sub-5200 Hz frequencies without oversampling.
    high_tone = _sine_buf(5200.0, duration_sec=0.35, amp=0.6)
    out_1x = guitar_amp(high_tone, model="modern_high_gain", gain=0.95, oversample=1)
    out_4x = guitar_amp(high_tone, model="modern_high_gain", gain=0.95, oversample=4)

    def _sub_fundamental_alias_ratio(buf: AudioBuffer) -> float:
        x = buf.data[0].astype(np.float64)[2048:-2048]
        spec = np.abs(np.fft.rfft(x * np.hanning(x.size))) ** 2
        freqs = np.fft.rfftfreq(x.size, d=1.0 / SAMPLE_RATE)
        # All energy between 200 Hz and 4800 Hz is strictly non-harmonic aliasing!
        alias_e = float(np.sum(spec[(freqs >= 200.0) & (freqs <= 4800.0)]))
        fund_e = float(np.sum(spec[np.abs(freqs - 5200.0) <= 100.0]))
        return alias_e / max(fund_e, 1e-18)

    alias_1x = _sub_fundamental_alias_ratio(out_1x)
    alias_4x = _sub_fundamental_alias_ratio(out_4x)
    assert alias_4x < alias_1x * 0.25, (
        f"Expected 4x oversampling to suppress aliasing ({alias_4x} vs {alias_1x})"
    )


def test_guitar_amp_tone_stack_and_validation() -> None:
    noise = _noise_buf(duration_sec=0.4, amp=0.2)
    bass_boosted = guitar_amp(
        noise, model="british_crunch", gain=0.3, bass=1.0, treble=0.0
    )
    treble_boosted = guitar_amp(
        noise, model="british_crunch", gain=0.3, bass=0.0, treble=1.0
    )

    low_b = _band_rms(bass_boosted, 80.0, 220.0)
    high_b = _band_rms(bass_boosted, 2500.0, 6000.0)
    low_t = _band_rms(treble_boosted, 80.0, 220.0)
    high_t = _band_rms(treble_boosted, 2500.0, 6000.0)

    assert (low_b / max(high_b, 1e-9)) > (low_t / max(high_t, 1e-9)) * 2.0

    # mix=0.0 is dry bypass
    bypass = guitar_amp(noise, model="british_crunch", gain=0.9, mix=0.0)
    assert np.allclose(bypass.data, noise.data, atol=1e-6)

    with pytest.raises(ValueError, match="Unknown guitar_amp model"):
        guitar_amp(noise, model="unknown_amp")  # type: ignore[arg-type]


def _ref_asymmetric_triode_f64(
    x: np.ndarray, drive: float, asymmetry: float
) -> np.ndarray:
    bias = asymmetry * 0.45
    return np.tanh(x.astype(np.float64) * drive + bias) - np.tanh(bias)


def test_guitar_amp_chunked_float32_equivalence_and_edge_cases() -> None:
    from vibewhl.core.dsp import oversample_pad_length, oversampled_process
    from vibewhl.fx.amp_cab import _amp_nonlinear_stage, _power_sag_envelope

    def _ref_nonlinear_stage_f64(
        x: np.ndarray,
        supply_env: np.ndarray,
        *,
        voicing,
        pre_drive: float,
        os_factor: int,
    ) -> np.ndarray:
        n = x.shape[1]
        fs_os = SAMPLE_RATE * os_factor
        pad = oversample_pad_length(n, os_factor)
        env_work = np.pad(supply_env, (pad, pad), mode="reflect") if pad else supply_env
        dc_sos = signal.butter(1, 18.0, btype="highpass", fs=fs_os, output="sos")
        couple_sos = (
            signal.butter(1, 110.0, btype="highpass", fs=fs_os, output="sos")
            if voicing.cascaded_stages >= 2
            else None
        )
        miller_sos = (
            signal.butter(2, 18000.0, btype="lowpass", fs=fs_os, output="sos")
            if os_factor > 1
            else None
        )

        def _proc(up: np.ndarray) -> np.ndarray:
            n_os = up.shape[1]
            if n_os == env_work.size:
                rail = env_work[np.newaxis, :]
            else:
                t_src = np.linspace(0.0, 1.0, env_work.size, dtype=np.float64)
                t_dst = np.linspace(0.0, 1.0, n_os, dtype=np.float64)
                rail = np.interp(t_dst, t_src, env_work)[np.newaxis, :]
            y = _ref_asymmetric_triode_f64(up, pre_drive, voicing.asymmetry)
            y = signal.sosfilt(dc_sos, y, axis=1)
            if couple_sos is not None:
                y = signal.sosfilt(couple_sos, y, axis=1)
                if miller_sos is not None:
                    y = signal.sosfilt(miller_sos, y, axis=1)
                y = _ref_asymmetric_triode_f64(
                    y, 1.0 + 0.35 * np.sqrt(pre_drive), voicing.asymmetry * 0.8
                )
                y = signal.sosfilt(dc_sos, y, axis=1)
            if miller_sos is not None:
                y = signal.sosfilt(miller_sos, y, axis=1)
            power_in = y * voicing.power_drive
            return rail * np.tanh(power_in / rail)

        return oversampled_process(x, _proc, oversample=os_factor)

    # 0.6s spans multiple 32,768-frame chunks at 4x (115,200 frames) and 8x (230,400 frames).
    rng = np.random.default_rng(19)
    x_multi = rng.uniform(-0.4, 0.4, size=(2, round(0.6 * SAMPLE_RATE))).astype(
        np.float64
    )
    env_multi = _power_sag_envelope(x_multi, 0.45)

    for model, voicing in AMP_MODELS.items():
        pre_drive = voicing.pre_drive_min + (
            voicing.pre_drive_max - voicing.pre_drive_min
        ) * (0.75**1.5)
        for os_factor in (1, 4, 8):
            ref = _ref_nonlinear_stage_f64(
                x_multi,
                env_multi,
                voicing=voicing,
                pre_drive=pre_drive,
                os_factor=os_factor,
            )
            got = _amp_nonlinear_stage(
                x_multi,
                env_multi,
                voicing=voicing,
                pre_drive=pre_drive,
                os_factor=os_factor,
            )
            assert got.shape == x_multi.shape
            assert np.all(np.isfinite(got))
            max_err = float(np.max(np.abs(ref - got)))
            rms_err = float(np.sqrt(np.mean((ref - got) ** 2)))
            assert max_err < 1e-5, f"{model} os={os_factor} max_err={max_err}"
            assert rms_err < 1e-6, f"{model} os={os_factor} rms_err={rms_err}"

    # Verify full guitar_amp API across all models for oversample=1 and oversample=4
    tone = _sine_buf(220.0, duration_sec=0.3, amp=0.4)
    for model in AMP_MODELS:
        for os_factor in (1, 4):
            out = guitar_amp(tone, model=model, gain=0.7, sag=0.4, oversample=os_factor)  # type: ignore[arg-type]
            assert out.shape == tone.shape
            assert out.data.dtype == np.float32
            assert np.all(np.isfinite(out.data))
            # DC blocking keeps steady-state mean near zero
            assert abs(float(np.mean(out.data[:, 2048:]))) < 0.02

    # Edge cases: n == 1 single-sample buffer and short clip smaller than one chunk
    single = AudioBuffer(np.array([[0.3], [-0.25]], dtype=np.float32))
    short = _sine_buf(330.0, duration_sec=0.005, amp=0.5)
    for buf in (single, short):
        for os_factor in (1, 4, 8):
            for sag in (0.0, 0.5, 1.0):
                out = guitar_amp(
                    buf,
                    model="modern_high_gain",
                    gain=0.8,
                    sag=sag,
                    oversample=os_factor,
                )
                assert out.shape == buf.shape
                assert out.data.dtype == np.float32
                assert np.all(np.isfinite(out.data))


def test_guitar_amp_linear_duration_scaling() -> None:
    rng = np.random.default_rng(123)
    buf_1s = AudioBuffer(
        rng.uniform(-0.4, 0.4, size=(2, SAMPLE_RATE)).astype(np.float32)
    )
    buf_4s = AudioBuffer(
        rng.uniform(-0.4, 0.4, size=(2, 4 * SAMPLE_RATE)).astype(np.float32)
    )

    # Warmup caches/allocators before timing
    guitar_amp(buf_1s, model="modern_high_gain", gain=0.8, sag=0.35, oversample=4)

    def _best_cpu_time(buf: AudioBuffer, repeats: int = 2) -> float:
        best = float("inf")
        for _ in range(repeats):
            t0 = time.process_time()
            guitar_amp(buf, model="modern_high_gain", gain=0.8, sag=0.35, oversample=4)
            best = min(best, time.process_time() - t0)
        return best

    dt_1s = _best_cpu_time(buf_1s)
    dt_4s = _best_cpu_time(buf_4s)

    # 4x duration should scale near-linearly (well below super-linear cache-thrashing ratios).
    ratio = dt_4s / max(dt_1s, 1e-6)
    assert ratio < 6.5, (
        f"Expected near-linear scaling for 4x duration, got {ratio:.2f}x "
        f"({dt_1s * 1e3:.1f}ms vs {dt_4s * 1e3:.1f}ms)"
    )


def test_cabinet_ir_presets_attenuate_above_5khz_and_load_custom_wav(
    tmp_path: Path,
) -> None:
    noise = _noise_buf(duration_sec=0.5, amp=0.3)

    for preset in ("1x12_open", "2x12_combo", "4x12_vintage"):
        ir = generate_cabinet_ir(preset)
        assert ir.shape[0] == 2
        assert ir.dtype == np.float32
        out = cabinet_ir(noise, preset=preset)
        assert out.shape == noise.shape
        mid_e = _band_rms(out, 400.0, 2200.0)
        hi_e = _band_rms(out, 5500.0, 14000.0)
        # Guitar speaker cabinets strongly roll off fizzy frequencies above 5 kHz (>12 dB)
        atten_db = 20.0 * np.log10(max(hi_e, 1e-12) / max(mid_e, 1e-12))
        assert atten_db < -12.0, (
            f"{preset} high-freq attenuation only {atten_db:.1f} dB"
        )

    # Bass cab retains more sub/low-end than 1x12 open guitar cab
    bass_out = cabinet_ir(noise, preset="8x10_bass")
    open_out = cabinet_ir(noise, preset="1x12_open")
    assert _band_rms(bass_out, 45.0, 100.0) > _band_rms(open_out, 45.0, 100.0) * 1.5

    # Custom .wav IR loading via AudioBuffer.load_wav
    ir_len = 256
    delay_samples = 64
    custom_ir = np.zeros((2, ir_len), dtype=np.float32)
    custom_ir[:, delay_samples] = 1.0
    ir_file = tmp_path / "custom_cab.wav"
    AudioBuffer(custom_ir).save_wav(ir_file)

    imp = np.zeros((2, 1024), dtype=np.float32)
    imp[:, 10] = 0.8
    out_custom = cabinet_ir(AudioBuffer(imp), ir_path=ir_file)
    peak_idx = int(np.argmax(np.abs(out_custom.data[0])))
    assert peak_idx == 10 + delay_samples

    with pytest.raises(ValueError, match="Unknown cabinet_ir preset"):
        cabinet_ir(noise, preset="nonexistent_cab")


# ---------------------------------------------------------------------------
# 3. Vocal DSP: Vocoder, Pitch Correct, Formant Shift
# ---------------------------------------------------------------------------


def test_vocoder_transfers_envelope_and_handles_edge_cases() -> None:
    dur = 0.6
    n = round(dur * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE

    # Modulator: 1000 Hz tone active in first half, silent in second half
    mod_env = np.where(t < 0.3, 1.0, 0.0)
    mod_sig = (0.5 * mod_env * np.sin(2.0 * np.pi * 1000.0 * t)).astype(np.float32)
    mod_buf = AudioBuffer(np.vstack([mod_sig, mod_sig]))

    # Steady broadband carrier
    car_buf = _noise_buf(duration_sec=dur, amp=0.35, seed=7)

    out = vocoder(mod_buf, carrier=car_buf, bands=24, attack_ms=4.0, release_ms=15.0)
    assert out.shape == mod_buf.shape
    assert np.all(np.isfinite(out.data))

    # First half (active modulator) must have much higher energy than late second half (silent modulator)
    active_rms = float(
        np.sqrt(
            np.mean(out.data[:, int(0.05 * SAMPLE_RATE) : int(0.28 * SAMPLE_RATE)] ** 2)
        )
    )
    silent_rms = float(np.sqrt(np.mean(out.data[:, int(0.42 * SAMPLE_RATE) :] ** 2)))
    assert active_rms > silent_rms * 8.0

    # Band-focused transfer: output energy should concentrate near 1000 Hz rather than 4000 Hz
    near_1k = _band_rms(out, 700.0, 1400.0)
    near_4k = _band_rms(out, 3000.0, 5500.0)
    assert near_1k > near_4k * 3.0

    # Formant band shift moves spectral energy upward
    out_shifted = vocoder(mod_buf, carrier=car_buf, bands=24, formant_shift_bands=5.0)
    assert _band_rms(out_shifted, 1500.0, 4500.0) > _band_rms(out, 1500.0, 4500.0)

    # Internal carriers (16 and 32 bands) & edge cases on a shorter clip
    short_mod = AudioBuffer(mod_buf.data[:, : round(0.25 * SAMPLE_RATE)].copy())
    for mode in ("saw", "noise", "saw_noise"):
        out_int = vocoder(short_mod, carrier=mode, bands=16)  # type: ignore[arg-type]
        assert out_int.shape == short_mod.shape
        assert np.all(np.isfinite(out_int.data))
    out_32 = vocoder(short_mod, carrier="saw", bands=32)
    assert out_32.shape == short_mod.shape

    # Edge cases: silent modulator, shorter carrier, longer carrier, empty carrier
    silent_out = vocoder(AudioBuffer.silence(short_mod.num_samples), carrier=car_buf)
    assert np.allclose(silent_out.data, 0.0)

    short_car = _noise_buf(duration_sec=0.1, amp=0.3)
    long_car = _noise_buf(duration_sec=0.4, amp=0.3)
    assert vocoder(short_mod, carrier=short_car).shape == short_mod.shape
    assert vocoder(short_mod, carrier=long_car).shape == short_mod.shape
    assert np.allclose(vocoder(short_mod, carrier=AudioBuffer.silence(0)).data, 0.0)


def test_pitch_correct_quantizes_detuned_tone_and_bypasses_unvoiced() -> None:
    # 455 Hz is ~58 cents sharp of A4 (440 Hz). In C major (which contains A4=440 Hz,
    # and NOT A#4=466.16 Hz), nearest scale note is A4 = 440.0 Hz.
    detuned = _sine_buf(455.0, duration_sec=0.6, amp=0.45)
    corrected = pitch_correct(
        detuned, key="C", scale="major", retune_speed=1.0, humanize=0.0
    )
    assert corrected.shape == detuned.shape
    assert np.all(np.isfinite(corrected.data))

    f0_before = _estimate_f0_fft(detuned)
    f0_after = _estimate_f0_fft(corrected)
    assert abs(f0_after - 440.0) < abs(f0_before - 440.0) * 0.4
    assert abs(f0_after - 440.0) < 6.0

    # C minor contains Eb4 (311.13 Hz) and F4 (349.23 Hz), NOT E4 (329.63 Hz).
    # A 322 Hz tone is closer to Eb4 (311.13 Hz) than F4 (349.23 Hz).
    detuned_cmin = _sine_buf(322.0, duration_sec=0.6, amp=0.45)
    corrected_cmin = pitch_correct(
        detuned_cmin, key="C", scale="minor", retune_speed=1.0
    )
    f0_cmin = _estimate_f0_fft(corrected_cmin)
    assert abs(f0_cmin - 311.13) < abs(322.0 - 311.13) * 0.5

    # Unvoiced consonant / breath (high-frequency noise) should pass through without glitches
    noise = _noise_buf(duration_sec=0.4, amp=0.2, seed=123)
    sos_hp = signal.butter(4, 3000.0, btype="highpass", fs=SAMPLE_RATE, output="sos")
    breath = AudioBuffer(signal.sosfilt(sos_hp, noise.data, axis=1).astype(np.float32))
    breath_out = pitch_correct(breath, key="C", scale="minor", retune_speed=0.9)
    assert breath_out.shape == breath.shape
    assert np.all(np.isfinite(breath_out.data))
    # Unvoiced frames are bypassed cleanly so RMS stays very close to input
    in_rms = float(np.sqrt(np.mean(breath.data**2)))
    out_rms = float(np.sqrt(np.mean(breath_out.data**2)))
    assert abs(out_rms - in_rms) / max(in_rms, 1e-9) < 0.15


def test_formant_shift_warps_spectral_envelope_without_changing_f0() -> None:
    # Synthesize a vowel-like harmonic stack at F0 = 150 Hz shaped by a resonant formant at 1000 Hz.
    dur = 0.5
    n = round(dur * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    f0 = 150.0
    sig = np.zeros(n, dtype=np.float64)
    for h in range(1, 35):
        fh = f0 * h
        # Gaussian formant peak around 1000 Hz
        gain = np.exp(-0.5 * ((fh - 1000.0) / 220.0) ** 2) + 0.08 / np.sqrt(h)
        sig += gain * np.sin(2.0 * np.pi * fh * t)
    sig = (sig / np.max(np.abs(sig)) * 0.45).astype(np.float32)
    vowel = AudioBuffer(np.vstack([sig, sig]))

    shifted_up = formant_shift(vowel, semitones=5.0)
    shifted_down = formant_shift(vowel, semitones=-5.0)

    def _spectral_centroid(buf: AudioBuffer) -> float:
        x = buf.data[0].astype(np.float64)[2048:-2048]
        mag = np.abs(np.fft.rfft(x * np.hanning(x.size)))
        freqs = np.fft.rfftfreq(x.size, d=1.0 / SAMPLE_RATE)
        mask = (freqs >= 250.0) & (freqs <= 4500.0)
        return float(np.sum(freqs[mask] * mag[mask]) / max(np.sum(mag[mask]), 1e-12))

    c_orig = _spectral_centroid(vowel)
    c_up = _spectral_centroid(shifted_up)
    c_down = _spectral_centroid(shifted_down)
    assert c_up > c_orig + 120.0
    assert c_down < c_orig - 120.0

    # Fundamental F0 (150 Hz) must remain unchanged!
    assert abs(_estimate_f0_fft(shifted_up, fmin=100.0, fmax=220.0) - f0) < 3.0
    assert abs(_estimate_f0_fft(shifted_down, fmin=100.0, fmax=220.0) - f0) < 3.0


def test_pitch_correct_studio_fidelity_hnr_rms_formant_and_vuv_crossfade() -> None:
    """Quantitative regression: phase-locked pitch_correct preserves HNR, RMS stability, and F3."""
    dur = 1.0
    n = round(dur * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    f0_in = 233.5
    formants = [(700.0, 80.0, 1.0), (1400.0, 110.0, 0.7), (2600.0, 140.0, 0.5)]

    sig = np.zeros(n, dtype=np.float64)
    for h in range(1, int(8000 // f0_in) + 1):
        fh = f0_in * h
        env = (
            sum(amp * np.exp(-0.5 * ((fh - fc) / bw) ** 2) for fc, bw, amp in formants)
            + 0.02 / h
        )
        sig += env * np.sin(2.0 * np.pi * fh * t)
    sig = (sig / np.max(np.abs(sig)) * 0.5).astype(np.float32)
    vowel_buf = AudioBuffer(np.vstack([sig, sig]))

    out = pitch_correct(
        vowel_buf, key="A", scale="minor", retune_speed=1.0, humanize=0.0
    )
    assert out.shape == vowel_buf.shape
    assert np.all(np.isfinite(out.data))

    def _hnr_db(x: np.ndarray, f0: float) -> float:
        seg = x[int(0.15 * SAMPLE_RATE) : int(0.85 * SAMPLE_RATE)].astype(np.float64)
        spec = np.abs(np.fft.rfft(seg * np.hanning(seg.size))) ** 2
        freqs = np.fft.rfftfreq(seg.size, d=1.0 / SAMPLE_RATE)
        band = (freqs >= 100.0) & (freqs <= 5000.0)
        harm = np.zeros_like(band)
        for h in range(1, int(5000 // f0) + 1):
            harm |= np.abs(freqs - h * f0) <= 15.0
        return float(
            10.0
            * np.log10(
                np.sum(spec[band & harm])
                / max(float(np.sum(spec[band & (~harm)])), 1e-20)
            )
        )

    def _f3_centroid(x: np.ndarray) -> float:
        seg = x[int(0.15 * SAMPLE_RATE) : int(0.85 * SAMPLE_RATE)].astype(np.float64)
        spec = np.abs(np.fft.rfft(seg * np.hanning(seg.size)))
        freqs = np.fft.rfftfreq(seg.size, d=1.0 / SAMPLE_RATE)
        mask = (freqs >= 2000.0) & (freqs <= 3200.0)
        return float(
            np.sum(freqs[mask] * spec[mask]) / max(float(np.sum(spec[mask])), 1e-12)
        )

    def _rms_10ms_range_db(x: np.ndarray) -> float:
        seg = x[int(0.15 * SAMPLE_RATE) : int(0.85 * SAMPLE_RATE)].astype(np.float64)
        step = int(0.01 * SAMPLE_RATE)
        frames = seg[: (seg.size // step) * step].reshape(-1, step)
        db = 20.0 * np.log10(np.maximum(np.sqrt(np.mean(frames**2, axis=1)), 1e-12))
        return float(np.max(db) - np.min(db))

    f0_out = _estimate_f0_fft(out, fmin=180.0, fmax=280.0)
    # 233.5 Hz is MIDI 58.031, strictly closer to B3 (59 = 246.94 Hz) than A3 (57 = 220.0 Hz)
    assert abs(f0_out - 246.94165) < 3.0

    hnr_loss = _hnr_db(vowel_buf.data[0], f0_in) - _hnr_db(out.data[0], f0_out)
    rms_range = _rms_10ms_range_db(out.data[0])
    f3_drift = abs(_f3_centroid(out.data[0]) - _f3_centroid(vowel_buf.data[0]))

    assert hnr_loss < 5.0, f"HNR loss {hnr_loss:.2f} dB exceeds 5 dB limit"
    assert rms_range < 2.0, f"10 ms RMS range {rms_range:.2f} dB exceeds 2 dB limit"
    assert f3_drift < 30.0, f"F3 centroid drift {f3_drift:.1f} Hz exceeds 30 Hz limit"

    # Voiced-to-unvoiced transition should stay smooth without boundary level spikes.
    rng = np.random.default_rng(99)
    sos_hp = signal.butter(4, 3500.0, btype="highpass", fs=SAMPLE_RATE, output="sos")
    sibilant = signal.sosfilt(sos_hp, rng.standard_normal(n // 2))
    sibilant = (sibilant / max(float(np.max(np.abs(sibilant))), 1e-9) * 0.25).astype(
        np.float32
    )
    phrase = np.concatenate([sig[: n // 2], sibilant])
    phrase_buf = AudioBuffer(np.vstack([phrase, phrase]))
    phrase_out = pitch_correct(phrase_buf, key="A", scale="minor", retune_speed=1.0)
    assert phrase_out.shape == phrase_buf.shape
    assert np.all(np.isfinite(phrase_out.data))
    assert (
        float(np.max(np.abs(phrase_out.data)))
        < float(np.max(np.abs(phrase_buf.data))) * 1.5
    )


def test_vocoder_bandlimited_carrier_aliasing_and_lr4_passband_ripple() -> None:
    """Quantitative regression: vocoder saw carrier aliasing < -60 dBc (40–1800 Hz) and 24-band ripple < 1 dB."""
    from vibewhl.fx.vocal_dsp import (
        _design_vocoder_filters,
        _iter_lr4_vocoder_bands_rev,
        _synthesize_vocoder_carrier,
    )

    def _split_bands(x: np.ndarray, edges: np.ndarray) -> list[np.ndarray]:
        sos_bp, sos_lps = _design_vocoder_filters(edges)
        out: list[np.ndarray | None] = [None] * (len(edges) - 1)
        for idx, b in _iter_lr4_vocoder_bands_rev(x, sos_bp, sos_lps):
            out[idx] = b
        return [b for b in out if b is not None]

    for f0 in (40.0, 110.0, 440.0, 1000.0, 1800.0):
        car = _synthesize_vocoder_carrier("saw", SAMPLE_RATE, f0)[0].astype(np.float64)
        win = signal.windows.blackmanharris(car.size)
        spec = np.abs(np.fft.rfft(car * win)) ** 2
        freqs = np.fft.rfftfreq(car.size, d=1.0 / SAMPLE_RATE)
        harm = freqs < 20.0
        for fo in (f0, f0 * 1.004, f0 * 2.002):
            for k in range(1, int(SAMPLE_RATE * 0.5 // fo) + 1):
                harm |= np.abs(freqs - k * fo) <= 6.0
        alias_dbc = float(
            10.0
            * np.log10(
                max(float(np.sum(spec[~harm])), 1e-25)
                / max(float(np.sum(spec[harm])), 1e-25)
            )
        )
        assert alias_dbc < -60.0, (
            f"Vocoder saw aliasing at {f0} Hz was {alias_dbc:.2f} dBc (limit -60 dBc)"
        )

    # 24-band telescoping LR4 filterbank passband ripple on unit impulse at low_hz=40.0 and 80.0
    imp = np.zeros((2, SAMPLE_RATE), dtype=np.float64)
    imp[:, SAMPLE_RATE // 2] = 1.0
    for low_hz in (40.0, 80.0):
        edges = np.geomspace(low_hz, 8000.0, 25)
        bands = _split_bands(imp, edges)
        assert len(bands) == 24
        summed = np.sum(bands, axis=0)[0].astype(np.float64)
        assert np.all(np.isfinite(summed))
        mag = np.abs(np.fft.rfft(summed))
        freqs = np.fft.rfftfreq(summed.size, d=1.0 / SAMPLE_RATE)
        pb = (freqs >= low_hz * 1.5) & (freqs <= 6000.0)
        pb_db = 20.0 * np.log10(np.maximum(mag[pb], 1e-12))
        ripple_db = float(np.max(pb_db) - np.min(pb_db))
        assert ripple_db < 1.0, (
            f"Vocoder 24-band LR4 passband ripple at low_hz={low_hz} Hz was {ripple_db:.3f} dB (limit 1 dB)"
        )

    # Short-clip (num_samples <= 27) sosfilt path and boundary n=28 sosfiltfilt path
    edges_80 = np.geomspace(80.0, 8000.0, 25)
    for n_short in (1, 16, 27, 28):
        short_sig = np.ones((2, n_short), dtype=np.float32) * 0.25
        short_bands = _split_bands(short_sig, edges_80)
        assert len(short_bands) == 24
        for b in short_bands:
            assert b.shape == (2, n_short)
            assert np.all(np.isfinite(b))
        short_out = vocoder(AudioBuffer(short_sig), carrier="saw", bands=16)
        assert short_out.shape == (2, n_short)
        assert np.all(np.isfinite(short_out.data))


def test_vocoder_attack_release_envelope_matches_np_interp_across_lengths() -> None:
    """Bit-close equivalence between vectorized uniform-grid upsampling and np.interp across non-multiple-of-16 lengths."""
    from vibewhl.fx.vocal_dsp import (
        _attack_release_envelope_blocks,
        _upsample_block_envelope,
    )

    def _run_envelope(
        rectified: np.ndarray, attack_ms: float, release_ms: float
    ) -> np.ndarray:
        n = rectified.shape[1]
        if n == 0:
            return np.zeros_like(rectified)
        env_blk = _attack_release_envelope_blocks(rectified, attack_ms, release_ms)
        return _upsample_block_envelope(env_blk, n, dtype=np.float64)

    def _ref_envelope(
        rectified: np.ndarray, attack_ms: float, release_ms: float
    ) -> np.ndarray:
        n = rectified.shape[1]
        if n == 0:
            return np.zeros_like(rectified)
        hop = 16
        n_blocks = (n + hop - 1) // hop
        pad_len = n_blocks * hop - n
        padded = (
            np.pad(rectified, ((0, 0), (0, pad_len)), mode="edge")
            if pad_len > 0
            else rectified
        )
        blocks = padded.reshape(2, n_blocks, hop).mean(axis=2, dtype=np.float64)
        fs_blk = SAMPLE_RATE / float(hop)
        a_att = float(np.exp(-1.0 / max(1e-3, (max(0.2, attack_ms) * 1e-3) * fs_blk)))
        a_rel = float(np.exp(-1.0 / max(1e-3, (max(1.0, release_ms) * 1e-3) * fs_blk)))
        env_blk = np.empty((2, n_blocks), dtype=np.float64)
        for ch in range(2):
            y = 0.0
            for i in range(n_blocks):
                v = float(blocks[ch, i])
                y = (
                    (a_att * y + (1.0 - a_att) * v)
                    if v > y
                    else (a_rel * y + (1.0 - a_rel) * v)
                )
                env_blk[ch, i] = y
        src_x = np.arange(n_blocks, dtype=np.float64) * hop
        dst_x = np.arange(n, dtype=np.float64)
        return np.vstack(
            [
                np.interp(dst_x, src_x, env_blk[0]),
                np.interp(dst_x, src_x, env_blk[1]),
            ]
        )

    rng = np.random.default_rng(2026)
    for n in (0, 1, 7, 15, 16, 17, 31, 32, 33, 100, 1001):
        rect_f64 = np.abs(rng.standard_normal((2, n))).astype(np.float64)
        got_f64 = _run_envelope(rect_f64, attack_ms=5.0, release_ms=30.0)
        ref_f64 = _ref_envelope(rect_f64, attack_ms=5.0, release_ms=30.0)
        assert got_f64.shape == (2, n)
        np.testing.assert_allclose(got_f64, ref_f64, atol=1e-12, rtol=1e-12)

        rect_f32 = rect_f64.astype(np.float32)
        got_f32 = _run_envelope(rect_f32, attack_ms=4.0, release_ms=25.0)
        ref_f32 = _ref_envelope(rect_f32, attack_ms=4.0, release_ms=25.0)
        assert got_f32.shape == (2, n)
        np.testing.assert_allclose(got_f32, ref_f32, atol=1e-6, rtol=1e-6)


def test_vocoder_streaming_performance_and_silent_tail_safety() -> None:
    """Optimized 24-band stereo vocoder renders faster than real time, including silent tails and fractional shift."""
    dur = 2.0
    n = round(dur * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    # Active tone in first second, digital silence in second second to exercise subnormal guards.
    mod_sig = (0.4 * np.sin(2.0 * np.pi * 440.0 * t) * (t < 1.0)).astype(np.float32)
    mod_buf = AudioBuffer(np.vstack([mod_sig, mod_sig]))

    # Warmup JIT kernel before timing
    vocoder(
        AudioBuffer(mod_buf.data[:, :4096].copy()),
        carrier="saw",
        bands=24,
        carrier_freq_hz=110.0,
    )

    t0 = time.process_time()
    out = vocoder(
        mod_buf,
        carrier="saw",
        bands=24,
        carrier_freq_hz=110.0,
        formant_shift_bands=1.5,
    )
    cpu_sec = time.process_time() - t0

    assert out.shape == mod_buf.shape
    assert np.all(np.isfinite(out.data))
    # Baseline pre-optimization took ~2.78s (>1.39x real time); optimized path runs well under real time.
    assert cpu_sec < 1.5, (
        f"Expected 2.0s stereo 24-band vocoder to render faster than real time (<1.5s CPU), got {cpu_sec:.3f}s"
    )

    # mix=0.0 dry bypass
    dry_out = vocoder(mod_buf, carrier="saw", bands=24, mix=0.0)
    np.testing.assert_array_equal(dry_out.data, mod_buf.data)


def test_vocoder_unified_lr4_kernel_multichunk_formant_non_multiple_of_16_equivalence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unified _vocoder_lr4_chunk_kernel matches SciPy fallback across chunks, formant shift, and non-multiple-of-16 lengths."""
    import vibewhl.fx.vocal_dsp as vocal_dsp_mod

    # Non-multiple of 16 and > _VOCODER_CHUNK_SIZE to exercise multi-chunk overlap + tail remainder
    n = vocal_dsp_mod._VOCODER_CHUNK_SIZE + 503
    assert n % 16 != 0
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    mod_l = (
        0.35 * np.sin(2.0 * np.pi * 330.0 * t)
        + 0.2
        * np.sin(2.0 * np.pi * 1200.0 * t)
        * (0.5 + 0.5 * np.sin(2.0 * np.pi * 4.0 * t))
    ).astype(np.float32)
    mod_r = (
        0.3 * np.sin(2.0 * np.pi * 440.0 * t + 0.3)
        + 0.2
        * np.sin(2.0 * np.pi * 1600.0 * t)
        * (0.5 + 0.5 * np.cos(2.0 * np.pi * 3.0 * t))
    ).astype(np.float32)
    mod_buf = AudioBuffer(np.vstack([mod_l, mod_r]))

    car_l = (
        0.3 * np.sin(2.0 * np.pi * 110.0 * t) + 0.15 * np.sin(2.0 * np.pi * 550.0 * t)
    ).astype(np.float32)
    car_r = (
        0.3 * np.sin(2.0 * np.pi * 110.5 * t) + 0.15 * np.sin(2.0 * np.pi * 660.0 * t)
    ).astype(np.float32)
    car_buf = AudioBuffer(np.vstack([car_l, car_r]))

    jit_out_1 = vocoder(
        mod_buf,
        carrier=car_buf,
        bands=16,
        formant_shift_bands=1.5,
        attack_ms=4.0,
        release_ms=25.0,
    )
    jit_out_2 = vocoder(
        mod_buf,
        carrier=car_buf,
        bands=16,
        formant_shift_bands=1.5,
        attack_ms=4.0,
        release_ms=25.0,
    )
    assert jit_out_1.shape == (2, n)
    assert np.all(np.isfinite(jit_out_1.data))
    np.testing.assert_array_equal(jit_out_1.data, jit_out_2.data)

    # Compare against non-JIT SciPy sosfiltfilt reference path
    monkeypatch.setattr(vocal_dsp_mod, "_get_jit_kernel", lambda fn: fn)
    ref_out = vocoder(
        mod_buf,
        carrier=car_buf,
        bands=16,
        formant_shift_bands=1.5,
        attack_ms=4.0,
        release_ms=25.0,
    )
    assert ref_out.shape == (2, n)
    assert np.all(np.isfinite(ref_out.data))
    # Interior (away from filter edge transients) matches full-buffer sosfiltfilt closely
    interior = slice(4096, -4096)
    np.testing.assert_allclose(
        jit_out_1.data[:, interior], ref_out.data[:, interior], atol=5e-3, rtol=2e-2
    )
    interior_corr = float(
        np.corrcoef(
            jit_out_1.data[:, interior].ravel(), ref_out.data[:, interior].ravel()
        )[0, 1]
    )
    assert interior_corr > 0.9995
    overall_corr = float(
        np.corrcoef(jit_out_1.data.ravel(), ref_out.data.ravel())[0, 1]
    )
    assert overall_corr > 0.98


def test_formant_shift_default_cepstral_order_peak_accuracy() -> None:
    """Quantitative regression: formant_shift at default settings tracks +4, -4, +7 st within 35 cents."""
    rng = np.random.default_rng(0)
    noise = rng.standard_normal(SAMPLE_RATE * 4)
    b_pk, a_pk = signal.iirpeak(1000.0, Q=1000.0 / 80.0, fs=SAMPLE_RATE)
    res = signal.lfilter(b_pk, a_pk, noise)
    res = (res / max(float(np.max(np.abs(res))), 1e-9) * 0.5).astype(np.float32)
    res_buf = AudioBuffer(np.vstack([res, res]))

    for semi in (4.0, -4.0, 7.0):
        shifted = formant_shift(res_buf, semitones=semi)
        assert shifted.shape == res_buf.shape
        assert np.all(np.isfinite(shifted.data))
        f_psd, pxx = signal.welch(
            shifted.data[0].astype(np.float64), fs=SAMPLE_RATE, nperseg=4096
        )
        mask = (f_psd >= 400.0) & (f_psd <= 2500.0)
        f_m = f_psd[mask]
        lp = np.log(np.maximum(pxx[mask], 1e-20))
        idx = int(np.argmax(lp))
        if 0 < idx < lp.size - 1:
            delta = (
                0.5
                * (lp[idx - 1] - lp[idx + 1])
                / (lp[idx - 1] - 2.0 * lp[idx] + lp[idx + 1])
            )
            peak_hz = float(f_m[idx] + delta * (f_m[1] - f_m[0]))
        else:
            peak_hz = float(f_m[idx])
        target_hz = 1000.0 * (2.0 ** (semi / 12.0))
        cents_err = abs(1200.0 * np.log2(peak_hz / target_hz))
        assert cents_err < 35.0, (
            f"formant_shift({semi:+.0f} st) peak {peak_hz:.1f} Hz vs target {target_hz:.1f} Hz "
            f"(error {cents_err:.1f} cents > 35 cents)"
        )


# ---------------------------------------------------------------------------
# 4. Character Modulation & Tape Delay: tape_delay, rotary_speaker, vibrato
# ---------------------------------------------------------------------------


def test_tape_delay_echoes_and_high_feedback_stability() -> None:
    # Short impulse burst at t=0.05s; echo should appear at t=0.05 + 0.15 = 0.20s
    n = round(0.35 * SAMPLE_RATE)
    arr = np.zeros((2, n), dtype=np.float32)
    burst_start = round(0.05 * SAMPLE_RATE)
    burst_len = round(0.02 * SAMPLE_RATE)
    t_b = np.arange(burst_len, dtype=np.float32) / SAMPLE_RATE
    burst = (0.6 * np.sin(2.0 * np.pi * 600.0 * t_b) * np.hanning(burst_len)).astype(
        np.float32
    )
    arr[:, burst_start : burst_start + burst_len] = burst
    buf = AudioBuffer(arr)

    out = tape_delay(
        buf,
        delay_seconds=0.15,
        feedback=0.5,
        wow=0.35,
        flutter=0.2,
        saturation=0.4,
        mix=0.5,
    )
    assert out.shape == buf.shape
    assert np.all(np.isfinite(out.data))
    # Verify echo energy around 0.20s
    echo_slice = out.data[:, round(0.19 * SAMPLE_RATE) : round(0.24 * SAMPLE_RATE)]
    assert float(np.sqrt(np.mean(echo_slice**2))) > 0.02

    # High feedback stability test (feedback=0.98 must remain finite and bounded)
    hot = tape_delay(
        _sine_buf(440.0, duration_sec=0.45, amp=0.8),
        delay_seconds=0.08,
        feedback=0.98,
        wow=0.5,
        flutter=0.4,
        saturation=0.7,
        mix=1.0,
    )
    assert np.all(np.isfinite(hot.data))
    assert float(np.max(np.abs(hot.data))) < 5.0


def test_rotary_speaker_stereo_modulation_and_presets() -> None:
    # Rich organ-like chord (low + high components across the 800 Hz crossover)
    n = round(0.8 * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    organ = (
        0.25 * np.sin(2.0 * np.pi * 220.0 * t) + 0.25 * np.sin(2.0 * np.pi * 1320.0 * t)
    ).astype(np.float32)
    buf = AudioBuffer(np.vstack([organ, organ]))

    for speed in ("slow", "fast", 3.5):
        out = rotary_speaker(buf, speed=speed)  # type: ignore[arg-type]
        assert out.shape == buf.shape
        assert np.all(np.isfinite(out.data))
        # Stereo horn/drum panning creates L/R difference from dual-mono input
        lr_diff = float(np.sqrt(np.mean((out.data[0] - out.data[1]) ** 2)))
        assert lr_diff > 0.02

    with pytest.raises(ValueError, match="Unknown rotary_speaker speed"):
        rotary_speaker(buf, speed="turbo")  # type: ignore[arg-type]


def test_vibrato_pitch_modulation_and_stereo_phase() -> None:
    tone = _sine_buf(440.0, duration_sec=0.8, amp=0.5)
    out = vibrato(tone, rate_hz=6.0, depth_cents=60.0, stereo_phase_deg=90.0, mix=1.0)
    assert out.shape == tone.shape
    assert np.all(np.isfinite(out.data))

    # Vibrato creates FM sidebands around 440 Hz (at 440 +/- 6 Hz, 440 +/- 12 Hz)
    x = out.data[0].astype(np.float64)[4096:-4096]
    spec = np.abs(np.fft.rfft(x * np.hanning(x.size))) ** 2
    freqs = np.fft.rfftfreq(x.size, d=1.0 / SAMPLE_RATE)
    sideband_e = float(
        np.sum(
            spec[(freqs >= 420.0) & (freqs <= 460.0) & (np.abs(freqs - 440.0) > 3.0)]
        )
    )
    carrier_e = float(np.sum(spec[np.abs(freqs - 440.0) <= 3.0]))
    assert sideband_e > carrier_e * 0.1

    # Stereo phase offset produces distinct L and R channels
    assert float(np.sqrt(np.mean((out.data[0] - out.data[1]) ** 2))) > 0.05

    # Zero depth is clean dry passthrough
    dry_pass = vibrato(tone, depth_cents=0.0)
    assert np.allclose(dry_pass.data, tone.data, atol=1e-6)


# ---------------------------------------------------------------------------
# 5. FXChain integration, exports, and effect_catalog discovery
# ---------------------------------------------------------------------------


def test_fxchain_user_scenarios_and_catalog_exports() -> None:
    tone = _sine_buf(220.0, duration_sec=0.35, amp=0.4)
    pad = _noise_buf(duration_sec=0.35, amp=0.25)

    # Scenario 1: Re-amping through guitar_amp + cabinet_ir
    amp_chain = (
        FXChain()
        .guitar_amp(model="british_crunch", gain=0.7, bass=0.5, mid=0.6, treble=0.6)
        .cabinet_ir(preset="4x12_vintage")
    )
    reamped = amp_chain.process(tone)
    assert reamped.shape == tone.shape
    assert np.all(np.isfinite(reamped.data))

    # Scenario 2: Vocal & character FX chain
    vocal_chain = (
        FXChain()
        .pitch_correct(key="C", scale="minor", retune_speed=0.8)
        .formant_shift(semitones=-2.0)
        .vocoder(carrier=pad, bands=24)
        .tape_delay(wow=0.35, flutter=0.2, saturation=0.4)
        .rotary_speaker()
        .vibrato()
    )
    processed = vocal_chain.process(tone)
    assert processed.shape == tone.shape
    assert np.all(np.isfinite(processed.data))

    # Exports & effect_catalog discovery
    expected_names = (
        "guitar_amp",
        "cabinet_ir",
        "vocoder",
        "pitch_correct",
        "formant_shift",
        "tape_delay",
        "rotary_speaker",
        "vibrato",
    )
    cat = effect_catalog()
    for name in expected_names:
        assert hasattr(vibewhl.fx, name)
        assert name in cat
    assert CABINET_PRESETS == ("1x12_open", "2x12_combo", "4x12_vintage", "8x10_bass")


def test_vocoder_peak_bounded_makeup_and_zero_dbfs_soft_ceiling() -> None:
    """Vocoder keeps -3 dBFS sine modulators strictly below 0 dBFS and matches broadband RMS within 1 dB."""
    amp_m3_dbfs = float(10.0 ** (-3.0 / 20.0))  # ~0.7079
    for freq_hz in (440.0, 1000.0, 3500.0, 9000.0):
        mod = _sine_buf(freq_hz, duration_sec=0.35, amp=amp_m3_dbfs)
        for mix_val in (1.0, 0.5):
            out = vocoder(mod, carrier="saw", bands=24, mix=mix_val)
            assert np.all(np.isfinite(out.data))
            peak = float(np.max(np.abs(out.data)))
            over_count = int(np.sum(np.abs(out.data) > 1.0))
            assert peak < 1.0, (
                f"vocoder({freq_hz} Hz, mix={mix_val}) peak {peak:.4f} >= 1.0 (0 dBFS)"
            )
            assert over_count == 0

    # Broadband modulator should match RMS within 1 dB when peak-unconstrained
    broadband = _noise_buf(duration_sec=0.4, amp=0.12, seed=42)
    out_bb = vocoder(broadband, carrier="saw_noise", bands=24, mix=1.0)
    assert np.all(np.isfinite(out_bb.data))
    in_rms = float(np.sqrt(np.mean(broadband.data.astype(np.float64) ** 2)))
    out_rms = float(np.sqrt(np.mean(out_bb.data.astype(np.float64) ** 2)))
    rms_diff_db = abs(20.0 * np.log10(max(out_rms, 1e-12) / max(in_rms, 1e-12)))
    assert rms_diff_db < 1.0, (
        f"Expected broadband vocoder RMS match within 1.0 dB, got {rms_diff_db:.2f} dB"
    )
