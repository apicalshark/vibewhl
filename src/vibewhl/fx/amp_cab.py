"""Standalone guitar/bass amp simulation and minimum-phase cabinet IR convolution."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np
import soxr
from scipy import signal

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer


@dataclass(frozen=True)
class _AmpVoicing:
    """Internal voicing parameters for a tube amp model."""

    pre_hp_hz: float
    pre_drive_min: float
    pre_drive_max: float
    asymmetry: float
    cascaded_stages: int
    power_drive: float
    bass_hz: float
    mid_hz: float
    mid_q: float
    mid_bias_db: float
    treble_hz: float
    presence_hz: float
    post_lp_hz: float


AMP_MODELS: dict[str, _AmpVoicing] = {
    "clean_twin": _AmpVoicing(
        pre_hp_hz=65.0,
        pre_drive_min=1.0,
        pre_drive_max=4.5,
        asymmetry=0.10,
        cascaded_stages=1,
        power_drive=1.15,
        bass_hz=110.0,
        mid_hz=620.0,
        mid_q=0.9,
        mid_bias_db=-2.0,
        treble_hz=3200.0,
        presence_hz=4500.0,
        post_lp_hz=11000.0,
    ),
    "british_crunch": _AmpVoicing(
        pre_hp_hz=80.0,
        pre_drive_min=2.0,
        pre_drive_max=14.0,
        asymmetry=0.22,
        cascaded_stages=1,
        power_drive=1.85,
        bass_hz=120.0,
        mid_hz=780.0,
        mid_q=1.0,
        mid_bias_db=2.0,
        treble_hz=2800.0,
        presence_hz=3800.0,
        post_lp_hz=9500.0,
    ),
    "modern_high_gain": _AmpVoicing(
        pre_hp_hz=105.0,
        pre_drive_min=4.0,
        pre_drive_max=28.0,
        asymmetry=0.28,
        cascaded_stages=2,
        power_drive=2.2,
        bass_hz=105.0,
        mid_hz=850.0,
        mid_q=1.1,
        mid_bias_db=-1.0,
        treble_hz=3000.0,
        presence_hz=4200.0,
        post_lp_hz=9000.0,
    ),
    "bass_tube": _AmpVoicing(
        pre_hp_hz=30.0,
        pre_drive_min=1.2,
        pre_drive_max=8.0,
        asymmetry=0.18,
        cascaded_stages=1,
        power_drive=1.6,
        bass_hz=80.0,
        mid_hz=420.0,
        mid_q=0.85,
        mid_bias_db=1.5,
        treble_hz=2000.0,
        presence_hz=3200.0,
        post_lp_hz=7500.0,
    ),
}

CABINET_PRESETS: tuple[str, ...] = (
    "1x12_open",
    "2x12_combo",
    "4x12_vintage",
    "8x10_bass",
)


def _biquad_low_shelf(fc: float, gain_db: float, fs: float = SAMPLE_RATE, slope: float = 0.75) -> tuple[np.ndarray, np.ndarray]:
    if abs(gain_db) < 1e-4:
        return np.array([1.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])
    a_lin = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * float(np.clip(fc, 20.0, fs * 0.45)) / fs
    cos_w0 = np.cos(w0)
    sin_w0 = np.sin(w0)
    alpha = sin_w0 * 0.5 * np.sqrt(max(1e-6, (a_lin + 1.0 / a_lin) * (1.0 / slope - 1.0) + 2.0))
    two_sqrt_a_alpha = 2.0 * np.sqrt(a_lin) * alpha
    b0 = a_lin * ((a_lin + 1.0) - (a_lin - 1.0) * cos_w0 + two_sqrt_a_alpha)
    b1 = 2.0 * a_lin * ((a_lin - 1.0) - (a_lin + 1.0) * cos_w0)
    b2 = a_lin * ((a_lin + 1.0) - (a_lin - 1.0) * cos_w0 - two_sqrt_a_alpha)
    a0 = (a_lin + 1.0) + (a_lin - 1.0) * cos_w0 + two_sqrt_a_alpha
    a1 = -2.0 * ((a_lin - 1.0) + (a_lin + 1.0) * cos_w0)
    a2 = (a_lin + 1.0) + (a_lin - 1.0) * cos_w0 - two_sqrt_a_alpha
    return np.array([b0, b1, b2]) / a0, np.array([a0, a1, a2]) / a0


def _biquad_high_shelf(fc: float, gain_db: float, fs: float = SAMPLE_RATE, slope: float = 0.75) -> tuple[np.ndarray, np.ndarray]:
    if abs(gain_db) < 1e-4:
        return np.array([1.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])
    a_lin = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * float(np.clip(fc, 20.0, fs * 0.45)) / fs
    cos_w0 = np.cos(w0)
    sin_w0 = np.sin(w0)
    alpha = sin_w0 * 0.5 * np.sqrt(max(1e-6, (a_lin + 1.0 / a_lin) * (1.0 / slope - 1.0) + 2.0))
    two_sqrt_a_alpha = 2.0 * np.sqrt(a_lin) * alpha
    b0 = a_lin * ((a_lin + 1.0) + (a_lin - 1.0) * cos_w0 + two_sqrt_a_alpha)
    b1 = -2.0 * a_lin * ((a_lin - 1.0) + (a_lin + 1.0) * cos_w0)
    b2 = a_lin * ((a_lin + 1.0) + (a_lin - 1.0) * cos_w0 - two_sqrt_a_alpha)
    a0 = (a_lin + 1.0) - (a_lin - 1.0) * cos_w0 + two_sqrt_a_alpha
    a1 = 2.0 * ((a_lin - 1.0) - (a_lin + 1.0) * cos_w0)
    a2 = (a_lin + 1.0) - (a_lin - 1.0) * cos_w0 - two_sqrt_a_alpha
    return np.array([b0, b1, b2]) / a0, np.array([a0, a1, a2]) / a0


def _biquad_peak(fc: float, gain_db: float, q: float = 1.0, fs: float = SAMPLE_RATE) -> tuple[np.ndarray, np.ndarray]:
    if abs(gain_db) < 1e-4:
        return np.array([1.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])
    a_lin = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * float(np.clip(fc, 20.0, fs * 0.45)) / fs
    cos_w0 = np.cos(w0)
    alpha = np.sin(w0) / (2.0 * max(0.1, q))
    b0 = 1.0 + alpha * a_lin
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * a_lin
    a0 = 1.0 + alpha / a_lin
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / a_lin
    return np.array([b0, b1, b2]) / a0, np.array([a0, a1, a2]) / a0


def _power_sag_envelope(x: np.ndarray, sag: float) -> np.ndarray:
    """Compute a smooth power-supply rail voltage multiplier in `(0.55, 1.0]`."""
    n = x.shape[1]
    if sag <= 1e-4 or n == 0:
        return np.ones(n, dtype=np.float64)
    # Mono rectified power draw estimate smoothed at ~12 Hz (power-supply cap discharge).
    draw = np.sqrt(0.5 * (x[0] ** 2 + x[1] ** 2) + 1e-12)
    sos_env = signal.butter(1, 14.0, btype="lowpass", fs=SAMPLE_RATE, output="sos")
    env = signal.sosfilt(sos_env, draw)
    # Rail drops smoothly up to 45% under heavy sustained load.
    drop = np.clip(sag, 0.0, 1.0) * 0.45 * np.tanh(env * 2.5)
    return np.clip(1.0 - drop, 0.55, 1.0)


_AMP_NONLINEAR_CHUNK_FRAMES = 32_768


def _asymmetric_triode(
    x: np.ndarray,
    drive: float,
    asymmetry: float,
    *,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Asymmetric triode waveshaper generating warm even and odd harmonics in float32."""
    drive_f32 = np.float32(drive)
    bias_f32 = np.float32(asymmetry * 0.35)
    pos_scale = np.float32(1.0 + asymmetry)
    neg_scale = 1.0 - 0.35 * asymmetry
    neg_to_pos_ratio = np.float32(neg_scale / (1.0 + asymmetry))
    inv_neg_scale = np.float32(1.0 / neg_scale)
    # Remove quiescent DC shift at x=0.
    dc_zero = np.float32(np.tanh(asymmetry * 0.35 * (1.0 + asymmetry)))

    if out is None:
        y = np.multiply(x, drive_f32, dtype=np.float32)
    else:
        np.multiply(x, drive_f32, out=out)
        y = out

    y += bias_f32
    # Asymmetric soft-clip: positive half saturates slightly earlier (grid conduction).
    neg_mask = y < 0.0
    y *= pos_scale
    y[neg_mask] *= neg_to_pos_ratio
    np.tanh(y, out=y)
    y[neg_mask] *= inv_neg_scale
    y -= dc_zero
    return y


def _amp_nonlinear_stage(
    x: np.ndarray,
    supply_env: np.ndarray,
    *,
    voicing: _AmpVoicing,
    pre_drive: float,
    os_factor: int,
) -> np.ndarray:
    """Apply oversampled asymmetric preamp + sag-modulated power-amp saturation."""
    n = x.shape[1]
    if n == 0:
        return x.astype(np.float64, copy=True)

    fs_os = SAMPLE_RATE * os_factor
    n_channels = x.shape[0]
    supply_env_f32 = np.asarray(supply_env, dtype=np.float32)

    if os_factor > 1:
        up_frames = np.asarray(
            soxr.resample(
                np.ascontiguousarray(x.T, dtype=np.float32),
                SAMPLE_RATE,
                fs_os,
                quality="HQ",
            ),
            dtype=np.float32,
        )
        if not up_frames.flags.writeable or not up_frames.flags.c_contiguous:
            up_frames = np.ascontiguousarray(up_frames, dtype=np.float32)
        n_os = up_frames.shape[0]
        if n_os == 0:
            return np.zeros((n_channels, n), dtype=np.float64)
        out_1x: np.ndarray | None = None
    else:
        up_frames = None
        n_os = n
        out_1x = np.empty((n_channels, n), dtype=np.float64)

    dc_sos = signal.butter(1, 18.0, btype="highpass", fs=fs_os, output="sos")
    has_stage2 = voicing.cascaded_stages >= 2
    if has_stage2:
        # Interstage coupling filter + second triode gain stage for modern high gain.
        couple_sos = signal.butter(1, 110.0, btype="highpass", fs=fs_os, output="sos")
        stage1_sos = np.vstack([dc_sos, couple_sos])
        stage2_drive = 1.0 + 0.35 * float(np.sqrt(pre_drive))
        stage2_asym = voicing.asymmetry * 0.8
        zi_dc2 = np.zeros((dc_sos.shape[0], n_channels, 2), dtype=np.float64)
    else:
        stage1_sos = dc_sos
        stage2_drive = 0.0
        stage2_asym = 0.0
        zi_dc2 = None

    zi_stage1 = np.zeros((stage1_sos.shape[0], n_channels, 2), dtype=np.float64)
    power_drive_f32 = np.float32(voicing.power_drive)

    chunk_frames = min(_AMP_NONLINEAR_CHUNK_FRAMES, n_os)
    chunk_buf = np.empty((n_channels, chunk_frames), dtype=np.float32)
    env_scale = (n - 1) / (n_os - 1) if (os_factor > 1 and n > 1 and n_os > 1) else 0.0
    const_rail = np.float32(supply_env_f32[0])

    for start in range(0, n_os, chunk_frames):
        end = min(start + chunk_frames, n_os)
        chunk_len = end - start
        chunk = chunk_buf[:, :chunk_len]

        if up_frames is not None:
            chunk[:] = up_frames[start:end].T
        else:
            chunk[:] = x[:, start:end]

        # Stage 1: Preamp triode stage(s) with stateful float64 highpass filtering
        _asymmetric_triode(chunk, pre_drive, voicing.asymmetry, out=chunk)
        y_f64, zi_stage1 = signal.sosfilt(stage1_sos, chunk, axis=1, zi=zi_stage1)
        chunk[:] = y_f64
        if has_stage2:
            _asymmetric_triode(chunk, stage2_drive, stage2_asym, out=chunk)
            y_f64, zi_dc2 = signal.sosfilt(dc_sos, chunk, axis=1, zi=zi_dc2)
            chunk[:] = y_f64

        # Stage 2: Push-pull power amp with dynamic power-supply sag
        chunk *= power_drive_f32
        if os_factor == 1:
            rail_chunk: np.ndarray | np.float32 = supply_env_f32[start:end][np.newaxis, :]
        elif n == 1 or n_os <= 1:
            rail_chunk = const_rail
        else:
            pos = np.minimum(np.arange(start, end, dtype=np.float64) * env_scale, float(n - 1))
            idx0 = pos.astype(np.intp)
            idx1 = np.minimum(idx0 + 1, n - 1)
            frac = (pos - idx0).astype(np.float32)
            s0 = supply_env_f32[idx0]
            rail_chunk = (s0 + frac * (supply_env_f32[idx1] - s0))[np.newaxis, :]

        chunk /= rail_chunk
        np.tanh(chunk, out=chunk)
        chunk *= rail_chunk

        if up_frames is not None:
            up_frames[start:end] = chunk.T
        else:
            assert out_1x is not None
            out_1x[:, start:end] = chunk

    if up_frames is not None:
        down = soxr.resample(
            up_frames,
            fs_os,
            SAMPLE_RATE,
            quality="HQ",
        ).T.astype(np.float64)
        if down.shape[1] < n:
            down = np.pad(down, ((0, 0), (0, n - down.shape[1])))
        return down[:, :n]

    assert out_1x is not None
    return out_1x


def guitar_amp(
    buf: AudioBuffer,
    *,
    model: Literal["clean_twin", "british_crunch", "modern_high_gain", "bass_tube"] = "british_crunch",
    gain: float = 0.5,
    bass: float = 0.5,
    mid: float = 0.5,
    treble: float = 0.5,
    presence: float = 0.5,
    sag: float = 0.25,
    output_db: float = 0.0,
    mix: float = 1.0,
    oversample: int = 4,
) -> AudioBuffer:
    """Standalone guitar/bass tube amplifier with 4x oversampled waveshaping and 3-band tone stack.

    Args:
        buf: Canonical `(2, N)` float32 48 kHz input buffer.
        model: Amp voicing (`"clean_twin"`, `"british_crunch"`, `"modern_high_gain"`, `"bass_tube"`).
        gain: Preamp drive amount in `0.0..1.0`.
        bass: Low-band tone stack control in `0.0..1.0` (`0.5` = flat).
        mid: Mid-band tone stack control in `0.0..1.0` (`0.5` = flat).
        treble: High-band tone stack control in `0.0..1.0` (`0.5` = flat).
        presence: Power-amp negative-feedback presence control in `0.0..1.0` (`0.5` = flat).
        sag: Power-supply compression/sag amount in `0.0..1.0`.
        output_db: Output trim in dB.
        mix: Dry/wet blend in `0.0..1.0`.
        oversample: Oversampling factor around nonlinear waveshaping (default `4`).
    """
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)

    model_key = str(model).strip().lower()
    if model_key not in AMP_MODELS:
        valid = ", ".join(sorted(AMP_MODELS))
        raise ValueError(f"Unknown guitar_amp model '{model}'. Valid: {valid}")

    m = float(np.clip(mix, 0.0, 1.0))
    if m <= 0.0:
        return AudioBuffer(buf.data.copy())

    voicing = AMP_MODELS[model_key]
    dry = buf.data.astype(np.float64)
    in_rms = float(np.sqrt(np.mean(dry**2)))
    if in_rms <= 1e-12:
        return AudioBuffer(buf.data.copy())

    # 1. Input conditioning highpass (keeps low end tight before distortion)
    sos_pre_hp = signal.butter(2, voicing.pre_hp_hz, btype="highpass", fs=SAMPLE_RATE, output="sos")
    conditioned = signal.sosfilt(sos_pre_hp, dry, axis=1)

    # 2. Power-sag rail envelope
    sag_amt = float(np.clip(sag, 0.0, 1.0))
    supply_env = _power_sag_envelope(conditioned, sag_amt)

    # 3. 4x oversampled asymmetric preamp + sag-modulated power-amp saturation
    g = float(np.clip(gain, 0.0, 1.0))
    pre_drive = voicing.pre_drive_min + (voicing.pre_drive_max - voicing.pre_drive_min) * (g**1.5)
    os_factor = int(max(1, min(8, oversample)))
    wet = _amp_nonlinear_stage(
        conditioned,
        supply_env,
        voicing=voicing,
        pre_drive=pre_drive,
        os_factor=os_factor,
    )

    # 4. 3-band amp tone stack + presence + gentle power-transformer HF rolloff
    bass_db = (float(np.clip(bass, 0.0, 1.0)) - 0.5) * 18.0
    mid_db = (float(np.clip(mid, 0.0, 1.0)) - 0.5) * 18.0 + voicing.mid_bias_db
    treble_db = (float(np.clip(treble, 0.0, 1.0)) - 0.5) * 18.0
    pres_db = (float(np.clip(presence, 0.0, 1.0)) - 0.5) * 12.0

    for b, a in (
        _biquad_low_shelf(voicing.bass_hz, bass_db),
        _biquad_peak(voicing.mid_hz, mid_db, q=voicing.mid_q),
        _biquad_high_shelf(voicing.treble_hz, treble_db),
        _biquad_high_shelf(voicing.presence_hz, pres_db),
    ):
        wet = signal.lfilter(b, a, wet, axis=1)

    sos_post_lp = signal.butter(2, voicing.post_lp_hz, btype="lowpass", fs=SAMPLE_RATE, output="sos")
    wet = signal.sosfilt(sos_post_lp, wet, axis=1)

    # 5. Gentle level compensation so output sits in a musical range + user output_db
    out_rms = float(np.sqrt(np.mean(wet**2)))
    if out_rms > 1e-12:
        # Preserve dynamic feel while preventing massive +18 dB jumps at high gain.
        target_rms = min(0.45, max(in_rms, in_rms * (1.0 + 0.35 * g)))
        wet = wet * (target_rms / out_rms)

    wet = wet * (10.0 ** (float(output_db) / 20.0))

    out = dry * (1.0 - m) + wet * m
    # Soft safety ceiling above +/-4.0
    mag = np.abs(out)
    over = mag > 4.0
    if np.any(over):
        out = out.copy()
        out[over] = np.sign(out[over]) * (4.0 + np.tanh(mag[over] - 4.0))
    return AudioBuffer(out.astype(np.float32))


def _minimum_phase_from_magnitude(mag_rfft: np.ndarray, ir_len: int) -> np.ndarray:
    """Convert a one-sided magnitude spectrum (length N_fft//2 + 1) to a minimum-phase IR."""
    n_fft = (mag_rfft.size - 1) * 2
    log_mag = np.log(np.maximum(mag_rfft, 1e-6))
    cepstrum = np.fft.irfft(log_mag, n=n_fft)
    # Causal minimum-phase cepstral window: keep DC and Nyquist, double positive quefrencies, zero negative.
    win = np.zeros(n_fft, dtype=np.float64)
    win[0] = 1.0
    win[1 : n_fft // 2] = 2.0
    win[n_fft // 2] = 1.0
    min_phase_spec = np.exp(np.fft.rfft(cepstrum * win, n=n_fft))
    ir = np.fft.irfft(min_phase_spec, n=n_fft)[:ir_len].astype(np.float64)
    # Smooth half-Hann tail fade over final 15% of samples to eliminate truncation clicks.
    fade_len = max(8, ir_len // 7)
    fade = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade_len, dtype=np.float64)))
    ir[-fade_len:] *= fade
    return ir


def _bell_db(freqs: np.ndarray, center_hz: float, gain_db: float, width_oct: float) -> np.ndarray:
    """Smooth log-frequency Gaussian bell curve in dB."""
    ratio = np.maximum(freqs, 1.0) / max(center_hz, 1.0)
    oct_dist = np.log2(ratio)
    return gain_db * np.exp(-0.5 * (oct_dist / max(0.08, width_oct)) ** 2)


@lru_cache(maxsize=16)
def _generate_cabinet_ir_cached(preset: str = "4x12_vintage") -> np.ndarray:
    """Synthesize a stereo minimum-phase speaker cabinet impulse response `(2, M)` @ 48 kHz."""
    if preset not in CABINET_PRESETS:
        valid = ", ".join(CABINET_PRESETS)
        raise ValueError(f"Unknown cabinet_ir preset '{preset}'. Valid: {valid}")

    n_fft = 2048
    ir_len = 512  # ~10.7 ms — natural close-miked speaker cabinet decay
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / SAMPLE_RATE)
    f_safe = np.maximum(freqs, 1.0)

    if preset == "1x12_open":
        hp = 1.0 / np.sqrt(1.0 + (110.0 / f_safe) ** 6)
        lp = 1.0 / np.sqrt(1.0 + (f_safe / 3900.0) ** 8)
        eq_db = (
            _bell_db(f_safe, 145.0, 3.5, 0.35)
            + _bell_db(f_safe, 600.0, -2.0, 0.5)
            + _bell_db(f_safe, 2300.0, 4.0, 0.45)
            + _bell_db(f_safe, 4400.0, -6.0, 0.3)
        )
    elif preset == "2x12_combo":
        hp = 1.0 / np.sqrt(1.0 + (95.0 / f_safe) ** 6)
        lp = 1.0 / np.sqrt(1.0 + (f_safe / 4100.0) ** 8)
        eq_db = (
            _bell_db(f_safe, 130.0, 4.0, 0.4)
            + _bell_db(f_safe, 450.0, -1.5, 0.5)
            + _bell_db(f_safe, 2600.0, 4.5, 0.45)
            + _bell_db(f_safe, 3800.0, -4.5, 0.25)
        )
    elif preset == "4x12_vintage":
        hp = 1.0 / np.sqrt(1.0 + (82.0 / f_safe) ** 6)
        lp = 1.0 / np.sqrt(1.0 + (f_safe / 3700.0) ** 8)
        eq_db = (
            _bell_db(f_safe, 108.0, 5.0, 0.35)
            + _bell_db(f_safe, 400.0, -3.0, 0.5)
            + _bell_db(f_safe, 2100.0, 5.5, 0.45)
            + _bell_db(f_safe, 3500.0, -5.0, 0.22)
        )
    else:  # "8x10_bass"
        hp = 1.0 / np.sqrt(1.0 + (42.0 / f_safe) ** 4)
        lp = 1.0 / np.sqrt(1.0 + (f_safe / 3100.0) ** 6)
        eq_db = (
            _bell_db(f_safe, 72.0, 4.5, 0.45)
            + _bell_db(f_safe, 190.0, 3.0, 0.45)
            + _bell_db(f_safe, 750.0, -2.5, 0.5)
            + _bell_db(f_safe, 1800.0, 2.0, 0.4)
        )

    # Normalize passband (200 Hz..2500 Hz) average magnitude to ~1.0 so cab level is consistent.
    mag_base = hp * lp * (10.0 ** (eq_db / 20.0))
    passband = (freqs >= 200.0) & (freqs <= 2500.0)
    pb_mean = float(np.mean(mag_base[passband])) if np.any(passband) else 1.0
    if pb_mean > 1e-9:
        mag_base = mag_base / pb_mean

    # Subtle stereo off-axis mic variation on right channel for natural stereo depth.
    mag_l = mag_base
    mag_r = mag_base * (10.0 ** (_bell_db(f_safe, 2400.0, -1.2, 0.4) / 20.0))

    ir_l = _minimum_phase_from_magnitude(mag_l, ir_len)
    ir_r = _minimum_phase_from_magnitude(mag_r, ir_len)
    return np.vstack([ir_l, ir_r]).astype(np.float32)


def generate_cabinet_ir(preset: str = "4x12_vintage") -> np.ndarray:
    """Return a writable `(2, M)` float32 minimum-phase cabinet impulse response at 48 kHz."""
    return _generate_cabinet_ir_cached(preset).copy()


def cabinet_ir(
    buf: AudioBuffer,
    *,
    preset: str = "4x12_vintage",
    ir_path: str | Path | None = None,
    mix: float = 1.0,
    output_db: float = 0.0,
) -> AudioBuffer:
    """Speaker cabinet IR convolution using synthesized minimum-phase presets or custom WAV IRs.

    Args:
        buf: Canonical `(2, N)` float32 48 kHz input buffer.
        preset: Built-in minimum-phase cab preset (`"1x12_open"`, `"2x12_combo"`, `"4x12_vintage"`, `"8x10_bass"`).
        ir_path: Optional path to a custom `.wav` impulse response loaded via `AudioBuffer.load_wav`.
        mix: Dry/wet blend in `0.0..1.0`.
        output_db: Output trim in dB.
    """
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)

    m = float(np.clip(mix, 0.0, 1.0))
    if m <= 0.0:
        return AudioBuffer(buf.data.copy())

    if ir_path is not None:
        ir_buf = AudioBuffer.load_wav(ir_path)
        if ir_buf.num_samples == 0:
            return AudioBuffer(buf.data.copy())
        ir = ir_buf.data.astype(np.float64, copy=True)
        # Normalize each channel to unit L2 energy (matching reverb.py custom IR convention).
        for ch in range(2):
            ch_norm = float(np.sqrt(np.sum(ir[ch] ** 2)))
            if ch_norm > 1e-12:
                ir[ch] /= ch_norm
    else:
        ir = _generate_cabinet_ir_cached(preset).astype(np.float64)

    n = buf.num_samples
    dry = buf.data.astype(np.float64)
    wet_l = signal.fftconvolve(dry[0], ir[0], mode="full")[:n]
    wet_r = signal.fftconvolve(dry[1], ir[1], mode="full")[:n]
    wet = np.vstack([wet_l, wet_r]) * (10.0 ** (float(output_db) / 20.0))

    out = dry * (1.0 - m) + wet * m
    mag = np.abs(out)
    over = mag > 4.0
    if np.any(over):
        out = out.copy()
        out[over] = np.sign(out[over]) * (4.0 + np.tanh(mag[over] - 4.0))
    return AudioBuffer(out.astype(np.float32))
