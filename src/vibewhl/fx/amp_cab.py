"""Standalone guitar/bass amp simulation and minimum-phase cabinet IR convolution."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np

from vibewhl.core._biquad import coeffs_to_ba, rbj_biquad_coeffs
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.dsp import (
    ANTI_DENORMAL_OFFSET,
    SILENCE_FLUSH_THRESHOLD,
    oversample_pad_length,
    oversampled_process,
    safe_lfilter,
    safe_sosfilt,
    validate_oversample,
)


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


def _biquad_low_shelf(
    fc: float, gain_db: float, fs: float = SAMPLE_RATE, slope: float = 0.75
) -> tuple[np.ndarray, np.ndarray]:
    return coeffs_to_ba(
        rbj_biquad_coeffs(
            "low_shelf",
            fc,
            gain_db=gain_db,
            slope=slope,
            fs=fs,
            fc_min=20.0,
            bypass_db=1e-4,
        )
    )


def _biquad_high_shelf(
    fc: float, gain_db: float, fs: float = SAMPLE_RATE, slope: float = 0.75
) -> tuple[np.ndarray, np.ndarray]:
    return coeffs_to_ba(
        rbj_biquad_coeffs(
            "high_shelf",
            fc,
            gain_db=gain_db,
            slope=slope,
            fs=fs,
            fc_min=20.0,
            bypass_db=1e-4,
        )
    )


def _biquad_peak(
    fc: float, gain_db: float, q: float = 1.0, fs: float = SAMPLE_RATE
) -> tuple[np.ndarray, np.ndarray]:
    return coeffs_to_ba(
        rbj_biquad_coeffs(
            "peak",
            fc,
            q=q,
            gain_db=gain_db,
            fs=fs,
            fc_min=20.0,
            q_min=0.1,
            bypass_db=1e-4,
        )
    )


def _power_sag_envelope(x: np.ndarray, sag: float) -> np.ndarray:
    """Compute a smooth power-supply rail voltage multiplier in `(0.55, 1.0]`."""
    from scipy import signal

    n = x.shape[1]
    if sag <= 1e-4 or n == 0:
        return np.ones(n, dtype=np.float64)
    # Mono rectified power draw estimate smoothed at ~12 Hz (power-supply cap discharge).
    draw = np.sqrt(0.5 * (x[0] ** 2 + x[1] ** 2) + 1e-12)
    sos_env = signal.butter(1, 14.0, btype="lowpass", fs=SAMPLE_RATE, output="sos")
    env = safe_sosfilt(sos_env, draw)
    # Rail drops smoothly up to 45% under heavy sustained load.
    drop = np.clip(sag, 0.0, 1.0) * 0.45 * np.tanh(env * 2.5)
    return np.clip(1.0 - drop, 0.55, 1.0)


def _amp_nonlinear_stage(
    x: np.ndarray,
    supply_env: np.ndarray,
    *,
    voicing: _AmpVoicing,
    pre_drive: float,
    os_factor: int,
) -> np.ndarray:
    """Apply oversampled asymmetric preamp + sag-modulated power-amp saturation."""
    from scipy import signal

    n = x.shape[1]
    if n == 0:
        return x.astype(np.float64, copy=True)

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

    # Stack adjacent SOS sections into at most 2 contiguous SOS arrays
    stage1_list = [dc_sos]
    if couple_sos is not None:
        stage1_list.append(couple_sos)
    if miller_sos is not None:
        stage1_list.append(miller_sos)
    sos_1 = np.ascontiguousarray(np.vstack(stage1_list), dtype=np.float64)

    sos_2: np.ndarray | None = None
    if couple_sos is not None:
        stage2_list = [dc_sos]
        if miller_sos is not None:
            stage2_list.append(miller_sos)
        sos_2 = np.ascontiguousarray(np.vstack(stage2_list), dtype=np.float64)

    pre_drive_f32 = np.float32(pre_drive)
    bias1_f32 = np.float32(voicing.asymmetry * 0.45)
    tanh_bias1_f32 = np.float32(math.tanh(voicing.asymmetry * 0.45))
    drive2_f32 = np.float32(1.0 + 0.35 * math.sqrt(pre_drive))
    bias2_f32 = np.float32(voicing.asymmetry * 0.8 * 0.45)
    tanh_bias2_f32 = np.float32(math.tanh(voicing.asymmetry * 0.8 * 0.45))
    power_drive_f32 = np.float32(voicing.power_drive)

    def _process(up: np.ndarray) -> np.ndarray:
        n_os = up.shape[0]
        n_ch = up.shape[1]
        if n_os == 0:
            return up

        chunk = 32768
        zi_1 = np.zeros((sos_1.shape[0], 2, n_ch), dtype=np.float64)
        zi_2 = (
            np.zeros((sos_2.shape[0], 2, n_ch), dtype=np.float64)
            if sos_2 is not None
            else None
        )
        y64_buf = np.empty((min(chunk, n_os), n_ch), dtype=np.float64)
        abs_buf = np.empty((min(chunk, n_os), n_ch), dtype=np.float64)

        env_n = env_work.size
        scale = float(env_n - 1) / float(max(1, n_os - 1)) if env_n > 1 else 0.0

        for start in range(0, n_os, chunk):
            end = min(start + chunk, n_os)
            c_len = end - start
            y32 = up[start:end]

            # Chunk-local rail interpolation (avoids full-length linspace/interp)
            if n_os == env_n:
                rail = env_work[start:end].astype(np.float32)[:, np.newaxis]
            elif env_n <= 1:
                rail_val = np.float32(env_work[0] if env_n == 1 else 1.0)
                rail = np.full((c_len, 1), rail_val, dtype=np.float32)
            else:
                idx_f = np.arange(start, end, dtype=np.float64) * scale
                i0 = np.floor(idx_f).astype(np.intp)
                i1 = np.minimum(i0 + 1, env_n - 1)
                frac = idx_f - i0
                rail = (env_work[i0] + frac * (env_work[i1] - env_work[i0])).astype(
                    np.float32
                )[:, np.newaxis]

            # Stage 1: in-place float32 asymmetric triode waveshaper
            y32 *= pre_drive_f32
            y32 += bias1_f32
            np.tanh(y32, out=y32)
            y32 -= tanh_bias1_f32

            # Stateful float64 SOS pass 1 with anti-denormal offset & flush
            y64 = y64_buf[:c_len]
            ab = abs_buf[:c_len]
            np.copyto(y64, y32)
            y64 += ANTI_DENORMAL_OFFSET
            y64, zi_1 = signal.sosfilt(sos_1, y64, axis=0, zi=zi_1)
            np.abs(y64, out=ab)
            np.copyto(y64, 0.0, where=ab < SILENCE_FLUSH_THRESHOLD)

            if sos_2 is not None and zi_2 is not None:
                # Stage 2: second cascaded triode waveshaper + stateful float64 SOS pass 2
                y32[...] = y64
                y32 *= drive2_f32
                y32 += bias2_f32
                np.tanh(y32, out=y32)
                y32 -= tanh_bias2_f32

                np.copyto(y64, y32)
                y64 += ANTI_DENORMAL_OFFSET
                y64, zi_2 = signal.sosfilt(sos_2, y64, axis=0, zi=zi_2)
                np.abs(y64, out=ab)
                np.copyto(y64, 0.0, where=ab < SILENCE_FLUSH_THRESHOLD)

            # Push-pull power amp with dynamic power-supply sag in-place in float32
            y32[...] = y64
            y32 *= power_drive_f32
            y32 /= rail
            np.tanh(y32, out=y32)
            y32 *= rail

        return up

    return oversampled_process(x, _process, oversample=os_factor, frames_first=True)


def guitar_amp(
    buf: AudioBuffer,
    *,
    model: Literal[
        "clean_twin", "british_crunch", "modern_high_gain", "bass_tube"
    ] = "british_crunch",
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
    from scipy import signal

    os_factor = validate_oversample(oversample)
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
    sos_pre_hp = signal.butter(
        2, voicing.pre_hp_hz, btype="highpass", fs=SAMPLE_RATE, output="sos"
    )
    conditioned = safe_sosfilt(sos_pre_hp, dry, axis=1)

    # 2. Power-sag rail envelope
    sag_amt = float(np.clip(sag, 0.0, 1.0))
    supply_env = _power_sag_envelope(conditioned, sag_amt)

    # 3. Oversampled asymmetric preamp + sag-modulated power-amp saturation
    g = float(np.clip(gain, 0.0, 1.0))
    pre_drive = voicing.pre_drive_min + (
        voicing.pre_drive_max - voicing.pre_drive_min
    ) * (g**1.5)
    effective_os = (
        8
        if (os_factor == 4 and (voicing.cascaded_stages >= 2 or pre_drive > 5.0))
        else os_factor
    )
    wet = _amp_nonlinear_stage(
        conditioned,
        supply_env,
        voicing=voicing,
        pre_drive=pre_drive,
        os_factor=effective_os,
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
        wet = safe_lfilter(b, a, wet, axis=1)

    sos_post_lp = signal.butter(
        2, voicing.post_lp_hz, btype="lowpass", fs=SAMPLE_RATE, output="sos"
    )
    wet = safe_sosfilt(sos_post_lp, wet, axis=1)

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


def _bell_db(
    freqs: np.ndarray, center_hz: float, gain_db: float, width_oct: float
) -> np.ndarray:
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
    from scipy import signal

    if buf.num_samples == 0:
        return AudioBuffer.silence(0)

    m = float(np.clip(mix, 0.0, 1.0))
    if m <= 0.0:
        return AudioBuffer(buf.data.copy())

    if ir_path is not None:
        from vibewhl.core._asset_resolver import resolve_asset_path
        from vibewhl.core.errors import CorruptAudioError

        resolved_ir = resolve_asset_path(
            ir_path,
            asset_type="ir",
            source_surface="cabinet_ir",
            must_exist=True,
        )
        assert resolved_ir is not None
        try:
            ir_buf = AudioBuffer.load_wav(resolved_ir)
        except Exception as exc:
            from vibewhl.core.errors import VibewhlError

            if isinstance(exc, VibewhlError):
                raise
            raise CorruptAudioError(
                f"Failed to load cabinet IR '{resolved_ir}': {exc}",
                path=str(resolved_ir),
                hint="Provide a valid WAV impulse response file.",
            ) from exc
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
