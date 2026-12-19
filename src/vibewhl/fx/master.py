"""Iterative LUFS + 4x oversampled ITU-R BS.1770 true-peak mastering."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pyloudnorm as pyln
import soxr
from pedalboard import (
    BrickwallLimiter,
    Compressor,
    Gain,
    HighpassFilter,
    HighShelfFilter,
    LowShelfFilter,
    PeakFilter,
    Pedalboard,
)
from scipy import signal

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer


@dataclass(frozen=True)
class MasterLook:
    """LYNX-inspired 5-stage studio mastering preset (7-band EQ + 3-band MBC + tone/width)."""

    name: str
    low_110_db: float = 0.0
    mud_300_db: float = 0.0
    mid_1200_db: float = 0.0
    deharsh_2800_db: float = -1.5
    pres_4000_db: float = 0.0
    air_10000_db: float = 0.0
    mb_ratio_lo: float = 2.0
    mb_ratio_mid: float = 2.2
    mb_ratio_hi: float = 2.5
    tape_warmth: float = 0.0  # 0.0..1.0 explicit warm tape saturation
    stereo_width: float = 1.0


MASTER_LOOKS: dict[str, MasterLook] = {
    "balanced": MasterLook(
        "balanced",
        low_110_db=1.0,
        mud_300_db=-1.0,
        deharsh_2800_db=-1.5,
        pres_4000_db=-0.5,
        air_10000_db=0.0,
    ),
    "warm_tape": MasterLook(
        "warm_tape",
        low_110_db=2.4,
        mud_300_db=-1.4,
        mid_1200_db=-0.6,
        deharsh_2800_db=-2.2,
        pres_4000_db=-1.6,
        air_10000_db=-1.8,
        mb_ratio_lo=2.2,
        mb_ratio_mid=2.4,
        mb_ratio_hi=3.0,
        tape_warmth=0.45,
        stereo_width=1.04,
    ),
    "punchy": MasterLook(
        "punchy",
        low_110_db=2.8,
        mud_300_db=-1.8,
        mid_1200_db=-0.8,
        deharsh_2800_db=-2.0,
        pres_4000_db=-1.0,
        air_10000_db=-0.6,
        mb_ratio_lo=2.0,
        mb_ratio_mid=2.5,
        mb_ratio_hi=2.8,
        tape_warmth=0.20,
        stereo_width=1.06,
    ),
    "gentle": MasterLook(
        "gentle",
        low_110_db=0.6,
        mud_300_db=-0.6,
        deharsh_2800_db=-1.0,
        mb_ratio_lo=1.5,
        mb_ratio_mid=1.6,
        mb_ratio_hi=1.8,
    ),
    "loud": MasterLook(
        "loud",
        low_110_db=2.2,
        mud_300_db=-1.6,
        mid_1200_db=-0.8,
        deharsh_2800_db=-2.4,
        pres_4000_db=-1.2,
        air_10000_db=-1.0,
        mb_ratio_lo=2.6,
        mb_ratio_mid=3.0,
        mb_ratio_hi=3.2,
        tape_warmth=0.30,
        stereo_width=1.05,
    ),
    "clarity": MasterLook(
        "clarity",
        low_110_db=1.2,
        mud_300_db=-2.0,
        deharsh_2800_db=-1.8,
        pres_4000_db=0.5,
        air_10000_db=1.2,
    ),
    "wide": MasterLook(
        "wide",
        low_110_db=1.5,
        mud_300_db=-1.2,
        deharsh_2800_db=-1.8,
        air_10000_db=0.5,
        stereo_width=1.18,
    ),
    "cinematic": MasterLook(
        "cinematic",
        low_110_db=2.0,
        mud_300_db=-1.2,
        deharsh_2800_db=-1.5,
        pres_4000_db=-0.5,
        air_10000_db=0.6,
        mb_ratio_lo=1.8,
        mb_ratio_mid=2.0,
        mb_ratio_hi=2.2,
        stereo_width=1.12,
    ),
    "jpop_commercial": MasterLook(
        "jpop_commercial",
        low_110_db=1.8,
        mud_300_db=-2.0,
        mid_1200_db=-0.5,
        deharsh_2800_db=-2.2,
        pres_4000_db=0.8,
        air_10000_db=1.4,
        mb_ratio_lo=2.6,
        mb_ratio_mid=3.0,
        mb_ratio_hi=3.4,
        tape_warmth=0.18,
        stereo_width=1.08,
    ),
    "jpop_streaming": MasterLook(
        "jpop_streaming",
        low_110_db=1.4,
        mud_300_db=-1.6,
        mid_1200_db=-0.3,
        deharsh_2800_db=-1.8,
        pres_4000_db=0.6,
        air_10000_db=1.0,
        mb_ratio_lo=2.1,
        mb_ratio_mid=2.4,
        mb_ratio_hi=2.6,
        tape_warmth=0.12,
        stereo_width=1.06,
    ),
}


def _apply_3band_mbc(
    data: np.ndarray,
    *,
    ratio_lo: float,
    ratio_mid: float,
    ratio_hi: float,
) -> np.ndarray:
    """Clean Linkwitz-Riley-style 3-band multiband compression (200 Hz & 4000 Hz crossovers)."""
    x = data.astype(np.float64)
    sos_lo = signal.butter(2, 200.0, btype="lowpass", fs=SAMPLE_RATE, output="sos")
    sos_hi = signal.butter(2, 4000.0, btype="highpass", fs=SAMPLE_RATE, output="sos")
    b_lo = signal.sosfilt(sos_lo, x, axis=1)
    b_hi = signal.sosfilt(sos_hi, x, axis=1)
    b_mid = x - b_lo - b_hi

    def _comp_band_inplace(band: np.ndarray, ratio: float, thresh: float, att_hz: float) -> np.ndarray:
        if ratio <= 1.01:
            return band
        env_sos = signal.butter(1, att_hz, btype="lowpass", fs=SAMPLE_RATE, output="sos")
        env = signal.sosfilt(env_sos, np.abs(band), axis=1)
        np.maximum(env, 1e-5, out=env)
        above = env > thresh
        env_above = env[above]
        band[above] *= (thresh + (env_above - thresh) / ratio) / env_above
        return band

    out = _comp_band_inplace(b_lo, ratio_lo, thresh=0.22, att_hz=12.0)
    out += _comp_band_inplace(b_mid, ratio_mid, thresh=0.18, att_hz=18.0)
    del b_mid
    out += _comp_band_inplace(b_hi, ratio_hi, thresh=0.12, att_hz=28.0)
    del b_hi
    return out.astype(np.float32)


def _apply_master_look(buf: AudioBuffer, look: MasterLook) -> AudioBuffer:
    """Apply 7-band EQ + 3-band Multiband Comp + optional warm tape & width."""
    eq_board = Pedalboard([
        HighpassFilter(cutoff_frequency_hz=25.0),
        LowShelfFilter(cutoff_frequency_hz=110.0, gain_db=look.low_110_db),
        PeakFilter(cutoff_frequency_hz=300.0, gain_db=look.mud_300_db, q=1.2),
        PeakFilter(cutoff_frequency_hz=1200.0, gain_db=look.mid_1200_db, q=1.0),
        PeakFilter(cutoff_frequency_hz=2800.0, gain_db=look.deharsh_2800_db, q=1.8),
        PeakFilter(cutoff_frequency_hz=4000.0, gain_db=look.pres_4000_db, q=1.4),
        HighShelfFilter(cutoff_frequency_hz=10000.0, gain_db=look.air_10000_db),
    ])
    eq_data = eq_board(buf.data, SAMPLE_RATE).astype(np.float32)
    mb_data = _apply_3band_mbc(
        eq_data,
        ratio_lo=look.mb_ratio_lo,
        ratio_mid=look.mb_ratio_mid,
        ratio_hi=look.mb_ratio_hi,
    )
    res = AudioBuffer(mb_data).pad_or_trim(buf.num_samples)
    if look.tape_warmth > 1e-4:
        # Gentle warm tape tilt + subtle even-harmonic warmth (15 kHz roll-off)
        w = float(np.clip(look.tape_warmth, 0.0, 1.0))
        drive = 1.0 + 0.85 * w
        d = res.data.astype(np.float64) * drive
        sat = np.tanh(d + 0.06 * (d**2)) / np.tanh(drive)
        sos_lp = signal.butter(2, 15500.0 - 2000.0 * w, btype="lowpass", fs=SAMPLE_RATE, output="sos")
        sat = signal.sosfilt(sos_lp, sat, axis=1)
        blended = (1.0 - 0.45 * w) * res.data.astype(np.float64) + (0.45 * w) * sat
        res = AudioBuffer(blended.astype(np.float32))
    if abs(look.stereo_width - 1.0) > 1e-4:
        res = res.apply_width(look.stereo_width)
    return res


def measure_true_peak_dbtp(
    buf: AudioBuffer, oversample: int = 4, quality: str = "VHQ"
) -> float:
    """Compute oversampled true peak in dBTP using high-quality soxr interpolation."""
    if buf.num_samples == 0:
        return -np.inf
    frames_ch = buf.to_frames_channels()
    if oversample > 1:
        os_audio = soxr.resample(
            frames_ch,
            SAMPLE_RATE,
            SAMPLE_RATE * oversample,
            quality=quality,
        )
    else:
        os_audio = frames_ch
    peak = max(float(os_audio.max()), float(-os_audio.min()))
    if peak <= 1e-12:
        return -120.0
    return float(20.0 * np.log10(peak))


def resolve_master_look(look: str | MasterLook | None) -> MasterLook | None:
    """Validate and resolve a mastering look name or MasterLook instance."""
    if look is None:
        return None
    if isinstance(look, str):
        key = look.strip().lower().replace(" ", "_")
        if key not in MASTER_LOOKS:
            valid = ", ".join(sorted(MASTER_LOOKS))
            raise ValueError(f"Unknown master look '{look}'. Available: {valid}")
        return MASTER_LOOKS[key]
    return look


def master_bus(
    buf: AudioBuffer,
    *,
    target_lufs: float = -10.5,
    ceiling_dbtp: float = -1.0,
    tolerance_lufs: float = 0.15,
    max_iters: int = 16,
    look: str | MasterLook | None = None,
) -> AudioBuffer:
    """Master `buf` to `target_lufs` (±tolerance) while strictly enforcing `<= ceiling_dbtp`.

    Uses optional LYNX-inspired MasterLook (7-band EQ + 3-band MBC + warmth/width),
    pedalboard.BrickwallLimiter(true_peak=True) inside a bracketed monotone solver
    (ADR 0003), and verifies final output with 4x soxr oversampled true-peak measurement.
    """
    look_obj = resolve_master_look(look)
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)

    work_buf = _apply_master_look(buf, look_obj) if look_obj is not None else buf

    meter = pyln.Meter(SAMPLE_RATE)
    initial_lufs = float(meter.integrated_loudness(work_buf.to_frames_channels()))
    if not np.isfinite(initial_lufs):
        return AudioBuffer(work_buf.data.copy())

    limiter_ceiling = ceiling_dbtp - 0.15
    # For hyper-loud wall-of-sound targets (> -8 LUFS), glue + ultrasonic clean before
    # makeup gain, then 2x-oversampled soft-clipping before BrickwallLimiter(true_peak=True)
    # so dense HF climaxes (cymbal walls, risers) never trigger +3-4 dB ISP ducking.
    is_hyper_loud = target_lufs > -8.0
    pre_hyper_data: np.ndarray | None = None
    if is_hyper_loud:
        ultrasonic_sos = signal.butter(4, 18500.0, btype="lowpass", fs=SAMPLE_RATE, output="sos")
        pre_cleaned = signal.sosfilt(
            ultrasonic_sos, work_buf.data.astype(np.float64), axis=1
        ).astype(np.float32)
        glue_board = Pedalboard([
            Compressor(threshold_db=-14.0, ratio=2.5, attack_ms=8.0, release_ms=55.0),
        ])
        pre_hyper_data = glue_board(pre_cleaned, SAMPLE_RATE).astype(np.float32)

    def _apply(gain_db: float, ceil_db: float) -> tuple[AudioBuffer, float]:
        if is_hyper_loud:
            assert pre_hyper_data is not None
            lin_gain = float(10.0 ** (gain_db / 20.0))
            driven = (pre_hyper_data * lin_gain).astype(np.float32)
            # 2x oversampled soft clipper eliminates tanh aliasing & tames true-peak spikes
            os_frames = soxr.resample(
                np.ascontiguousarray(driven.T, dtype=np.float32),
                SAMPLE_RATE,
                SAMPLE_RATE * 2,
                quality="MQ",
            )
            ceil_lin = float(10.0 ** ((ceil_db + 0.25) / 20.0))
            os_frames *= np.float32(1.0 / max(1e-6, ceil_lin))
            np.tanh(os_frames, out=os_frames)
            os_frames *= np.float32(ceil_lin)
            down = soxr.resample(os_frames, SAMPLE_RATE * 2, SAMPLE_RATE, quality="MQ")
            cleaned = np.ascontiguousarray(down.T, dtype=np.float32)
            lim_board = Pedalboard([
                BrickwallLimiter(
                    ceiling_db=float(ceil_db),
                    release_ms=35.0,
                    lookahead_ms=4.0,
                    true_peak=True,
                ),
            ])
            out = lim_board(cleaned, SAMPLE_RATE).astype(np.float32)
        else:
            board = Pedalboard([
                Gain(gain_db=float(gain_db)),
                Compressor(threshold_db=-10.0, ratio=2.5, attack_ms=10.0, release_ms=80.0),
                BrickwallLimiter(
                    ceiling_db=float(ceil_db),
                    release_ms=80.0,
                    lookahead_ms=5.0,
                    true_peak=True,
                ),
            ])
            out = board(work_buf.data, SAMPLE_RATE).astype(np.float32)
        cand = AudioBuffer(out).pad_or_trim(buf.num_samples)
        tp = measure_true_peak_dbtp(cand, quality="LQ")
        if tp > ceiling_dbtp:
            cand = cand.apply_gain_db((ceiling_dbtp - 0.05) - tp)
        lufs = float(meter.integrated_loudness(cand.to_frames_channels()))
        return cand, lufs

    # Start at the linear gain estimate and bracket/bisect monotonically
    g = float(np.clip(target_lufs - initial_lufs, -36.0, 54.0))
    lo_g: float | None = None
    hi_g: float | None = None
    best_buf: AudioBuffer | None = None
    best_err = float("inf")

    for _ in range(max_iters):
        cand, measured = _apply(g, limiter_ceiling)
        if not np.isfinite(measured):
            break

        err = target_lufs - measured
        if abs(err) < best_err:
            best_err = abs(err)
            best_buf = cand
        if abs(err) <= tolerance_lufs:
            break

        if err > 0:
            lo_g = g
            g = (lo_g + hi_g) * 0.5 if hi_g is not None else min(54.0, g + max(err * 2.5, 2.0))
        else:
            hi_g = g
            g = (lo_g + hi_g) * 0.5 if lo_g is not None else max(-36.0, g + min(err * 1.5, -1.5))

    if best_buf is None:
        raise RuntimeError(
            "master_bus failed to produce a finite loudness measurement for non-silent audio"
        )

    # Final strict 4x oversampled true-peak safety trim
    tp = measure_true_peak_dbtp(best_buf)
    if tp > ceiling_dbtp:
        trim_db = (ceiling_dbtp - 0.05) - tp
        best_buf = best_buf.apply_gain_db(trim_db)

    return best_buf
