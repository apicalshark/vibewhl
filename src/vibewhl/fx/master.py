"""Iterative LUFS + 4x oversampled ITU-R BS.1770 true-peak mastering."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING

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

if TYPE_CHECKING:
    from vibewhl.fx.chain import FXChain, FXStage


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

    def to_fx_chain(self) -> FXChain:
        """Convert this MasterLook preset into an inspectable, editable FXChain."""
        return build_master_look_chain(self)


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
    thresh_lo: float = 0.22,
    thresh_mid: float = 0.18,
    thresh_hi: float = 0.12,
    low_hz: float = 200.0,
    high_hz: float = 4000.0,
) -> np.ndarray:
    """3-band multiband compression with a proper LR4 crossover tree (200/4000 Hz).

    Zero-phase LR4 magnitudes (Butterworth-2 via filtfilt = |H|^2) in a telescoping
    tree -- lo=LP4(200), lp4k=LP4(4000), mid=lp4k-lo, hi=x-lp4k -- sum exactly to x
    (bit-exact identity when all ratios are 1) with flat magnitude at crossovers.
    Envelopes are stereo-linked and zero-phase smoothed (offline lookahead by
    construction), and gains are <=1 per band, so no crossover overshoot/dip.
    """
    x = data.astype(np.float64)

    def _lr4_lowpass(sig: np.ndarray, fc: float) -> np.ndarray:
        sos = signal.butter(2, fc, btype="lowpass", fs=SAMPLE_RATE, output="sos")
        if sig.shape[1] > 64:
            return signal.sosfiltfilt(sos, sig, axis=1)
        return signal.sosfilt(sos, sig, axis=1)

    lo_cut = float(np.clip(low_hz, 30.0, 2000.0))
    hi_cut = float(np.clip(high_hz, max(lo_cut + 100.0, 500.0), 18000.0))
    lp_hi = _lr4_lowpass(x, hi_cut)
    b_lo = _lr4_lowpass(lp_hi, lo_cut)
    b_mid = lp_hi - b_lo
    b_hi = x - lp_hi

    def _comp_band(band: np.ndarray, ratio: float, thresh: float, att_hz: float) -> np.ndarray:
        if ratio <= 1.01:
            return band
        env_sos = signal.butter(1, att_hz, btype="lowpass", fs=SAMPLE_RATE, output="sos")
        linked = np.mean(np.abs(band), axis=0)
        if band.shape[1] > 64:
            env = signal.sosfiltfilt(env_sos, linked)
        else:
            env = signal.sosfilt(env_sos, linked)
        env = np.maximum(env, 1e-5)
        gain = np.where(
            env > thresh,
            (thresh + (env - thresh) / float(ratio)) / env,
            1.0,
        )
        return band * gain[np.newaxis, :]

    out = _comp_band(b_lo, ratio_lo, thresh=float(thresh_lo), att_hz=12.0)
    out += _comp_band(b_mid, ratio_mid, thresh=float(thresh_mid), att_hz=18.0)
    out += _comp_band(b_hi, ratio_hi, thresh=float(thresh_hi), att_hz=28.0)
    return out.astype(np.float32)


def apply_3band_mbc(
    buf: AudioBuffer,
    *,
    ratio_lo: float = 2.0,
    ratio_mid: float = 2.2,
    ratio_hi: float = 2.5,
    thresh_lo: float = 0.22,
    thresh_mid: float = 0.18,
    thresh_hi: float = 0.12,
    low_hz: float = 200.0,
    high_hz: float = 4000.0,
) -> AudioBuffer:
    """Apply 3-band LR4 multiband compression to an AudioBuffer."""
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    out = _apply_3band_mbc(
        buf.data,
        ratio_lo=ratio_lo,
        ratio_mid=ratio_mid,
        ratio_hi=ratio_hi,
        thresh_lo=thresh_lo,
        thresh_mid=thresh_mid,
        thresh_hi=thresh_hi,
        low_hz=low_hz,
        high_hz=high_hz,
    )
    return AudioBuffer(out).pad_or_trim(buf.num_samples)


def apply_tape_warmth(buf: AudioBuffer, *, warmth: float = 0.0) -> AudioBuffer:
    """Apply gentle even-harmonic warm tape saturation with HF roll-off and DC blocker."""
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    if warmth <= 1e-4:
        return AudioBuffer(buf.data.copy())
    w = float(np.clip(warmth, 0.0, 1.0))
    drive = 1.0 + 0.85 * w
    d = buf.data.astype(np.float64) * drive
    sat = np.tanh(d + 0.06 * (d**2)) / np.tanh(drive)
    sos_lp = signal.butter(2, 15500.0 - 2000.0 * w, btype="lowpass", fs=SAMPLE_RATE, output="sos")
    sat = signal.sosfilt(sos_lp, sat, axis=1)
    blended = (1.0 - 0.45 * w) * buf.data.astype(np.float64) + (0.45 * w) * sat
    # The asymmetric warmth term (d + 0.06d^2) creates power-proportional DC;
    # block it locally with a 5 Hz one-pole highpass (steady-state initialized).
    a_dc = float(np.exp(-2.0 * np.pi * 5.0 / SAMPLE_RATE))
    zi_dc = signal.lfilter_zi([1.0 - a_dc], [1.0, -a_dc])
    lp_dc, _ = signal.lfilter(
        [1.0 - a_dc], [1.0, -a_dc], blended, axis=1, zi=zi_dc[:, np.newaxis] * blended[:, :1]
    )
    blended = blended - lp_dc
    return AudioBuffer(blended.astype(np.float32)).pad_or_trim(buf.num_samples)


def apply_ultrasonic_lowpass(
    buf: AudioBuffer,
    *,
    cutoff_hz: float = 18500.0,
    order: int = 4,
) -> AudioBuffer:
    """Apply a Butterworth ultrasonic lowpass filter to clean dense HF peaks."""
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    fc = float(np.clip(cutoff_hz, 1000.0, SAMPLE_RATE * 0.49))
    ord_i = max(1, round(float(order)))
    sos = signal.butter(ord_i, fc, btype="lowpass", fs=SAMPLE_RATE, output="sos")
    cleaned = signal.sosfilt(sos, buf.data.astype(np.float64), axis=1).astype(np.float32)
    return AudioBuffer(cleaned).pad_or_trim(buf.num_samples)


def apply_soft_clipper(
    buf: AudioBuffer,
    *,
    ceiling_db: float = -0.9,
    oversample: int = 2,
    drive_db: float = 0.0,
) -> AudioBuffer:
    """Apply oversampled tanh soft-clipping to tame peaks without aliasing."""
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    data = buf.data
    if abs(float(drive_db)) > 1e-6:
        data = (data * np.float32(10.0 ** (float(drive_db) / 20.0))).astype(np.float32)
    os_factor = max(1, round(float(oversample)))
    ceil_lin = float(10.0 ** (float(ceiling_db) / 20.0))
    inv_ceil = np.float32(1.0 / max(1e-6, ceil_lin))
    if os_factor > 1:
        os_frames = soxr.resample(
            np.ascontiguousarray(data.T, dtype=np.float32),
            SAMPLE_RATE,
            SAMPLE_RATE * os_factor,
            quality="MQ",
        )
        os_frames *= inv_ceil
        np.tanh(os_frames, out=os_frames)
        os_frames *= np.float32(ceil_lin)
        down = soxr.resample(os_frames, SAMPLE_RATE * os_factor, SAMPLE_RATE, quality="MQ")
        cleaned = np.ascontiguousarray(down.T, dtype=np.float32)
    else:
        cleaned = (np.tanh(data * inv_ceil) * np.float32(ceil_lin)).astype(np.float32)
    return AudioBuffer(cleaned).pad_or_trim(buf.num_samples)


def build_master_look_chain(look: str | MasterLook) -> FXChain:
    """Convert any ``MasterLook`` preset into a standard, editable ``FXChain``.

    Produces named ``FXStage`` instances for the 7-band mastering EQ
    (``eq_highpass``, ``eq_low_shelf``, ``eq_mud_peak``, ``eq_mid_peak``,
    ``eq_deharsh_peak``, ``eq_presence_peak``, ``eq_air_shelf``), 3-band
    multiband compression (``multiband_comp``), tape warmth (``tape_warmth``),
    and stereo width (``stereo_width``).
    """
    from vibewhl.fx.chain import FXChain

    look_obj = resolve_master_look(look)
    if look_obj is None:
        raise ValueError("build_master_look_chain requires a valid MasterLook name or instance")

    chain = FXChain()
    chain.add_plugin(HighpassFilter(cutoff_frequency_hz=25.0), name="eq_highpass")
    chain.add_plugin(
        LowShelfFilter(cutoff_frequency_hz=110.0, gain_db=look_obj.low_110_db),
        name="eq_low_shelf",
    )
    chain.add_plugin(
        PeakFilter(cutoff_frequency_hz=300.0, gain_db=look_obj.mud_300_db, q=1.2),
        name="eq_mud_peak",
    )
    chain.add_plugin(
        PeakFilter(cutoff_frequency_hz=1200.0, gain_db=look_obj.mid_1200_db, q=1.0),
        name="eq_mid_peak",
    )
    chain.add_plugin(
        PeakFilter(cutoff_frequency_hz=2800.0, gain_db=look_obj.deharsh_2800_db, q=1.8),
        name="eq_deharsh_peak",
    )
    chain.add_plugin(
        PeakFilter(cutoff_frequency_hz=4000.0, gain_db=look_obj.pres_4000_db, q=1.4),
        name="eq_presence_peak",
    )
    chain.add_plugin(
        HighShelfFilter(cutoff_frequency_hz=10000.0, gain_db=look_obj.air_10000_db),
        name="eq_air_shelf",
    )
    chain.multiband_comp(
        ratio_lo=look_obj.mb_ratio_lo,
        ratio_mid=look_obj.mb_ratio_mid,
        ratio_hi=look_obj.mb_ratio_hi,
    )
    chain.tape_warmth(warmth=look_obj.tape_warmth)
    chain.stereo_width(width=look_obj.stereo_width)
    return chain


def build_master_chain(
    look: str | MasterLook | None = None,
    *,
    target_lufs: float = -10.5,
    ceiling_dbtp: float = -1.0,
    include_glue: bool = True,
    include_hyper_loud: bool | None = None,
) -> FXChain:
    """Build the full inspectable pre-limiter mastering ``FXChain``.

    Combines optional ``MasterLook`` stages with the optional ``glue_compressor``
    and hyper-loud ``ultrasonic_lowpass`` + 2x ``soft_clipper`` stages that run
    before the iterative LUFS and 4x true-peak limiter solver.
    """
    from vibewhl.fx.chain import FXChain

    look_obj = resolve_master_look(look)
    chain = build_master_look_chain(look_obj) if look_obj is not None else FXChain()
    is_hyper_loud = (
        (target_lufs > -8.0) if include_hyper_loud is None else bool(include_hyper_loud)
    )
    limiter_ceiling = ceiling_dbtp - 0.15

    if is_hyper_loud:
        chain.ultrasonic_lowpass(cutoff_hz=18500.0, order=4)
        if include_glue:
            chain.add_plugin(
                Compressor(threshold_db=-14.0, ratio=2.5, attack_ms=8.0, release_ms=55.0),
                name="glue_compressor",
            )
        chain.soft_clipper(ceiling_db=limiter_ceiling + 0.25, oversample=2, drive_db=0.0)
    elif include_glue:
        chain.add_plugin(
            Compressor(threshold_db=-10.0, ratio=2.5, attack_ms=10.0, release_ms=80.0),
            name="glue_compressor",
        )
    return chain


def _apply_master_look(buf: AudioBuffer, look: MasterLook) -> AudioBuffer:
    """Apply 7-band EQ + 3-band Multiband Comp + optional warm tape & width."""
    return build_master_look_chain(look).process(buf).pad_or_trim(buf.num_samples)


def measure_true_peak_dbtp(
    buf: AudioBuffer, oversample: int = 4, quality: str = "VHQ"
) -> float:
    """Compute oversampled true peak in dBTP using high-quality soxr interpolation.

    The signal is reflection-padded before resampling (and the pad trimmed after)
    so soxr's zero-boundary step cannot manufacture spurious edge peaks
    (e.g. constant DC 0.9 previously read +0.18 dBTP instead of -0.92).
    """
    if buf.num_samples == 0:
        return -np.inf
    frames_ch = buf.to_frames_channels()
    n = frames_ch.shape[0]
    pad = int(min(8192, max(0, n - 1))) if oversample > 1 and n > 1 else 0
    if pad:
        frames_ch = np.pad(frames_ch, ((pad, pad), (0, 0)), mode="reflect")
    if oversample > 1:
        os_audio = soxr.resample(
            frames_ch,
            SAMPLE_RATE,
            SAMPLE_RATE * oversample,
            quality=quality,
        )
        if pad:
            os_audio = os_audio[pad * oversample : len(os_audio) - pad * oversample]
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
    look: str | MasterLook | FXChain | None = None,
    master_chain: FXChain | None = None,
) -> AudioBuffer:
    """Master `buf` to `target_lufs` (±tolerance) while strictly enforcing `<= ceiling_dbtp`.

    Uses a modular pre-limiter ``FXChain`` (either user-supplied via ``master_chain``
    / ``look=FXChain`` or built via :func:`build_master_chain` from ``look``,
    ``glue_compressor``, and hyper-loud ``ultrasonic_lowpass`` + 2x ``soft_clipper``),
    followed by ``pedalboard.BrickwallLimiter(true_peak=True)`` inside a bracketed
    monotone solver (ADR 0003) verified with 4x/8x ``soxr`` oversampled true-peak.
    """
    from vibewhl.fx.chain import FXChain

    if master_chain is not None and look is not None:
        raise ValueError("Pass either 'look' or 'master_chain', not both")

    effective_chain: FXChain
    if master_chain is not None:
        effective_chain = master_chain
    elif isinstance(look, FXChain):
        effective_chain = look
    else:
        look_obj = resolve_master_look(look)
        effective_chain = build_master_chain(
            look=look_obj,
            target_lufs=target_lufs,
            ceiling_dbtp=ceiling_dbtp,
        )

    if buf.num_samples == 0:
        return AudioBuffer.silence(0)

    # Split out an active trailing soft_clipper or glue_compressor stage so it can run
    # directly after makeup gain and before BrickwallLimiter inside the LUFS solver loop:
    # - soft_clipper after Gain prevents ISP ducking on hyper-loud targets (> -8 LUFS);
    # - glue_compressor after Gain ensures threshold-dependent bus compression engages
    #   at mastered loudness even on quiet pre-mastered mixes (matching legacy behavior).
    active_indices = [
        idx
        for idx, st in enumerate(effective_chain.stages)
        if st.enabled and st.mix > 0.0
    ]
    trailing_clipper: FXStage | None = None
    trailing_glue: FXStage | None = None
    pre_chain = effective_chain
    if active_indices:
        last_idx = active_indices[-1]
        last_stage = effective_chain.stages[last_idx]
        if last_stage.name == "soft_clipper" or last_stage.method_name == "soft_clipper":
            trailing_clipper = last_stage
            pre_chain = FXChain()
            pre_chain._stages = list(effective_chain.stages[:last_idx])
        elif last_stage.name == "glue_compressor":
            trailing_glue = last_stage
            pre_chain = FXChain()
            pre_chain._stages = list(effective_chain.stages[:last_idx])

    work_buf = pre_chain.process(buf).pad_or_trim(buf.num_samples)

    # DeMan filter class = exact BS.1770 K-weighting (the "K-weighting" default is an
    # RBJ approximation with a ~-0.04 LU systematic offset).
    meter = pyln.Meter(SAMPLE_RATE, filter_class="DeMan")

    def _lufs_of(candidate: AudioBuffer) -> float:
        """Integrated LUFS tolerant of short (<400 ms) and sub-gate (<-70 LUFS) audio."""
        frames = candidate.to_frames_channels()
        if frames.shape[0] < 19200:  # pyloudnorm block size; pad with silence
            frames = np.pad(frames, ((0, 19200 - frames.shape[0]), (0, 0)))
        val = float(meter.integrated_loudness(frames))
        if np.isfinite(val):
            return val
        peak = float(np.max(np.abs(candidate.data))) if candidate.num_samples else 0.0
        if peak <= 1e-12:
            return val  # true silence: -inf
        # Sub-gate but non-silent: measure a gained-up copy and subtract the gain.
        scale = 0.5 / peak
        scaled = (candidate.data.astype(np.float64) * scale).astype(np.float32)
        s_frames = AudioBuffer(scaled).to_frames_channels()
        if s_frames.shape[0] < 19200:
            s_frames = np.pad(s_frames, ((0, 19200 - s_frames.shape[0]), (0, 0)))
        val2 = float(meter.integrated_loudness(s_frames))
        if not np.isfinite(val2):
            return val2
        return val2 - 20.0 * float(np.log10(scale))

    initial_lufs = _lufs_of(work_buf)
    if not np.isfinite(initial_lufs):
        return AudioBuffer(work_buf.data.copy())

    limiter_ceiling = ceiling_dbtp - 0.15
    use_fast_release = trailing_clipper is not None or target_lufs > -8.0

    def _apply(gain_db: float, ceil_db: float) -> tuple[AudioBuffer, float]:
        if trailing_clipper is not None:
            driven = work_buf.apply_gain_db(float(gain_db))
            clipped = trailing_clipper.process(driven).pad_or_trim(buf.num_samples)
            lim_board = Pedalboard([
                BrickwallLimiter(
                    ceiling_db=float(ceil_db),
                    release_ms=35.0,
                    lookahead_ms=4.0,
                    true_peak=True,
                ),
            ])
            out = lim_board(clipped.data, SAMPLE_RATE).astype(np.float32)
        elif trailing_glue is not None:
            if trailing_glue.is_plugin and trailing_glue.mix >= 1.0 - 1e-6:
                board = Pedalboard([
                    Gain(gain_db=float(gain_db)),
                    trailing_glue.processor,
                    BrickwallLimiter(
                        ceiling_db=float(ceil_db),
                        release_ms=35.0 if use_fast_release else 80.0,
                        lookahead_ms=4.0 if use_fast_release else 5.0,
                        true_peak=True,
                    ),
                ])
                out = board(work_buf.data, SAMPLE_RATE).astype(np.float32)
            else:
                driven = work_buf.apply_gain_db(float(gain_db))
                glued = trailing_glue.process(driven).pad_or_trim(buf.num_samples)
                lim_board = Pedalboard([
                    BrickwallLimiter(
                        ceiling_db=float(ceil_db),
                        release_ms=35.0 if use_fast_release else 80.0,
                        lookahead_ms=4.0 if use_fast_release else 5.0,
                        true_peak=True,
                    ),
                ])
                out = lim_board(glued.data, SAMPLE_RATE).astype(np.float32)
        else:
            board = Pedalboard([
                Gain(gain_db=float(gain_db)),
                BrickwallLimiter(
                    ceiling_db=float(ceil_db),
                    release_ms=35.0 if use_fast_release else 80.0,
                    lookahead_ms=4.0 if use_fast_release else 5.0,
                    true_peak=True,
                ),
            ])
            out = board(work_buf.data, SAMPLE_RATE).astype(np.float32)
        cand = AudioBuffer(out).pad_or_trim(buf.num_samples)
        # Same VHQ padded measurement as the final check (the old LQ in-loop check
        # under-read HF peaks by >10 dB and let the post-loop trim break LUFS).
        tp = measure_true_peak_dbtp(cand, oversample=4, quality="VHQ")
        if tp > ceiling_dbtp:
            cand = cand.apply_gain_db((ceiling_dbtp - 0.05) - tp)
        lufs = _lufs_of(cand)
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

    # Final strict 8x oversampled true-peak safety verification (BS.1770 Annex 2:
    # 4x can under-read peaks near Nyquist; 8x closes most of that gap).
    tp = measure_true_peak_dbtp(best_buf, oversample=8, quality="VHQ")
    if tp > ceiling_dbtp:
        trim_db = (ceiling_dbtp - 0.05) - tp
        best_buf = best_buf.apply_gain_db(trim_db)
        best_err = abs(target_lufs - _lufs_of(best_buf))

    if best_err > tolerance_lufs:
        warnings.warn(
            f"master_bus could not reach target {target_lufs} LUFS within "
            f"{tolerance_lufs} LU (best err {best_err:.2f} LU) under ceiling "
            f"{ceiling_dbtp} dBTP; returning closest achievable result",
            UserWarning,
            stacklevel=2,
        )
    return best_buf
