"""Iterative LUFS + 8x oversampled ITU-R BS.1770 true-peak mastering."""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated

import numpy as np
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

from vibewhl.core.automation import apply_gain_db_curve, apply_width_curve
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.catalog import Param
from vibewhl.core.dsp import prepare_loudness_frames, safe_lfilter, safe_sosfilt
from vibewhl.fx._pedalboard import run_pedalboard
from vibewhl.fx.oversample import oversampled_process, validate_oversample

if TYPE_CHECKING:
    from collections.abc import Callable

    import pyloudnorm as pyln

    from vibewhl.core.timeline import Timeline
    from vibewhl.fx.chain import FXChain, FXStage

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MasterLook:
    """LYNX-inspired 5-stage studio mastering preset (7-band EQ + 3-band MBC + tone/width)."""

    name: str
    low_110_db: Annotated[float, Param(unit="dB", description="110 Hz low-shelf gain")] = 0.0
    mud_300_db: Annotated[float, Param(unit="dB", description="300 Hz mud-carve peaking gain")] = 0.0
    mid_1200_db: Annotated[float, Param(unit="dB", description="1.2 kHz midrange peaking gain")] = 0.0
    deharsh_2800_db: Annotated[float, Param(unit="dB", description="2.8 kHz ear-fatigue cut gain")] = -1.5
    pres_4000_db: Annotated[float, Param(unit="dB", description="4 kHz presence peaking gain")] = 0.0
    air_10000_db: Annotated[float, Param(unit="dB", description="10 kHz high-shelf air gain")] = 0.0
    mb_ratio_lo: Annotated[float, Param(min=1.0, unit="ratio", description="Low-band multiband compression ratio")] = 2.0
    mb_ratio_mid: Annotated[float, Param(min=1.0, unit="ratio", description="Mid-band multiband compression ratio")] = 2.2
    mb_ratio_hi: Annotated[float, Param(min=1.0, unit="ratio", description="High-band multiband compression ratio")] = 2.5
    tape_warmth: Annotated[float, Param(min=0.0, max=1.0, unit="ratio", description="Warm tape saturation amount")] = 0.0
    stereo_width: Annotated[float, Param(min=0.0, unit="ratio", description="Mid/Side stereo width multiplier")] = 1.0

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


def _lr4_lp(x: np.ndarray, fc: float) -> np.ndarray:
    """Causal 4th-order Linkwitz-Riley low-pass (stacked 2-section SOS)."""
    from scipy import signal

    sos = signal.butter(2, fc, btype="lowpass", fs=SAMPLE_RATE, output="sos")
    return safe_sosfilt(np.vstack((sos, sos)), x, axis=1)


def _lr4_hp(x: np.ndarray, fc: float) -> np.ndarray:
    """Causal 4th-order Linkwitz-Riley high-pass (stacked 2-section SOS)."""
    from scipy import signal

    sos = signal.butter(2, fc, btype="highpass", fs=SAMPLE_RATE, output="sos")
    return safe_sosfilt(np.vstack((sos, sos)), x, axis=1)


def _lr4_allpass(x: np.ndarray, fc: float) -> np.ndarray:
    """Causal LR4 all-pass phase compensator matching a split at ``fc``."""
    from scipy import signal

    sec = signal.butter(2, fc, btype="lowpass", fs=SAMPLE_RATE, output="sos")[0]
    a0, a1, a2 = sec[3], sec[4], sec[5]
    sos = np.array([[a2, a1, a0, 1.0, a1, a2]], dtype=np.float64)
    return safe_sosfilt(sos, x, axis=1)


def _causal_ar_envelope(
    linked: np.ndarray, *, attack_ms: float, release_ms: float
) -> np.ndarray:
    """Strictly causal decoupled attack/release envelope follower at 16-sample block rate."""
    n = int(linked.shape[0])
    if n == 0:
        return np.empty(0, dtype=np.float64)

    hop = 16  # 0.333 ms @ 48 kHz
    n_blocks = (n + hop - 1) // hop
    full_blocks = n // hop
    rem = n - full_blocks * hop

    blk = np.empty(n_blocks, dtype=np.float64)
    if full_blocks > 0:
        blk[:full_blocks] = linked[: full_blocks * hop].reshape(full_blocks, hop).mean(axis=1)
    if rem > 0:
        blk[full_blocks] = float(linked[full_blocks * hop :].mean())

    fs_blk = SAMPLE_RATE / float(hop)
    a_att = float(np.exp(-1.0 / max(1e-3, (max(0.1, float(attack_ms)) / 1000.0) * fs_blk)))
    a_rel = float(np.exp(-1.0 / max(1e-3, (max(0.1, float(release_ms)) / 1000.0) * fs_blk)))
    b_att = 1.0 - a_att
    b_rel = 1.0 - a_rel

    # Smooth decoupled peak detector (Giannoulis et al., JAES 2012):
    # y1 tracks peaks with instant attack and smooth release; yl smooths y1 at attack_ms.
    env_blk = np.empty(n_blocks, dtype=np.float64)
    y1 = 0.0
    yl = 0.0
    for i in range(n_blocks):
        v = float(blk[i])
        y1_rel = a_rel * y1 + b_rel * v
        y1 = max(y1_rel, v)
        yl = a_att * yl + b_att * y1
        env_blk[i] = yl

    # Strictly causal piecewise-linear reconstruction: block b ramps from env_blk[b-2]
    # to env_blk[b-1] so sample k depends only on samples < (k // hop) * hop <= k.
    knots = np.empty(n_blocks + 1, dtype=np.float64)
    knots[0] = 0.0
    knots[1] = 0.0
    if n_blocks >= 2:
        knots[2:] = env_blk[:-1]
    knot_x = np.arange(n_blocks + 1, dtype=np.float64) * hop
    dst_x = np.arange(n, dtype=np.float64)
    return np.interp(dst_x, knot_x, knots)


def _gated_band_rms(band: np.ndarray) -> float:
    """Estimate active-frame RMS of a stereo band using a 2-stage (-50 dBFS / -10 dB) gate."""
    n = int(band.shape[1])
    if n == 0:
        return 0.0

    ungated_rms = float(np.sqrt(np.mean(band**2)))
    frame_len = max(1, round(0.050 * SAMPLE_RATE))  # 50 ms frames (2400 samples @ 48 kHz)
    if n < frame_len:
        return ungated_rms

    full_frames = n // frame_len
    rem = n - full_frames * frame_len
    n_frames = full_frames + (1 if rem > 0 else 0)
    frame_ms = np.empty(n_frames, dtype=np.float64)
    if full_frames > 0:
        head = band[:, : full_frames * frame_len].reshape(band.shape[0], full_frames, frame_len)
        frame_ms[:full_frames] = np.mean(head**2, axis=(0, 2))
    if rem > 0:
        frame_ms[full_frames] = float(np.mean(band[:, full_frames * frame_len :] ** 2))

    # Stage 1: absolute activity gate at -50 dBFS
    abs_gate_sq = float(10.0 ** (-50.0 / 20.0)) ** 2
    active_ms = frame_ms[frame_ms > abs_gate_sq]
    if active_ms.size == 0:
        return ungated_rms

    # Stage 2: relative gate at -10 dB below active-frame RMS
    active_rms = float(np.sqrt(np.mean(active_ms)))
    rel_gate_sq = (active_rms * float(10.0 ** (-10.0 / 20.0))) ** 2
    gated_ms = active_ms[active_ms > rel_gate_sq]
    if gated_ms.size == 0:
        return active_rms
    return float(np.sqrt(np.mean(gated_ms)))


def _apply_3band_mbc(
    data: np.ndarray,
    *,
    ratio_lo: float,
    ratio_mid: float,
    ratio_hi: float,
    thresh_lo: float | None = None,
    thresh_mid: float | None = None,
    thresh_hi: float | None = None,
    low_hz: float = 200.0,
    high_hz: float = 4000.0,
) -> np.ndarray:
    """3-band multiband compression with causal allpass-compensated LR4 crossovers (200/4000 Hz).

    Splits stereo audio causally using 4th-order Linkwitz-Riley crossovers with
    all-pass phase compensation on the low band so the summed bands have exact
    unity magnitude. Envelopes are stereo-linked and strictly causal
    (zero pre-ringing or pre-ducking), and per-band thresholds are computed
    relative to each band's gated active-frame RMS level so quiet and hot mixes
    receive consistent multiband compression regardless of silence or quiet intros.
    """
    if data.shape[1] == 0 or (
        ratio_lo <= 1.01 and ratio_mid <= 1.01 and ratio_hi <= 1.01
    ):
        return data.astype(np.float32, copy=True)

    x = data.astype(np.float64, copy=True)
    # Period-32 impulse train at 1e-200 has spectral energy across DC, mid, and high bands
    # so float64 LR4 states never decay into subnormals on sparse silent tails, while
    # rounding to exact 0.0 when cast to float32 on silent prefixes.
    x[:, 0::32] += 1e-200
    lo_cut = float(np.clip(low_hz, 30.0, 2000.0))
    hi_cut = float(np.clip(high_hz, max(lo_cut + 100.0, 500.0), 18000.0))

    b_lo_raw = _lr4_lp(x, lo_cut)
    rest = _lr4_hp(x, lo_cut)
    b_mid = _lr4_lp(rest, hi_cut).astype(np.float32)
    b_hi = _lr4_hp(rest, hi_cut).astype(np.float32)
    b_lo = _lr4_allpass(b_lo_raw, hi_cut).astype(np.float32)

    def _comp_band_inplace(
        band: np.ndarray,
        ratio: float,
        rel_thresh_db: float,
        attack_ms: float,
        release_ms: float,
        abs_thresh: float | None = None,
    ) -> None:
        if ratio <= 1.01:
            return
        band_rms = _gated_band_rms(band)
        if band_rms <= 1e-6:
            return
        if abs_thresh is not None and abs_thresh > 0.0:
            thresh = min(float(abs_thresh), max(band_rms * float(10.0 ** (rel_thresh_db / 20.0)), 1e-4))
        else:
            thresh = max(band_rms * float(10.0 ** (rel_thresh_db / 20.0)), 1e-4)
        linked = np.abs(band[0])
        linked += np.abs(band[1])
        linked *= np.float32(0.5)
        env = _causal_ar_envelope(linked, attack_ms=attack_ms, release_ms=release_ms)
        thresh_f32 = np.float32(thresh)
        mask = env > thresh_f32
        if np.any(mask):
            g = env[mask].astype(np.float32, copy=True)
            g *= np.float32(1.0 / thresh)
            np.log(g, out=g)
            g *= np.float32(1.0 / float(ratio) - 1.0)
            np.exp(g, out=g)
            if g.size * 4 >= band.shape[1]:
                gain_full = np.ones(band.shape[1], dtype=np.float32)
                gain_full[mask] = g
                band *= gain_full
            else:
                band[0, mask] *= g
                band[1, mask] *= g

    _comp_band_inplace(b_lo, ratio_lo, rel_thresh_db=-4.0, attack_ms=15.0, release_ms=120.0, abs_thresh=thresh_lo)
    _comp_band_inplace(b_mid, ratio_mid, rel_thresh_db=-5.0, attack_ms=10.0, release_ms=90.0, abs_thresh=thresh_mid)
    b_lo += b_mid
    _comp_band_inplace(b_hi, ratio_hi, rel_thresh_db=-6.0, attack_ms=5.0, release_ms=60.0, abs_thresh=thresh_hi)
    b_lo += b_hi
    return b_lo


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
    """Apply 3-band causal LR4 multiband compression to an AudioBuffer."""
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


def apply_tape_warmth(
    buf: AudioBuffer, *, warmth: float = 0.0, oversample: int = 4
) -> AudioBuffer:
    """Apply oversampled even-harmonic warm tape saturation with HF roll-off and DC blocker."""
    from scipy import signal

    factor = validate_oversample(oversample)
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    if warmth <= 1e-4:
        return AudioBuffer(buf.data.copy())
    w = float(np.clip(warmth, 0.0, 1.0))
    drive = np.float32(1.0 + 0.85 * w)
    inv_norm = np.float32(1.0 / float(np.tanh(float(drive))))
    c06 = np.float32(0.06)

    def _tape_sat(sig: np.ndarray) -> np.ndarray:
        chunk = 65536
        for start in range(0, sig.shape[0], chunk):
            sl = sig[start : start + chunk]
            d = sl * drive
            sq = d * d
            sq *= c06
            d += sq
            np.tanh(d, out=d)
            d *= inv_norm
            sl[...] = d
        return sig

    sat = oversampled_process(buf.data, _tape_sat, oversample=factor, frames_first=True)
    blended = (1.0 - 0.45 * w) * buf.data.astype(np.float64) + (0.45 * w) * sat.astype(np.float64)
    sos_lp = signal.butter(
        2, 15500.0 - 2000.0 * w, btype="lowpass", fs=SAMPLE_RATE, output="sos"
    )
    blended = safe_sosfilt(sos_lp, blended, axis=1)
    a_dc = float(np.exp(-2.0 * np.pi * 5.0 / SAMPLE_RATE))
    zi_dc = signal.lfilter_zi([1.0 - a_dc], [1.0, -a_dc])
    lp_dc, _ = safe_lfilter(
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
    from scipy import signal

    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    fc = float(np.clip(cutoff_hz, 1000.0, SAMPLE_RATE * 0.49))
    ord_i = max(1, round(float(order)))
    sos = signal.butter(ord_i, fc, btype="lowpass", fs=SAMPLE_RATE, output="sos")
    cleaned = safe_sosfilt(sos, buf.data.astype(np.float64), axis=1).astype(np.float32)
    return AudioBuffer(cleaned).pad_or_trim(buf.num_samples)


def apply_soft_clipper(
    buf: AudioBuffer,
    *,
    ceiling_db: float = -0.9,
    oversample: int = 4,
    drive_db: float = 0.0,
) -> AudioBuffer:
    """Apply reflection-padded oversampled tanh soft-clipping to tame peaks without aliasing."""
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    data = buf.data
    if abs(float(drive_db)) > 1e-6:
        data = (data * np.float32(10.0 ** (float(drive_db) / 20.0))).astype(np.float32)
    os_factor = max(1, round(float(oversample)))
    cleaned = _oversampled_soft_clip(
        data, float(ceiling_db) - 0.25, oversample=os_factor, quality="VHQ"
    )
    return AudioBuffer(cleaned).pad_or_trim(buf.num_samples)


def build_master_look_chain(look: str | MasterLook, *, oversample: int = 4) -> FXChain:
    """Convert any ``MasterLook`` preset into a standard, editable ``FXChain``."""
    from vibewhl.fx.chain import FXChain

    factor = validate_oversample(oversample)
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
    chain.tape_warmth(warmth=look_obj.tape_warmth, oversample=factor)
    chain.stereo_width(width=look_obj.stereo_width, mono_below_hz=120.0)
    return chain


def build_master_chain(
    look: str | MasterLook | None = None,
    *,
    target_lufs: float = -10.5,
    ceiling_dbtp: float = -1.0,
    include_glue: bool = True,
    include_hyper_loud: bool | None = None,
) -> FXChain:
    """Build the full inspectable pre-limiter mastering ``FXChain``."""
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
        chain.soft_clipper(ceiling_db=limiter_ceiling + 0.25, oversample=4, drive_db=0.0)
    elif include_glue:
        chain.add_plugin(
            Compressor(threshold_db=-10.0, ratio=2.5, attack_ms=10.0, release_ms=80.0),
            name="glue_compressor",
        )
    return chain


def _apply_master_look(
    buf: AudioBuffer,
    look: MasterLook,
    *,
    oversample: int = 4,
) -> AudioBuffer:
    """Apply 7-band EQ + 3-band Multiband Comp + optional warm tape & width."""
    validate_oversample(oversample)
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    return build_master_look_chain(look, oversample=oversample).process(buf).pad_or_trim(buf.num_samples)


def _oversampled_soft_clip(
    data: np.ndarray,
    ceil_db: float,
    *,
    oversample: int = 4,
    quality: str = "VHQ",
) -> np.ndarray:
    """Oversampled tanh soft clipper with reflection edge padding to suppress aliasing."""
    frames_ch = np.ascontiguousarray(data.T, dtype=np.float32)
    n = frames_ch.shape[0]
    if n == 0:
        return data.astype(np.float32, copy=True)
    os_factor = int(max(1, oversample))
    pad = int(min(4096, max(0, n - 1))) if os_factor > 1 and n > 1 else 0
    if pad:
        frames_ch = np.pad(frames_ch, ((pad, pad), (0, 0)), mode="reflect")
    if os_factor > 1:
        os_frames = soxr.resample(
            frames_ch,
            SAMPLE_RATE,
            SAMPLE_RATE * os_factor,
            quality=quality,
        )
    else:
        os_frames = frames_ch.copy()
    ceil_lin = float(10.0 ** ((ceil_db + 0.25) / 20.0))
    os_frames *= np.float32(1.0 / max(1e-6, ceil_lin))
    np.tanh(os_frames, out=os_frames)
    os_frames *= np.float32(ceil_lin)
    if os_factor > 1:
        down = soxr.resample(
            os_frames,
            SAMPLE_RATE * os_factor,
            SAMPLE_RATE,
            quality=quality,
        )
        if pad:
            down = down[pad : pad + n]
    else:
        down = os_frames
    if down.shape[0] < n:
        down = np.pad(down, ((0, n - down.shape[0]), (0, 0)))
    return np.ascontiguousarray(down[:n].T, dtype=np.float32)


def _measure_integrated_lufs(
    candidate: AudioBuffer, meter: pyln.Meter | None = None
) -> float:
    """Integrated LUFS tolerant of short (<400 ms) and sub-gate (<-70 LUFS) audio."""
    if candidate.num_samples == 0:
        return float("-inf")
    peak = float(np.max(np.abs(candidate.data)))
    if peak <= 1e-12:
        return float("-inf")  # true silence: -inf
    if meter is None:
        import pyloudnorm as pyln

        meter = pyln.Meter(SAMPLE_RATE, filter_class="DeMan")
    frames = prepare_loudness_frames(candidate.to_frames_channels())
    val = float(meter.integrated_loudness(frames))
    if np.isfinite(val):
        return val
    # Sub-gate but non-silent: measure a gained-up copy and subtract the gain.
    scale = 0.5 / peak
    scaled = (candidate.data.astype(np.float64) * scale).astype(np.float32)
    s_frames = prepare_loudness_frames(AudioBuffer(scaled).to_frames_channels())
    val2 = float(meter.integrated_loudness(s_frames))
    if not np.isfinite(val2):
        return val2
    return val2 - 20.0 * float(np.log10(scale))


def measure_true_peak_dbtp(
    buf: AudioBuffer, oversample: int = 8, quality: str = "VHQ"
) -> float:
    """Compute oversampled true peak in dBTP using high-quality soxr interpolation.

    The signal is reflection-padded before resampling (and the pad trimmed after)
    so soxr's zero-boundary step cannot manufacture spurious edge peaks
    (e.g. constant DC 0.9 previously read +0.18 dBTP instead of -0.92).
    """
    if buf.num_samples == 0:
        return -np.inf
    raw = buf.data
    n = raw.shape[1]
    pad = int(min(512, max(0, n - 1))) if oversample > 1 and n > 1 else 0
    if oversample > 1:
        if pad:
            frames_ch = np.empty((n + 2 * pad, 2), dtype=np.float32)
            frames_ch[pad : pad + n, 0] = raw[0]
            frames_ch[pad : pad + n, 1] = raw[1]
            frames_ch[:pad, 0] = raw[0, pad:0:-1]
            frames_ch[:pad, 1] = raw[1, pad:0:-1]
            frames_ch[pad + n :, 0] = raw[0, n - 2 : n - 2 - pad : -1] if n - 2 - pad >= 0 else raw[0, n - 2 :: -1]
            frames_ch[pad + n :, 1] = raw[1, n - 2 : n - 2 - pad : -1] if n - 2 - pad >= 0 else raw[1, n - 2 :: -1]
        else:
            frames_ch = buf.to_frames_channels()
        os_audio = soxr.resample(
            frames_ch,
            SAMPLE_RATE,
            SAMPLE_RATE * oversample,
            quality=quality,
        )
        if pad:
            os_audio = os_audio[pad * oversample : len(os_audio) - pad * oversample]
    else:
        os_audio = raw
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


def _master_bus_with_true_peak(
    buf: AudioBuffer,
    *,
    target_lufs: Annotated[float, Param(unit="LUFS", description="Target integrated loudness")] = -10.5,
    ceiling_dbtp: Annotated[float, Param(max=0.0, unit="dBTP", description="Maximum true-peak limiter ceiling")] = -1.0,
    tolerance_lufs: Annotated[float, Param(min=0.01, unit="LU", description="Acceptable LUFS solver tolerance")] = 0.15,
    max_iters: Annotated[int, Param(min=1, unit="iters", description="Maximum loudness solver iterations")] = 16,
    look: str | MasterLook | FXChain | None = None,
    master_chain: FXChain | None = None,
    warning_stacklevel: int = 2,
) -> tuple[AudioBuffer, float | None]:
    """Master `buf` and also return the final verified true peak in dBTP (or None for silence)."""
    from vibewhl.fx.chain import FXChain

    if master_chain is not None and look is not None:
        raise ValueError("Pass either 'look' or 'master_chain', not both")

    if buf.num_samples == 0:
        return AudioBuffer.silence(0), None

    effective_chain: FXChain
    base_buf = buf
    if master_chain is not None:
        effective_chain = master_chain
    elif isinstance(look, FXChain):
        effective_chain = look
    else:
        look_obj = resolve_master_look(look)
        if look_obj is not None:
            base_buf = _apply_master_look(buf, look_obj)
        effective_chain = build_master_chain(
            look=None,
            target_lufs=target_lufs,
            ceiling_dbtp=ceiling_dbtp,
        )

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

    work_buf = pre_chain.process(base_buf).pad_or_trim(buf.num_samples)

    # DeMan filter class = exact BS.1770 K-weighting (the "K-weighting" default is an
    # RBJ approximation with a ~-0.04 LU systematic offset).
    import pyloudnorm as pyln

    meter = pyln.Meter(SAMPLE_RATE, filter_class="DeMan")

    def _lufs_of(candidate: AudioBuffer) -> float:
        return _measure_integrated_lufs(candidate, meter=meter)

    initial_lufs = _lufs_of(work_buf)
    if not np.isfinite(initial_lufs):
        return AudioBuffer._from_trusted(work_buf.data.copy()), None

    min_gain_db = -36.0
    max_gain_db = 54.0
    tp_verify_band_lu = tolerance_lufs
    min_bracket_width_db = 0.05
    tp8_guard_margin_db = 0.25

    limiter_ceiling = ceiling_dbtp - 0.15
    is_hyper_loud = trailing_clipper is not None or target_lufs > -8.0
    release_ms = 35.0 if is_hyper_loud else 80.0
    lookahead_ms = 4.0 if is_hyper_loud else 5.0

    gain_plugin = Gain(gain_db=0.0)
    lim_only_board = Pedalboard([
        BrickwallLimiter(
            ceiling_db=float(limiter_ceiling),
            release_ms=release_ms,
            lookahead_ms=lookahead_ms,
            true_peak=True,
        ),
    ])
    glue_board: Pedalboard | None = None
    if trailing_glue is not None and trailing_glue.is_plugin and trailing_glue.mix >= 1.0 - 1e-6:
        glue_board = Pedalboard([
            gain_plugin,
            trailing_glue.processor,
            BrickwallLimiter(
                ceiling_db=float(limiter_ceiling),
                release_ms=release_ms,
                lookahead_ms=lookahead_ms,
                true_peak=True,
            ),
        ])
    plain_board = Pedalboard([
        gain_plugin,
        BrickwallLimiter(
            ceiling_db=float(limiter_ceiling),
            release_ms=release_ms,
            lookahead_ms=lookahead_ms,
            true_peak=True,
        ),
    ])

    use_coarse_clipper = (
        trailing_clipper is not None
        and not trailing_clipper.is_plugin
        and trailing_clipper.method_name == "soft_clipper"
        and "ceiling_db" in trailing_clipper.params
        and max(1, round(float(trailing_clipper.params.get("oversample", 4)))) > 1
    )
    coarse_ceil_db = (
        float(trailing_clipper.params.get("ceiling_db", -0.9))
        if use_coarse_clipper and trailing_clipper is not None
        else -0.9
    )
    coarse_drive_db = (
        float(trailing_clipper.params.get("drive_db", 0.0))
        if use_coarse_clipper and trailing_clipper is not None
        else 0.0
    )
    coarse_os = (
        min(2, max(1, round(float(trailing_clipper.params.get("oversample", 4)))))
        if use_coarse_clipper and trailing_clipper is not None
        else 2
    )
    coarse_mix = (
        float(trailing_clipper.mix)
        if use_coarse_clipper and trailing_clipper is not None
        else 1.0
    )

    def _apply(
        gain_db: float,
        *,
        verify_tp: bool = False,
        best_verified_err: float | None = None,
        coarse_clipper: bool = False,
    ) -> tuple[AudioBuffer, float, float | None, bool]:
        if trailing_clipper is not None:
            driven = work_buf.apply_gain_db(float(gain_db))
            if coarse_clipper and use_coarse_clipper:
                clip_in = driven.data
                if abs(coarse_drive_db) > 1e-6:
                    clip_in = (
                        clip_in * np.float32(10.0 ** (coarse_drive_db / 20.0))
                    ).astype(np.float32)
                wet_arr = _oversampled_soft_clip(
                    clip_in,
                    coarse_ceil_db - 0.25,
                    oversample=coarse_os,
                    quality="MQ",
                )
                if coarse_mix < 1.0 - 1e-6:
                    wet_arr = (
                        (1.0 - coarse_mix) * driven.data + coarse_mix * wet_arr
                    ).astype(np.float32)
                clipped = AudioBuffer._from_trusted(wet_arr).pad_or_trim(buf.num_samples)
            else:
                clipped = trailing_clipper.process(driven).pad_or_trim(buf.num_samples)
            lim_only_board.reset()
            out = run_pedalboard(lim_only_board, clipped.data, SAMPLE_RATE, reset=True)
        elif trailing_glue is not None:
            if glue_board is not None:
                glue_board.reset()
                gain_plugin.gain_db = float(gain_db)
                out = run_pedalboard(glue_board, work_buf.data, SAMPLE_RATE, reset=True)
            else:
                driven = work_buf.apply_gain_db(float(gain_db))
                glued = trailing_glue.process(driven).pad_or_trim(buf.num_samples)
                lim_only_board.reset()
                out = run_pedalboard(lim_only_board, glued.data, SAMPLE_RATE, reset=True)
        else:
            plain_board.reset()
            gain_plugin.gain_db = float(gain_db)
            out = run_pedalboard(plain_board, work_buf.data, SAMPLE_RATE, reset=True)

        cand = AudioBuffer(out).pad_or_trim(buf.num_samples)
        lufs = _lufs_of(cand)
        if not np.isfinite(lufs):
            return cand, lufs, None, False

        # Skip 4x VHQ true-peak verification during coarse clipper search passes;
        # the final 4x VHQ clipper pass always verifies true peak before returning.
        if coarse_clipper and use_coarse_clipper:
            return cand, lufs, None, False

        # Stage 4x VHQ true-peak verification: only run inside the convergence band
        # (or when explicitly requested / beating an already-verified best candidate).
        should_verify_tp = (
            verify_tp
            or abs(target_lufs - lufs) <= tp_verify_band_lu
            or (best_verified_err is not None and abs(target_lufs - lufs) < best_verified_err)
        )
        if not should_verify_tp:
            return cand, lufs, None, False

        tp4 = measure_true_peak_dbtp(cand, oversample=4, quality="VHQ")
        trimmed = False
        if tp4 > ceiling_dbtp:
            trim_db = (ceiling_dbtp - 0.05) - tp4
            cand = cand.apply_gain_db(trim_db)
            tp4 = ceiling_dbtp - 0.05
            lufs = _lufs_of(cand)
            trimmed = True
        return cand, lufs, tp4, trimmed

    def _apply_tp8_guard(
        cand: AudioBuffer, tp4: float, current_lufs: float
    ) -> tuple[AudioBuffer, float, float, bool]:
        """Run 8x VHQ true-peak guard only when 4x peak is within 0.25 dB of ceiling."""
        if tp4 < ceiling_dbtp - tp8_guard_margin_db:
            return cand, current_lufs, tp4, False
        tp8 = measure_true_peak_dbtp(cand, oversample=8, quality="VHQ")
        if tp8 > ceiling_dbtp:
            trim_db = (ceiling_dbtp - 0.05) - tp8
            cand = cand.apply_gain_db(trim_db)
            return cand, _lufs_of(cand), float(ceiling_dbtp - 0.05), True
        return cand, current_lufs, float(tp8), False

    # Start at the linear gain estimate and solve with bracketed damped secant updates
    g = float(np.clip(target_lufs - initial_lufs, min_gain_db, max_gain_db))
    lo_g: float | None = None
    lo_lufs: float | None = None
    hi_g: float | None = None
    hi_lufs: float | None = None
    prev_g: float | None = None
    prev_lufs: float | None = None
    last_slope: float | None = None

    best_buf: AudioBuffer | None = None
    best_err = float("inf")
    best_lufs = float("-inf")
    best_tp4: float | None = None
    best_g = g
    best_trimmed = False

    for _ in range(max_iters):
        cand, measured, tp4, trimmed = _apply(
            g,
            best_verified_err=best_err if best_tp4 is not None else None,
            coarse_clipper=use_coarse_clipper,
        )
        if not np.isfinite(measured):
            break

        err = target_lufs - measured
        if abs(err) < best_err and (tp4 is not None or best_tp4 is None):
            best_err = abs(err)
            best_buf = cand
            best_lufs = measured
            best_tp4 = tp4
            best_g = g
            best_trimmed = trimmed
        if abs(err) <= tolerance_lufs:
            break

        if prev_g is not None and prev_lufs is not None and abs(g - prev_g) > 1e-6:
            slope = (measured - prev_lufs) / (g - prev_g)
            if slope > 1e-4:
                last_slope = slope

        if err > 0:
            lo_g = g
            lo_lufs = measured
        else:
            hi_g = g
            hi_lufs = measured

        if lo_g is not None and hi_g is not None:
            width = hi_g - lo_g
            if width < min_bracket_width_db:
                break
            margin = 0.1 * width
            next_g: float | None = None

            # Try secant step from the last two evaluations first
            if prev_g is not None and prev_lufs is not None and abs(g - prev_g) > 1e-6:
                sec_slope = (measured - prev_lufs) / (g - prev_g)
                if sec_slope > 1e-4:
                    sec_g = g + err / sec_slope
                    if lo_g + margin <= sec_g <= hi_g - margin:
                        next_g = sec_g

            # Fall back to bracket regula falsi if within interior margin
            if next_g is None and lo_lufs is not None and hi_lufs is not None:
                bracket_slope = (hi_lufs - lo_lufs) / width
                if bracket_slope > 1e-4:
                    rf_g = lo_g + (target_lufs - lo_lufs) / bracket_slope
                    if lo_g + margin <= rf_g <= hi_g - margin:
                        next_g = rf_g

            # Guaranteed bracket shrinkage via midpoint bisection fallback
            if next_g is None:
                next_g = 0.5 * (lo_g + hi_g)
        else:
            # Unbracketed expansion: damped secant when local slope is available
            next_g = None
            if prev_g is not None and prev_lufs is not None and abs(g - prev_g) > 1e-6:
                sec_slope = (measured - prev_lufs) / (g - prev_g)
                if sec_slope > 1e-3:
                    damped_step = float(np.clip(0.9 * (err / sec_slope), -18.0, 18.0))
                    if (err > 0 and damped_step > 0) or (err < 0 and damped_step < 0):
                        next_g = float(np.clip(g + damped_step, min_gain_db, max_gain_db))

            if next_g is None:
                pos_mult = 1.8 if is_hyper_loud else 1.25
                neg_mult = 1.3 if is_hyper_loud else 1.15
                if err > 0:
                    next_g = min(max_gain_db, g + max(err * pos_mult, 0.15))
                else:
                    next_g = max(min_gain_db, g + min(err * neg_mult, -0.15))

        # Clamp-stall guard: stop immediately if gain cannot advance further
        if abs(next_g - g) < 1e-6:
            break

        prev_g = g
        prev_lufs = measured
        g = next_g

    if best_buf is None:
        raise RuntimeError(
            "master_bus failed to produce a finite loudness measurement for non-silent audio"
        )

    # When the inner loop searched with the coarse soft clipper, render the final
    # candidate through the full 4x VHQ soft clipper and 4x VHQ true-peak verification.
    needs_refine = best_trimmed
    if use_coarse_clipper:
        best_buf, best_lufs, best_tp4, best_trimmed = _apply(
            best_g, verify_tp=True, coarse_clipper=False
        )
        if not np.isfinite(best_lufs) or best_tp4 is None:
            raise RuntimeError(
                "master_bus failed to produce a finite loudness measurement for non-silent audio"
            )
        best_err = abs(target_lufs - best_lufs)
        needs_refine = True
    elif best_tp4 is None:
        best_tp4 = measure_true_peak_dbtp(best_buf, oversample=4, quality="VHQ")
        if best_tp4 > ceiling_dbtp:
            trim_db = (ceiling_dbtp - 0.05) - best_tp4
            best_buf = best_buf.apply_gain_db(trim_db)
            best_tp4 = ceiling_dbtp - 0.05
            best_lufs = _lufs_of(best_buf)
            best_err = abs(target_lufs - best_lufs)
            needs_refine = True

    # Conditional 8x VHQ safety guard only when 4x peak is within 0.25 dB of ceiling.
    best_buf, best_lufs, final_tp, trimmed_tp8 = _apply_tp8_guard(best_buf, best_tp4, best_lufs)
    if trimmed_tp8:
        best_err = abs(target_lufs - best_lufs)
        needs_refine = True

    # Allow one refinement pass if a true-peak trim or coarse-to-final clipper switch
    # moved integrated loudness outside tolerance.
    if needs_refine and best_err > tolerance_lufs:
        rem_err = target_lufs - best_lufs
        eff_slope = last_slope if (last_slope is not None and last_slope > 0.1) else 0.7
        refine_step = float(np.clip(rem_err / eff_slope, -6.0, 6.0))
        refine_g = float(np.clip(best_g + refine_step, min_gain_db, max_gain_db))
        if abs(refine_g - best_g) >= min_bracket_width_db:
            r_cand, r_lufs, r_tp4, _ = _apply(
                refine_g, verify_tp=True, coarse_clipper=False
            )
            if np.isfinite(r_lufs) and r_tp4 is not None:
                r_cand, r_lufs, r_final_tp, _ = _apply_tp8_guard(r_cand, r_tp4, r_lufs)
                r_err = abs(target_lufs - r_lufs)
                if r_err < best_err:
                    best_buf = r_cand
                    best_err = r_err
                    final_tp = r_final_tp

    if best_err > tolerance_lufs:
        warnings.warn(
            f"master_bus could not reach target {target_lufs} LUFS within {tolerance_lufs} LU "
            f"(best err {best_err:.2f} LU) under ceiling {ceiling_dbtp} dBTP; "
            "returning closest achievable result",
            UserWarning,
            stacklevel=warning_stacklevel,
        )
    return best_buf, float(final_tp)


def master_bus(
    buf: AudioBuffer,
    *,
    target_lufs: Annotated[float, Param(min=-40.0, max=0.0, unit="LUFS", description="Target integrated loudness")] = -10.5,
    ceiling_dbtp: Annotated[float, Param(min=-12.0, max=0.0, unit="dBTP", description="Maximum true-peak ceiling")] = -1.0,
    tolerance_lufs: Annotated[float, Param(min=0.01, unit="LU", description="Acceptable LUFS solver tolerance")] = 0.15,
    max_iters: Annotated[int, Param(min=1, unit="iters", description="Maximum loudness solver iterations")] = 16,
    look: str | MasterLook | FXChain | None = None,
    master_chain: FXChain | None = None,
) -> AudioBuffer:
    """Master `buf` to `target_lufs` (±tolerance) while strictly enforcing `<= ceiling_dbtp`.

    Uses a modular pre-limiter ``FXChain`` (either user-supplied via ``master_chain``
    / ``look=FXChain`` or built via :func:`build_master_chain`), followed by
    ``pedalboard.BrickwallLimiter(true_peak=True)`` inside a bracketed monotone solver
    (ADR 0003) verified with 4x/8x ``soxr`` oversampled true-peak measurement.
    """
    mastered, _ = _master_bus_with_true_peak(
        buf,
        target_lufs=target_lufs,
        ceiling_dbtp=ceiling_dbtp,
        tolerance_lufs=tolerance_lufs,
        max_iters=max_iters,
        look=look,
        master_chain=master_chain,
        warning_stacklevel=3,
    )
    return mastered


@dataclass(frozen=True)
class MasterPipeline:
    """Shared mastering pipeline used by ``Session.render`` and ``Session.render_preview``.

    Executes pre-limiter ``master_look`` / ``master_chain`` processing via
    :func:`master_bus`, master strip width (with 120 Hz LR4 mono sub-bass
    protection) and gain, optional ``post_master_fx``, and final 8x ``VHQ``
    true-peak and integrated LUFS verification/re-limiting (ADR 0003) while
    preserving exact digital silence past trailing ``hard_cut`` zeros.
    """

    target_lufs: float = -10.5
    ceiling_dbtp: float = -1.0
    tolerance_lufs: float = 0.15
    max_iters: int = 16
    master_look: str | MasterLook | FXChain | None = None
    master_chain: FXChain | None = None
    master_width: float = 1.0
    master_gain_db: float = 0.0
    mono_below_hz: float | None = 120.0
    post_master_fx: FXChain | None = None
    bypass_mastering: bool = False

    def process_with_true_peak(
        self,
        buf: AudioBuffer,
        *,
        width_curve: np.ndarray | None = None,
        gain_db_curve: np.ndarray | None = None,
        post_fx_curves: dict[int, dict[str, np.ndarray]] | None = None,
        timeline: Timeline | None = None,
        master_bus_fn: Callable[..., AudioBuffer] | None = None,
        warning_stacklevel: int = 3,
    ) -> tuple[AudioBuffer, float | None]:
        """Run the full mastering pipeline and return ``(audio, verified_8x_true_peak)``."""
        from vibewhl.fx.chain import FXChain

        resolved_look: MasterLook | None = None
        effective_master_chain: FXChain | None = None
        if not self.bypass_mastering:
            if self.master_chain is not None and self.master_look is not None:
                raise ValueError(
                    "Pass either 'master_look' or 'master_chain', not both"
                )
            if isinstance(self.master_look, FXChain):
                effective_master_chain = self.master_look
            else:
                resolved_look = resolve_master_look(self.master_look)
                effective_master_chain = self.master_chain

        total = buf.num_samples
        if total == 0:
            return AudioBuffer.silence(0), None

        master_true_peak: float | None = None
        use_default_master = master_bus_fn is None or master_bus_fn is master_bus
        if self.bypass_mastering:
            work = buf
        elif use_default_master:
            work, master_true_peak = _master_bus_with_true_peak(
                buf,
                target_lufs=self.target_lufs,
                ceiling_dbtp=self.ceiling_dbtp,
                tolerance_lufs=self.tolerance_lufs,
                max_iters=self.max_iters,
                look=resolved_look,
                master_chain=effective_master_chain,
                warning_stacklevel=warning_stacklevel,
            )
        elif effective_master_chain is not None:
            work = master_bus_fn(
                buf,
                target_lufs=self.target_lufs,
                ceiling_dbtp=self.ceiling_dbtp,
                look=resolved_look,
                master_chain=effective_master_chain,
            )
        else:
            work = master_bus_fn(
                buf,
                target_lufs=self.target_lufs,
                ceiling_dbtp=self.ceiling_dbtp,
                look=resolved_look,
            )

        post_modified = False
        if width_curve is not None:
            work = apply_width_curve(
                work, width_curve, mono_below_hz=self.mono_below_hz
            )
            post_modified = True
        elif abs(float(self.master_width) - 1.0) > 1e-6:
            work = work.apply_width(
                self.master_width, mono_below_hz=self.mono_below_hz
            )
            post_modified = True

        if gain_db_curve is not None:
            work = apply_gain_db_curve(work, gain_db_curve)
            post_modified = True
        elif abs(float(self.master_gain_db)) > 1e-12:
            work = work.apply_gain_db(self.master_gain_db)
            post_modified = True

        if self.post_master_fx is not None:
            work = self.post_master_fx.process(
                work,
                param_curves=post_fx_curves,
                timeline=timeline,
            ).pad_or_trim(total)
            post_modified = True

        if post_modified:
            master_true_peak = None
            if not self.bypass_mastering:
                nonzero_frames = np.flatnonzero(np.any(work.data != 0.0, axis=0))
                tail_start = (
                    int(nonzero_frames[-1]) + 1 if nonzero_frames.size > 0 else 0
                )
                if tail_start > 0:
                    post_peak = measure_true_peak_dbtp(
                        work, oversample=8, quality="VHQ"
                    )
                    post_lufs = _measure_integrated_lufs(work)
                    needs_relimit = post_peak > self.ceiling_dbtp or (
                        np.isfinite(post_lufs)
                        and abs(post_lufs - self.target_lufs) > self.tolerance_lufs
                    )
                    if needs_relimit:
                        if use_default_master:
                            work, _ = _master_bus_with_true_peak(
                                work,
                                target_lufs=self.target_lufs,
                                ceiling_dbtp=self.ceiling_dbtp,
                                tolerance_lufs=self.tolerance_lufs,
                                max_iters=self.max_iters,
                                look=None,
                                master_chain=None,
                                warning_stacklevel=warning_stacklevel,
                            )
                            work = work.pad_or_trim(total)
                            if tail_start < total:
                                trimmed_tail = work.data.copy()
                                trimmed_tail[:, tail_start:] = 0.0
                                work = AudioBuffer._from_trusted(trimmed_tail)
                        else:
                            work = master_bus_fn(
                                work,
                                target_lufs=self.target_lufs,
                                ceiling_dbtp=self.ceiling_dbtp,
                                look=None,
                            ).pad_or_trim(total)
                            if tail_start < total:
                                trimmed_tail = work.data.copy()
                                trimmed_tail[:, tail_start:] = 0.0
                                work = AudioBuffer._from_trusted(trimmed_tail)

        return work, master_true_peak

    def process(
        self,
        buf: AudioBuffer,
        *,
        width_curve: np.ndarray | None = None,
        gain_db_curve: np.ndarray | None = None,
        post_fx_curves: dict[int, dict[str, np.ndarray]] | None = None,
        timeline: Timeline | None = None,
        master_bus_fn: Callable[..., AudioBuffer] | None = None,
    ) -> AudioBuffer:
        """Run the full mastering pipeline and return the mastered :class:`AudioBuffer`."""
        mastered, _ = self.process_with_true_peak(
            buf,
            width_curve=width_curve,
            gain_db_curve=gain_db_curve,
            post_fx_curves=post_fx_curves,
            timeline=timeline,
            master_bus_fn=master_bus_fn,
        )
        return mastered
