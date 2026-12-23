"""Iterative LUFS + 8x oversampled ITU-R BS.1770 true-peak mastering."""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated

import numpy as np
import pyloudnorm as pyln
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

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.dsp import _measure_integrated_lufs, measure_true_peak_dbtp
from vibewhl.core.params import Param
from vibewhl.fx._master_dsp import (  # noqa: F401
    _apply_3band_mbc,
    _causal_ar_envelope,
    _lr4_allpass,
    _lr4_hp,
    _lr4_lp,
    _oversampled_soft_clip,
    apply_3band_mbc,
    apply_soft_clipper,
    apply_tape_warmth,
    apply_ultrasonic_lowpass,
)
from vibewhl.fx._pedalboard import run_pedalboard
from vibewhl.fx.oversample import validate_oversample

if TYPE_CHECKING:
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

    def _apply(
        gain_db: float,
        *,
        verify_tp: bool = False,
        best_verified_err: float | None = None,
    ) -> tuple[AudioBuffer, float, float | None, bool]:
        if trailing_clipper is not None:
            driven = work_buf.apply_gain_db(float(gain_db))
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

    # Ensure best_buf has a verified 4x VHQ true-peak reading (reusing it if already verified).
    trimmed_post = best_trimmed
    if best_tp4 is None:
        best_tp4 = measure_true_peak_dbtp(best_buf, oversample=4, quality="VHQ")
        if best_tp4 > ceiling_dbtp:
            trim_db = (ceiling_dbtp - 0.05) - best_tp4
            best_buf = best_buf.apply_gain_db(trim_db)
            best_tp4 = ceiling_dbtp - 0.05
            best_lufs = _lufs_of(best_buf)
            best_err = abs(target_lufs - best_lufs)
            trimmed_post = True

    # Conditional 8x VHQ safety guard only when 4x peak is within 0.25 dB of ceiling.
    best_buf, best_lufs, final_tp, trimmed_tp8 = _apply_tp8_guard(best_buf, best_tp4, best_lufs)
    if trimmed_tp8:
        best_err = abs(target_lufs - best_lufs)
        trimmed_post = True

    # Allow one refinement pass if a true-peak trim moved LUFS outside tolerance.
    if trimmed_post and best_err > tolerance_lufs:
        rem_err = target_lufs - best_lufs
        eff_slope = last_slope if (last_slope is not None and last_slope > 0.1) else 0.7
        refine_step = float(np.clip(rem_err / eff_slope, -6.0, 6.0))
        refine_g = float(np.clip(best_g + refine_step, min_gain_db, max_gain_db))
        if abs(refine_g - best_g) >= min_bracket_width_db:
            r_cand, r_lufs, r_tp4, _ = _apply(refine_g, verify_tp=True)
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
            stacklevel=2,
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
    )
    return mastered
