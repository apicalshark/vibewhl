"""Iterative LUFS + 8x oversampled ITU-R BS.1770 true-peak mastering."""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, Literal

import numpy as np
from pedalboard import (
    BrickwallLimiter,
    Gain,
    HighpassFilter,
    HighShelfFilter,
    LowShelfFilter,
    PeakFilter,
    Pedalboard,
)

from vibewhl.core.automation import apply_gain_db_curve, apply_width_curve
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.delivery import (
    DELIVERY_PRESETS,  # noqa: F401
    DeliveryPreset,
    resolve_delivery_preset,
)
from vibewhl.core.dsp import (
    _measure_integrated_lufs,
    measure_true_peak_dbtp,
    validate_oversample,
)
from vibewhl.core.errors import DSPExecutionError, ParameterValidationError
from vibewhl.core.params import Param
from vibewhl.fx._master_dsp import (  # noqa: F401
    _apply_3band_mbc,
    _causal_ar_envelope,
    _gated_band_rms,
    _lr4_allpass,
    _lr4_hp,
    _lr4_lp,
    _oversampled_soft_clip,
    apply_3band_mbc,
    apply_soft_clipper,
    apply_tape_warmth,
    apply_ultrasonic_lowpass,
    register_soft_clip_resolver,
)
from vibewhl.fx._pedalboard import run_pedalboard

register_soft_clip_resolver(lambda: _oversampled_soft_clip)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from vibewhl.core.timeline import Timeline
    from vibewhl.fx.chain import FXChain, FXStage

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MasterLook:
    """LYNX-inspired 5-stage studio mastering preset (7-band EQ + 3-band MBC + tone/width)."""

    name: str
    low_110_db: Annotated[
        float,
        Param(min=-12.0, max=12.0, unit="dB", description="110 Hz low-shelf gain"),
    ] = 0.0
    mud_300_db: Annotated[
        float,
        Param(
            min=-12.0, max=12.0, unit="dB", description="300 Hz mud-carve peaking gain"
        ),
    ] = 0.0
    mid_1200_db: Annotated[
        float,
        Param(
            min=-12.0, max=12.0, unit="dB", description="1.2 kHz midrange peaking gain"
        ),
    ] = 0.0
    deharsh_2800_db: Annotated[
        float,
        Param(
            min=-12.0, max=12.0, unit="dB", description="2.8 kHz ear-fatigue cut gain"
        ),
    ] = -1.5
    pres_4000_db: Annotated[
        float,
        Param(
            min=-12.0, max=12.0, unit="dB", description="4 kHz presence peaking gain"
        ),
    ] = 0.0
    air_10000_db: Annotated[
        float,
        Param(min=-12.0, max=12.0, unit="dB", description="10 kHz high-shelf air gain"),
    ] = 0.0
    mb_ratio_lo: Annotated[
        float,
        Param(
            min=1.0, unit="ratio", description="Low-band multiband compression ratio"
        ),
    ] = 2.0
    mb_ratio_mid: Annotated[
        float,
        Param(
            min=1.0, unit="ratio", description="Mid-band multiband compression ratio"
        ),
    ] = 2.2
    mb_ratio_hi: Annotated[
        float,
        Param(
            min=1.0, unit="ratio", description="High-band multiband compression ratio"
        ),
    ] = 2.5
    tape_warmth: Annotated[
        float,
        Param(
            min=0.0, max=1.0, unit="ratio", description="Warm tape saturation amount"
        ),
    ] = 0.0
    stereo_width: Annotated[
        float,
        Param(min=0.0, unit="ratio", description="Mid/Side stereo width multiplier"),
    ] = 1.0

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


def build_master_look_chain(
    look: str | MasterLook,
    *,
    oversample: Annotated[
        int,
        Param(
            min=1,
            max=8,
            choices=(1, 2, 4, 8),
            unit="x",
            description="Oversampling factor",
        ),
    ] = 4,
    linear_phase: bool = False,
) -> FXChain:
    """Convert any ``MasterLook`` preset into a standard, editable ``FXChain``."""
    from vibewhl.fx.chain import FXChain

    factor = validate_oversample(oversample)
    look_obj = resolve_master_look(look)
    if look_obj is None:
        raise ValueError(
            "build_master_look_chain requires a valid MasterLook name or instance"
        )

    chain = FXChain()
    if linear_phase:
        chain.linear_phase_eq(
            bands=[
                {"type": "highpass", "freq_hz": 25.0, "order": 2},
                {"type": "low_shelf", "freq_hz": 110.0, "gain_db": look_obj.low_110_db},
                {
                    "type": "peak",
                    "freq_hz": 300.0,
                    "gain_db": look_obj.mud_300_db,
                    "q": 1.2,
                },
                {
                    "type": "peak",
                    "freq_hz": 1200.0,
                    "gain_db": look_obj.mid_1200_db,
                    "q": 1.0,
                },
                {
                    "type": "peak",
                    "freq_hz": 2800.0,
                    "gain_db": look_obj.deharsh_2800_db,
                    "q": 1.8,
                },
                {
                    "type": "peak",
                    "freq_hz": 4000.0,
                    "gain_db": look_obj.pres_4000_db,
                    "q": 1.4,
                },
                {
                    "type": "high_shelf",
                    "freq_hz": 10000.0,
                    "gain_db": look_obj.air_10000_db,
                },
            ]
        )
    else:
        chain.add_processor(
            HighpassFilter(cutoff_frequency_hz=25.0), name="eq_highpass"
        )
        chain.add_processor(
            LowShelfFilter(cutoff_frequency_hz=110.0, gain_db=look_obj.low_110_db),
            name="eq_low_shelf",
        )
        chain.add_processor(
            PeakFilter(cutoff_frequency_hz=300.0, gain_db=look_obj.mud_300_db, q=1.2),
            name="eq_mud_peak",
        )
        chain.add_processor(
            PeakFilter(cutoff_frequency_hz=1200.0, gain_db=look_obj.mid_1200_db, q=1.0),
            name="eq_mid_peak",
        )
        chain.add_processor(
            PeakFilter(
                cutoff_frequency_hz=2800.0, gain_db=look_obj.deharsh_2800_db, q=1.8
            ),
            name="eq_deharsh_peak",
        )
        chain.add_processor(
            PeakFilter(
                cutoff_frequency_hz=4000.0, gain_db=look_obj.pres_4000_db, q=1.4
            ),
            name="eq_presence_peak",
        )
        chain.add_processor(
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
    target_lufs: Annotated[
        float,
        Param(
            min=-40.0, max=0.0, unit="LUFS", description="Target integrated loudness"
        ),
    ] = -10.5,
    ceiling_dbtp: Annotated[
        float,
        Param(min=-12.0, max=0.0, unit="dBTP", description="True-peak limiter ceiling"),
    ] = -1.0,
    include_glue: bool = True,
    include_hyper_loud: bool | None = None,
    linear_phase: bool = False,
) -> FXChain:
    """Build the full inspectable pre-limiter mastering ``FXChain``."""
    from vibewhl.fx.chain import FXChain

    look_obj = resolve_master_look(look)
    chain = (
        build_master_look_chain(look_obj, linear_phase=linear_phase)
        if look_obj is not None
        else FXChain()
    )
    is_hyper_loud = (
        (target_lufs > -8.0) if include_hyper_loud is None else bool(include_hyper_loud)
    )
    limiter_ceiling = ceiling_dbtp - 0.15

    if is_hyper_loud:
        chain.ultrasonic_lowpass(cutoff_hz=18500.0, order=4)
        if include_glue:
            chain.compressor(
                threshold_db=-14.0,
                ratio=2.5,
                attack_ms=8.0,
                release_ms=55.0,
                stereo_link=1.0,
            )
            chain._stages[-1].name = "glue_compressor"
        chain.soft_clipper(
            ceiling_db=limiter_ceiling + 0.25, oversample=4, drive_db=0.0
        )
    elif include_glue:
        chain.compressor(
            threshold_db=-10.0,
            ratio=2.5,
            attack_ms=10.0,
            release_ms=80.0,
            stereo_link=1.0,
        )
        chain._stages[-1].name = "glue_compressor"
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
    return (
        build_master_look_chain(look, oversample=oversample)
        .process(buf)
        .pad_or_trim(buf.num_samples)
    )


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
    target_lufs: Annotated[
        float, Param(unit="LUFS", description="Target integrated loudness")
    ] = -10.5,
    ceiling_dbtp: Annotated[
        float,
        Param(max=0.0, unit="dBTP", description="Maximum true-peak limiter ceiling"),
    ] = -1.0,
    tolerance_lufs: Annotated[
        float,
        Param(min=0.01, unit="LU", description="Acceptable LUFS solver tolerance"),
    ] = 0.15,
    max_iters: Annotated[
        int,
        Param(min=1, unit="iters", description="Maximum loudness solver iterations"),
    ] = 16,
    look: str | MasterLook | FXChain | None = None,
    master_chain: FXChain | None = None,
    warn_on_tolerance_miss: bool = False,
    warning_stacklevel: int = 2,
    lufs_measure_samples: int | None = None,
    limiter_backend: Literal["brickwall", "maximizer"] = "brickwall",
    maximizer_character: Literal["transparent", "punchy", "modern"] = "transparent",
    require_8x_true_peak: bool = False,
    metrics_out: dict[str, float] | None = None,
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
        if (
            last_stage.name == "soft_clipper"
            or last_stage.method_name == "soft_clipper"
        ):
            trailing_clipper = last_stage
            pre_chain = FXChain()
            pre_chain._stages = list(effective_chain.stages[:last_idx])
        elif last_stage.name == "glue_compressor":
            trailing_glue = last_stage
            pre_chain = FXChain()
            pre_chain._stages = list(effective_chain.stages[:last_idx])

    work_buf = pre_chain.process(base_buf).pad_or_trim(buf.num_samples)

    # Native vectorized ITU-R BS.1770-4 DeMan K-weighting via _measure_integrated_lufs.
    def _lufs_of(candidate: AudioBuffer) -> float:
        if (
            lufs_measure_samples is not None
            and 0 < lufs_measure_samples < candidate.num_samples
        ):
            body = AudioBuffer._from_trusted(candidate.data[:, :lufs_measure_samples])
            return _measure_integrated_lufs(body)
        return _measure_integrated_lufs(candidate)

    initial_lufs = _lufs_of(work_buf)
    if not np.isfinite(initial_lufs):
        return AudioBuffer._from_trusted(work_buf.data.copy()), None

    min_gain_db = -36.0
    max_gain_db = 54.0
    min_bracket_width_db = 0.05
    tp8_guard_margin_db = 0.25

    limiter_ceiling = ceiling_dbtp - 0.15
    is_hyper_loud = trailing_clipper is not None or target_lufs > -8.0
    release_ms = 35.0 if is_hyper_loud else 80.0
    lookahead_ms = 4.0 if is_hyper_loud else 5.0

    use_maximizer = str(limiter_backend).strip().lower() == "maximizer"
    if str(limiter_backend).strip().lower() not in ("brickwall", "maximizer"):
        raise ValueError(
            f"limiter_backend must be 'brickwall' or 'maximizer', got {limiter_backend!r}"
        )

    fused_glue_plugin: Any | None = None
    use_glue_final_board = False
    if (
        not use_maximizer
        and trailing_clipper is None
        and trailing_glue is not None
        and trailing_glue.mix >= 1.0 - 1e-6
    ):
        if trailing_glue.is_plugin:
            fused_glue_plugin = trailing_glue.processor
            use_glue_final_board = True
        elif (
            trailing_glue.name == "glue_compressor"
            and trailing_glue.method_name == "compressor"
        ):
            gp = trailing_glue.params
            slink = float(gp.get("stereo_link", 1.0))
            if (
                gp.get("sidechain") is None
                and not bool(gp.get("mid_side", False))
                and not bool(gp.get("auto_release", False))
                and not bool(gp.get("auto_gain", False))
                and str(gp.get("model", "clean")).strip().lower() == "clean"
                and str(gp.get("detector", "peak")).strip().lower() == "peak"
                and (slink <= 1e-6 or slink >= 1.0 - 1e-6)
                and float(gp.get("knee_db", 0.0)) == 0.0
                and float(gp.get("makeup_db", 0.0)) == 0.0
                and float(gp.get("sc_hpf_hz", 0.0)) == 0.0
            ):
                from pedalboard import Compressor as _PbCompressor

                fused_glue_plugin = _PbCompressor(
                    threshold_db=float(gp.get("threshold_db", -10.0)),
                    ratio=float(gp.get("ratio", 2.5)),
                    attack_ms=float(gp.get("attack_ms", 10.0)),
                    release_ms=float(gp.get("release_ms", 80.0)),
                )
                if slink <= 1e-6:
                    use_glue_final_board = True
                else:
                    # Pedalboard Compressor is dual-mono; fuse on final pass for
                    # balanced stereo mixes, and keep StereoCompressor on the final
                    # pass when L/R RMS imbalance exceeds 1.0 dB to preserve stereo link.
                    _l_rms = float(
                        np.sqrt(np.mean(np.square(work_buf.data[0], dtype=np.float64)))
                    )
                    _r_rms = float(
                        np.sqrt(np.mean(np.square(work_buf.data[1], dtype=np.float64)))
                    )
                    _is_lr_asymmetric = (
                        _l_rms > 1e-9
                        and _r_rms > 1e-9
                        and abs(20.0 * float(np.log10(_l_rms / _r_rms))) > 1.0
                    ) or ((_l_rms > 1e-6) != (_r_rms > 1e-6))
                    use_glue_final_board = not _is_lr_asymmetric

    use_glue_board = fused_glue_plugin is not None
    use_lim_only_board = not use_maximizer and (
        trailing_clipper is not None
        or (trailing_glue is not None and not use_glue_final_board)
    )
    use_plain_board = (
        not use_maximizer and trailing_clipper is None and trailing_glue is None
    )

    gain_plugin = Gain(gain_db=0.0) if (use_glue_board or use_plain_board) else None
    search_gain_plugin = (
        Gain(gain_db=0.0) if (use_glue_board or use_plain_board) else None
    )
    bypass_gain_plugin = Gain(gain_db=0.0) if use_glue_board else None

    def _make_lim(tp: bool) -> BrickwallLimiter:
        return BrickwallLimiter(
            ceiling_db=float(limiter_ceiling),
            release_ms=release_ms,
            lookahead_ms=lookahead_ms,
            true_peak=tp,
        )

    lim_only_board: Pedalboard | None = (
        Pedalboard([_make_lim(True)]) if use_lim_only_board else None
    )
    lim_only_search_board: Pedalboard | None = (
        Pedalboard([_make_lim(False)]) if use_lim_only_board else None
    )
    glue_board: Pedalboard | None = (
        Pedalboard([gain_plugin, fused_glue_plugin, _make_lim(True)])
        if (
            use_glue_board and fused_glue_plugin is not None and gain_plugin is not None
        )
        else None
    )
    glue_search_board: Pedalboard | None = (
        Pedalboard([search_gain_plugin, fused_glue_plugin, _make_lim(False)])
        if (
            use_glue_board
            and fused_glue_plugin is not None
            and search_gain_plugin is not None
        )
        else None
    )
    glue_bypass_board: Pedalboard | None = (
        Pedalboard([bypass_gain_plugin, fused_glue_plugin])
        if (
            use_glue_board
            and fused_glue_plugin is not None
            and bypass_gain_plugin is not None
        )
        else None
    )
    plain_board: Pedalboard | None = (
        Pedalboard([gain_plugin, _make_lim(True)])
        if (use_plain_board and gain_plugin is not None)
        else None
    )
    plain_search_board: Pedalboard | None = (
        Pedalboard([search_gain_plugin, _make_lim(False)])
        if (use_plain_board and search_gain_plugin is not None)
        else None
    )

    # Pre-compute work_buf sample peak (zero-allocation) for >= 6.0 dB low-peak limiter bypass.
    _work_peak_lin = (
        max(float(work_buf.data.max()), float(-work_buf.data.min()))
        if work_buf.num_samples
        else 0.0
    )
    _work_peak_dbfs = (
        20.0 * float(np.log10(_work_peak_lin)) if _work_peak_lin > 1e-12 else -240.0
    )
    _low_peak_bypass_margin_db = 3.5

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

    def _peak_dbfs(arr: np.ndarray) -> float:
        pk = max(float(arr.max()), float(-arr.min())) if arr.size else 0.0
        return 20.0 * float(np.log10(pk)) if pk > 1e-12 else -240.0

    def _lufs_after_trim(
        cand_buf: AudioBuffer, prev_lufs: float, trim_db: float
    ) -> float:
        # BS.1770 integrated loudness shifts analytically by trim_db when safely above
        # the -70 LUFS absolute gate; only re-scan near/below the gate.
        est = prev_lufs + trim_db
        if np.isfinite(est) and est > -60.0:
            return float(est)
        return _lufs_of(cand_buf)

    def _run_limiter(
        sig_buf: AudioBuffer, *, fast_limiter: bool = False
    ) -> tuple[np.ndarray, bool]:
        if use_maximizer:
            from vibewhl.fx.dynamics import adaptive_maximizer

            return (
                adaptive_maximizer(
                    sig_buf,
                    threshold_db=float(limiter_ceiling),
                    ceiling_db=float(limiter_ceiling),
                    release_ms=release_ms,
                    lookahead_ms=lookahead_ms,
                    character=maximizer_character,
                    true_peak=not fast_limiter,
                    verify_true_peak=False,
                ).data,
                True,
            )
        if _peak_dbfs(sig_buf.data) <= limiter_ceiling - _low_peak_bypass_margin_db:
            return sig_buf.data.copy(), False
        board = lim_only_search_board if fast_limiter else lim_only_board
        assert board is not None
        board.reset()
        return run_pedalboard(board, sig_buf.data, SAMPLE_RATE, reset=True), True

    def _apply(
        gain_db: float,
        *,
        verify_tp: bool = False,
        coarse_clipper: bool = False,
        fast_limiter: bool = False,
    ) -> tuple[AudioBuffer, float, float | None, bool, bool, bool]:
        """Return ``(cand, lufs, tp, trimmed, tp_is_8x, limiter_active)``."""
        limiter_active = True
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
                clipped = AudioBuffer._from_trusted(wet_arr).pad_or_trim(
                    buf.num_samples
                )
            else:
                clipped = trailing_clipper.process(driven).pad_or_trim(buf.num_samples)
            out, limiter_active = _run_limiter(clipped, fast_limiter=fast_limiter)
        elif trailing_glue is not None:
            can_use_fused_glue = (
                glue_board is not None
                and not use_maximizer
                and (fast_limiter or use_glue_final_board)
            )
            if can_use_fused_glue:
                if (
                    _work_peak_dbfs + float(gain_db)
                    <= limiter_ceiling - _low_peak_bypass_margin_db
                    and glue_bypass_board is not None
                    and bypass_gain_plugin is not None
                ):
                    glue_bypass_board.reset()
                    bypass_gain_plugin.gain_db = float(gain_db)
                    out = run_pedalboard(
                        glue_bypass_board, work_buf.data, SAMPLE_RATE, reset=True
                    )
                    limiter_active = False
                else:
                    g_board = glue_search_board if fast_limiter else glue_board
                    g_plug = search_gain_plugin if fast_limiter else gain_plugin
                    assert g_board is not None and g_plug is not None
                    g_board.reset()
                    g_plug.gain_db = float(gain_db)
                    out = run_pedalboard(
                        g_board, work_buf.data, SAMPLE_RATE, reset=True
                    )
            else:
                driven = work_buf.apply_gain_db(float(gain_db))
                glued = trailing_glue.process(driven).pad_or_trim(buf.num_samples)
                out, limiter_active = _run_limiter(glued, fast_limiter=fast_limiter)
        elif use_maximizer:
            driven = work_buf.apply_gain_db(float(gain_db))
            out, limiter_active = _run_limiter(driven, fast_limiter=fast_limiter)
        else:
            if (
                _work_peak_dbfs + float(gain_db)
                <= limiter_ceiling - _low_peak_bypass_margin_db
            ):
                scale = np.float32(10.0 ** (float(gain_db) / 20.0))
                out = (work_buf.data * scale).astype(np.float32)
                limiter_active = False
            else:
                p_board = plain_search_board if fast_limiter else plain_board
                p_plug = search_gain_plugin if fast_limiter else gain_plugin
                assert p_board is not None and p_plug is not None
                p_board.reset()
                p_plug.gain_db = float(gain_db)
                out = run_pedalboard(p_board, work_buf.data, SAMPLE_RATE, reset=True)

        cand = AudioBuffer(out).pad_or_trim(buf.num_samples)
        lufs = _lufs_of(cand)
        if not np.isfinite(lufs):
            return cand, lufs, None, False, False, limiter_active

        # Decouple true-peak verification from the inner monotonic solver loop:
        # only run true-peak verification and trimming when explicitly requested.
        if not verify_tp or (coarse_clipper and use_coarse_clipper):
            return cand, lufs, None, False, False, limiter_active

        # Skip throwaway 4x scan before 8x VHQ scan on hot or active-limiter mixes.
        use_direct_8x = (
            require_8x_true_peak
            or limiter_active
            or _peak_dbfs(cand.data) >= ceiling_dbtp - tp8_guard_margin_db
        )
        if use_direct_8x:
            tp8 = measure_true_peak_dbtp(cand, oversample=8, quality="VHQ")
            trimmed = False
            if tp8 > ceiling_dbtp:
                trim_db = (ceiling_dbtp - 0.05) - tp8
                cand = cand.apply_gain_db(trim_db)
                tp8 = ceiling_dbtp - 0.05
                lufs = _lufs_after_trim(cand, lufs, trim_db)
                trimmed = True
            return cand, lufs, float(tp8), trimmed, True, limiter_active

        tp4 = measure_true_peak_dbtp(cand, oversample=4, quality="VHQ")
        trimmed = False
        if tp4 > ceiling_dbtp:
            trim_db = (ceiling_dbtp - 0.05) - tp4
            cand = cand.apply_gain_db(trim_db)
            tp4 = ceiling_dbtp - 0.05
            lufs = _lufs_after_trim(cand, lufs, trim_db)
            trimmed = True
        return cand, lufs, float(tp4), trimmed, False, limiter_active

    def _apply_tp8_guard(
        cand: AudioBuffer,
        tp_val: float,
        current_lufs: float,
        *,
        already_8x: bool = False,
    ) -> tuple[AudioBuffer, float, float, bool, bool]:
        """Run 8x VHQ true-peak guard whenever 4x peak is within 0.25 dB of ceiling (ADR 0003)."""
        if already_8x:
            if tp_val > ceiling_dbtp:
                trim_db = (ceiling_dbtp - 0.05) - tp_val
                cand = cand.apply_gain_db(trim_db)
                return (
                    cand,
                    _lufs_after_trim(cand, current_lufs, trim_db),
                    float(ceiling_dbtp - 0.05),
                    True,
                    True,
                )
            return cand, current_lufs, float(tp_val), False, True
        if tp_val < ceiling_dbtp - tp8_guard_margin_db:
            return cand, current_lufs, tp_val, False, False
        tp8 = measure_true_peak_dbtp(cand, oversample=8, quality="VHQ")
        if tp8 > ceiling_dbtp:
            trim_db = (ceiling_dbtp - 0.05) - tp8
            cand = cand.apply_gain_db(trim_db)
            return (
                cand,
                _lufs_after_trim(cand, current_lufs, trim_db),
                float(ceiling_dbtp - 0.05),
                True,
                True,
            )
        return cand, current_lufs, float(tp8), False, True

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
    best_tp: float | None = None
    best_tp_is_8x = False
    best_g = g
    best_trimmed = False
    best_limiter_active = False

    use_fast_search_limiter = not use_maximizer

    for _ in range(max_iters):
        cand, measured, tp_meas, trimmed, tp_is_8x, lim_active = _apply(
            g,
            coarse_clipper=use_coarse_clipper,
            fast_limiter=use_fast_search_limiter,
        )
        if not np.isfinite(measured):
            break

        err = target_lufs - measured
        if abs(err) < best_err and (tp_meas is not None or best_tp is None):
            best_err = abs(err)
            best_buf = cand
            best_lufs = measured
            best_tp = tp_meas
            best_tp_is_8x = tp_is_8x
            best_g = g
            best_trimmed = trimmed
            best_limiter_active = lim_active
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
                        next_g = float(
                            np.clip(g + damped_step, min_gain_db, max_gain_db)
                        )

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
        raise DSPExecutionError(
            "master_bus failed to produce a finite loudness measurement for non-silent audio"
        )

    # Phase 2: when the inner loop searched with the coarse soft clipper or
    # fast (true_peak=False) limiter on an active limiter path, render the final
    # candidate through the full true_peak=True limiter and true-peak verification.
    # Gate Phase 2 limiter re-render on converged post-glue peak so mixes that
    # settled safely below the limiter threshold bypass the redundant pass.
    needs_refine = best_trimmed
    best_peak_dbfs = _peak_dbfs(best_buf.data)
    converged_below_limiter = (
        best_peak_dbfs <= limiter_ceiling - _low_peak_bypass_margin_db
    )
    needs_final_pass = use_coarse_clipper or (
        use_fast_search_limiter and best_limiter_active and not converged_below_limiter
    )
    if needs_final_pass:
        best_buf, best_lufs, best_tp, best_trimmed, best_tp_is_8x, _ = _apply(
            best_g, verify_tp=True, coarse_clipper=False, fast_limiter=False
        )
        if not np.isfinite(best_lufs) or best_tp is None:
            raise DSPExecutionError(
                "master_bus failed to produce a finite loudness measurement for non-silent audio"
            )
        best_err = abs(target_lufs - best_lufs)
        needs_refine = best_err > tolerance_lufs
    elif best_tp is None:
        direct_8x = (
            require_8x_true_peak
            or best_limiter_active
            or best_peak_dbfs >= ceiling_dbtp - tp8_guard_margin_db
        )
        if direct_8x:
            best_tp = measure_true_peak_dbtp(best_buf, oversample=8, quality="VHQ")
            best_tp_is_8x = True
        else:
            best_tp = measure_true_peak_dbtp(best_buf, oversample=4, quality="VHQ")
            best_tp_is_8x = False
        if best_tp > ceiling_dbtp:
            trim_db = (ceiling_dbtp - 0.05) - best_tp
            best_buf = best_buf.apply_gain_db(trim_db)
            best_tp = ceiling_dbtp - 0.05
            best_lufs = _lufs_after_trim(best_buf, best_lufs, trim_db)
            best_err = abs(target_lufs - best_lufs)
            needs_refine = best_err > tolerance_lufs

    # Conditional 8x VHQ safety guard (skipped if already measured at 8x VHQ).
    best_buf, best_lufs, final_tp, trimmed_tp8, final_tp_is_8x = _apply_tp8_guard(
        best_buf, best_tp, best_lufs, already_8x=best_tp_is_8x
    )
    if trimmed_tp8:
        best_err = abs(target_lufs - best_lufs)
        needs_refine = best_err > tolerance_lufs

    # Allow up to 2 bounded post-trim compensation passes if a true-peak trim,
    # fast-to-true-peak limiter switch, or coarse-to-final clipper switch moved
    # integrated loudness outside tolerance.
    if needs_refine and best_err > tolerance_lufs:
        # Fast analytical linear gain shortcut: when attenuating (rem_err < 0) or
        # boosting within remaining true-peak headroom, linear gain shifts both LUFS
        # and true peak analytically with zero extra limiter passes or 8x TP scans.
        rem_err_init = target_lufs - best_lufs
        if (rem_err_init < 0.0) or (
            rem_err_init > 0.0 and final_tp + rem_err_init <= ceiling_dbtp - 0.01
        ):
            best_buf = best_buf.apply_gain_db(rem_err_init)
            best_lufs = _lufs_after_trim(best_buf, best_lufs, rem_err_init)
            final_tp = float(final_tp + rem_err_init)
            best_err = abs(target_lufs - best_lufs)
            needs_refine = best_err > tolerance_lufs

    if needs_refine and best_err > tolerance_lufs:
        cur_g = best_g
        cur_lufs = best_lufs
        for _ in range(2):
            rem_err = target_lufs - cur_lufs
            eff_slope = (
                last_slope if (last_slope is not None and last_slope > 0.1) else 0.7
            )
            refine_step = float(np.clip(rem_err / eff_slope, -6.0, 6.0))
            refine_g = float(np.clip(cur_g + refine_step, min_gain_db, max_gain_db))
            if abs(refine_g - cur_g) < min_bracket_width_db:
                break
            r_cand, r_lufs, r_tp, _, r_is_8x, _ = _apply(
                refine_g, verify_tp=True, coarse_clipper=False, fast_limiter=False
            )
            if not np.isfinite(r_lufs) or r_tp is None:
                break
            if not r_is_8x:
                r_cand, r_lufs, r_final_tp, _, r_tp_is_8x = _apply_tp8_guard(
                    r_cand, r_tp, r_lufs, already_8x=False
                )
            else:
                r_final_tp = r_tp
                r_tp_is_8x = True
            r_err = abs(target_lufs - r_lufs)
            if abs(refine_g - cur_g) > 1e-6:
                new_slope = (r_lufs - cur_lufs) / (refine_g - cur_g)
                if new_slope > 0.1:
                    last_slope = new_slope
            cur_g = refine_g
            cur_lufs = r_lufs
            improved = r_err < best_err
            if improved:
                best_buf = r_cand
                best_lufs = r_lufs
                best_err = r_err
                best_g = refine_g
                final_tp = r_final_tp
                final_tp_is_8x = r_tp_is_8x
            if best_err <= tolerance_lufs or not improved:
                break

    if best_err > tolerance_lufs:
        msg = (
            f"master_bus could not reach target {target_lufs} LUFS within {tolerance_lufs} LU "
            f"(best err {best_err:.2f} LU) under ceiling {ceiling_dbtp} dBTP; "
            "returning closest achievable result"
        )
        logger.debug("%s", msg)
        if warn_on_tolerance_miss:
            warnings.warn(msg, UserWarning, stacklevel=warning_stacklevel)
    if require_8x_true_peak and not final_tp_is_8x:
        final_tp = measure_true_peak_dbtp(best_buf, oversample=8, quality="VHQ")
    if metrics_out is not None:
        metrics_out["lufs"] = float(best_lufs)
        metrics_out["true_peak_dbtp"] = float(final_tp)
    return best_buf, float(final_tp)


def master_bus(
    buf: AudioBuffer,
    *,
    target_lufs: Annotated[
        float,
        Param(
            min=-40.0, max=0.0, unit="LUFS", description="Target integrated loudness"
        ),
    ] = -10.5,
    ceiling_dbtp: Annotated[
        float,
        Param(min=-12.0, max=0.0, unit="dBTP", description="Maximum true-peak ceiling"),
    ] = -1.0,
    tolerance_lufs: Annotated[
        float,
        Param(min=0.01, unit="LU", description="Acceptable LUFS solver tolerance"),
    ] = 0.15,
    max_iters: Annotated[
        int,
        Param(min=1, unit="iters", description="Maximum loudness solver iterations"),
    ] = 16,
    look: str | MasterLook | FXChain | None = None,
    master_chain: FXChain | None = None,
    warn_on_tolerance_miss: bool = False,
    limiter_backend: Literal["brickwall", "maximizer"] = "brickwall",
    maximizer_character: Literal["transparent", "punchy", "modern"] = "transparent",
    delivery_preset: str | DeliveryPreset | None = None,
) -> AudioBuffer:
    """Master `buf` to `target_lufs` (±tolerance) while strictly enforcing `<= ceiling_dbtp`.

    Uses a modular pre-limiter ``FXChain`` (either user-supplied via ``master_chain``
    / ``look=FXChain`` or built via :func:`build_master_chain`), followed by
    ``pedalboard.BrickwallLimiter(true_peak=True)`` (or optional ``limiter_backend='maximizer'``)
    inside a bracketed monotone solver (ADR 0003) verified with 4x/8x ``soxr``
    oversampled true-peak measurement.
    """
    eff_target_lufs = target_lufs
    eff_ceiling_dbtp = ceiling_dbtp
    eff_tolerance_lufs = tolerance_lufs
    if delivery_preset is not None:
        dp = resolve_delivery_preset(delivery_preset)
        if target_lufs == -10.5:
            eff_target_lufs = dp.target_lufs
        if ceiling_dbtp == -1.0:
            eff_ceiling_dbtp = dp.ceiling_dbtp
        if tolerance_lufs == 0.15:
            eff_tolerance_lufs = dp.tolerance_lufs
    mastered, _ = _master_bus_with_true_peak(
        buf,
        target_lufs=eff_target_lufs,
        ceiling_dbtp=eff_ceiling_dbtp,
        tolerance_lufs=eff_tolerance_lufs,
        max_iters=max_iters,
        look=look,
        master_chain=master_chain,
        warn_on_tolerance_miss=warn_on_tolerance_miss,
        warning_stacklevel=3,
        limiter_backend=limiter_backend,
        maximizer_character=maximizer_character,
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
    limiter_backend: Literal["brickwall", "maximizer"] = "brickwall"
    maximizer_character: Literal["transparent", "punchy", "modern"] = "transparent"
    delivery_preset: str | DeliveryPreset | None = None
    gain_match: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.gain_match, bool):
            from vibewhl.core.errors import TypeValidationError

            raise TypeValidationError(
                f"gain_match must be a bool, got {type(self.gain_match).__name__}.",
                parameter="gain_match",
                expected_type="bool",
                actual_type=type(self.gain_match).__name__,
            )

    def _effective_targets(self) -> tuple[float, float, float]:
        t_lufs = float(self.target_lufs)
        c_dbtp = float(self.ceiling_dbtp)
        tol = float(self.tolerance_lufs)
        if self.delivery_preset is not None:
            dp = resolve_delivery_preset(self.delivery_preset)
            if abs(t_lufs - (-10.5)) < 1e-9:
                t_lufs = dp.target_lufs
            if abs(c_dbtp - (-1.0)) < 1e-9:
                c_dbtp = dp.ceiling_dbtp
            if abs(tol - 0.15) < 1e-9:
                tol = dp.tolerance_lufs
        return t_lufs, c_dbtp, tol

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
        lufs_measure_samples: int | None = None,
        gain_match: bool | None = None,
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

        eff_target_lufs, eff_ceiling_dbtp, eff_tolerance_lufs = (
            self._effective_targets()
        )
        master_true_peak: float | None = None
        use_default_master = master_bus_fn is None or master_bus_fn is master_bus
        if self.bypass_mastering:
            work = buf
        elif use_default_master:
            work, master_true_peak = _master_bus_with_true_peak(
                buf,
                target_lufs=eff_target_lufs,
                ceiling_dbtp=eff_ceiling_dbtp,
                tolerance_lufs=eff_tolerance_lufs,
                max_iters=self.max_iters,
                look=resolved_look,
                master_chain=effective_master_chain,
                warning_stacklevel=warning_stacklevel,
                lufs_measure_samples=lufs_measure_samples,
                limiter_backend=self.limiter_backend,
                maximizer_character=self.maximizer_character,
                require_8x_true_peak=True,
            )
        elif effective_master_chain is not None:
            assert master_bus_fn is not None
            work = master_bus_fn(
                buf,
                target_lufs=eff_target_lufs,
                ceiling_dbtp=eff_ceiling_dbtp,
                look=resolved_look,
                master_chain=effective_master_chain,
            )
        else:
            assert master_bus_fn is not None
            work = master_bus_fn(
                buf,
                target_lufs=eff_target_lufs,
                ceiling_dbtp=eff_ceiling_dbtp,
                look=resolved_look,
            )

        post_modified = False
        if width_curve is not None:
            work = apply_width_curve(
                work, width_curve, mono_below_hz=self.mono_below_hz
            )
            post_modified = True
        elif abs(float(self.master_width) - 1.0) > 1e-6:
            work = work.apply_width(self.master_width, mono_below_hz=self.mono_below_hz)
            post_modified = True

        if gain_db_curve is not None:
            work = apply_gain_db_curve(work, gain_db_curve)
            post_modified = True
        elif abs(float(self.master_gain_db)) > 1e-12:
            work = work.apply_gain_db(self.master_gain_db)
            post_modified = True

        if self.post_master_fx is not None:
            raw_lat = getattr(self.post_master_fx, "latency_samples", 0)
            if callable(raw_lat):
                raw_lat = raw_lat()
            post_lat = max(0, int(raw_lat or 0))
            if post_lat > 0:
                padded_len = total + post_lat
                work_in = work.pad_or_trim(padded_len)
                processed = self.post_master_fx.process(
                    work_in,
                    param_curves=post_fx_curves,
                    timeline=timeline,
                ).pad_or_trim(padded_len)
                trimmed = np.zeros((2, total), dtype=np.float32)
                if post_lat < processed.num_samples:
                    n_copy = min(processed.num_samples - post_lat, total)
                    if n_copy > 0:
                        trimmed[:, :n_copy] = processed.data[
                            :, post_lat : post_lat + n_copy
                        ]
                work = AudioBuffer._from_trusted(trimmed)
            else:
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
                    post_lufs_buf = (
                        AudioBuffer._from_trusted(work.data[:, :lufs_measure_samples])
                        if (
                            lufs_measure_samples is not None
                            and 0 < lufs_measure_samples < work.num_samples
                        )
                        else work
                    )
                    post_lufs = _measure_integrated_lufs(post_lufs_buf)
                    needs_relimit = post_peak > eff_ceiling_dbtp or (
                        np.isfinite(post_lufs)
                        and abs(post_lufs - eff_target_lufs) > eff_tolerance_lufs
                    )
                    if needs_relimit:
                        if use_default_master:
                            work, relim_tp = _master_bus_with_true_peak(
                                work,
                                target_lufs=eff_target_lufs,
                                ceiling_dbtp=eff_ceiling_dbtp,
                                tolerance_lufs=eff_tolerance_lufs,
                                max_iters=self.max_iters,
                                look=None,
                                master_chain=FXChain(),
                                warning_stacklevel=warning_stacklevel,
                                lufs_measure_samples=lufs_measure_samples,
                                limiter_backend=self.limiter_backend,
                                maximizer_character=self.maximizer_character,
                                require_8x_true_peak=True,
                            )
                            tail_changed = work.num_samples != total
                            work = work.pad_or_trim(total)
                            if tail_start < total:
                                trimmed_tail = work.data.copy()
                                trimmed_tail[:, tail_start:] = 0.0
                                work = AudioBuffer._from_trusted(trimmed_tail)
                                tail_changed = True
                            if tail_changed or relim_tp is None:
                                master_true_peak = float(
                                    measure_true_peak_dbtp(
                                        work, oversample=8, quality="VHQ"
                                    )
                                )
                            else:
                                master_true_peak = float(relim_tp)
                        else:
                            assert master_bus_fn is not None
                            work = master_bus_fn(
                                work,
                                target_lufs=eff_target_lufs,
                                ceiling_dbtp=eff_ceiling_dbtp,
                                look=None,
                            ).pad_or_trim(total)
                            if tail_start < total:
                                trimmed_tail = work.data.copy()
                                trimmed_tail[:, tail_start:] = 0.0
                                work = AudioBuffer._from_trusted(trimmed_tail)
                            master_true_peak = float(
                                measure_true_peak_dbtp(
                                    work, oversample=8, quality="VHQ"
                                )
                            )
                    else:
                        master_true_peak = float(post_peak)
        elif (
            not self.bypass_mastering
            and not use_default_master
            and np.any(work.data != 0.0)
        ):
            master_true_peak = float(
                measure_true_peak_dbtp(work, oversample=8, quality="VHQ")
            )

        if gain_match is not None and not isinstance(gain_match, bool):
            from vibewhl.core.errors import TypeValidationError

            raise TypeValidationError(
                f"gain_match must be a bool or None, got {type(gain_match).__name__}.",
                parameter="gain_match",
                expected_type="bool | None",
                actual_type=type(gain_match).__name__,
            )
        if not isinstance(self.gain_match, bool):
            from vibewhl.core.errors import TypeValidationError

            raise TypeValidationError(
                f"gain_match must be a bool, got {type(self.gain_match).__name__}.",
                parameter="gain_match",
                expected_type="bool",
                actual_type=type(self.gain_match).__name__,
            )
        eff_gain_match = self.gain_match if gain_match is None else gain_match
        if eff_gain_match:
            from vibewhl.fx._gain_match import apply_gain_match

            work = apply_gain_match(buf, work)
            if master_true_peak is not None and np.any(work.data != 0.0):
                master_true_peak = float(
                    measure_true_peak_dbtp(work, oversample=8, quality="VHQ")
                )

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
        lufs_measure_samples: int | None = None,
        gain_match: bool | None = None,
    ) -> AudioBuffer:
        """Run the full mastering pipeline and return the mastered :class:`AudioBuffer`."""
        mastered, _ = self.process_with_true_peak(
            buf,
            width_curve=width_curve,
            gain_db_curve=gain_db_curve,
            post_fx_curves=post_fx_curves,
            timeline=timeline,
            master_bus_fn=master_bus_fn,
            lufs_measure_samples=lufs_measure_samples,
            gain_match=gain_match,
        )
        return mastered


@dataclass
class AlbumMasterResult:
    """Result returned by :func:`master_album` with mastered tracks, loudness stats, and ReplayGain metadata."""

    tracks: list[AudioBuffer]
    track_lufs: list[float]
    track_true_peaks_dbtp: list[float]
    album_lufs: float
    album_true_peak_dbtp: float
    replaygain_album_gain: str
    replaygain_album_peak: str
    replaygain_track_gains: list[str]
    replaygain_track_peaks: list[str]
    applied_gain_db: list[float]


def _format_rg_gain(lufs: float) -> str:
    if not np.isfinite(lufs):
        return "+0.00 dB"
    return f"{(-18.0 - float(lufs)):+.2f} dB"


def _format_rg_peak(buf: AudioBuffer) -> str:
    peak = float(np.max(np.abs(buf.data))) if buf.num_samples > 0 else 0.0
    return f"{peak:.6f}"


def master_album(
    tracks: Sequence[AudioBuffer],
    *,
    target_lufs: float = -14.0,
    ceiling_dbtp: float = -1.0,
    preserve_relative_loudness: bool = True,
    max_relative_spread_db: float | None = None,
    look: MasterLook | str | FXChain | None = None,
    delivery_preset: DeliveryPreset | str | None = None,
    tolerance_lufs: float = 0.5,
    max_workers: int | None = None,
) -> AlbumMasterResult:
    """Master a sequence of album tracks with optional relative-loudness preservation and ReplayGain metadata.

    When ``preserve_relative_loudness=True`` (the default), each track's loudness
    offset relative to the album's energy-weighted mean LUFS is preserved while
    anchoring the album average to ``target_lufs`` and enforcing ``ceiling_dbtp``
    via the ADR 0003 8x VHQ true-peak brickwall limiter.
    """
    import os
    from concurrent.futures import ThreadPoolExecutor

    from vibewhl.core._loudness import measure_integrated_lufs_sequence
    from vibewhl.core.faust_util import object_uses_dawdreamer

    if not tracks:
        raise ParameterValidationError(
            "master_album() requires at least one AudioBuffer track",
            parameter="tracks",
            value=0,
        )

    eff_target = float(target_lufs)
    eff_ceiling = float(ceiling_dbtp)
    eff_tol = float(tolerance_lufs)
    if delivery_preset is not None:
        preset = resolve_delivery_preset(delivery_preset)
        eff_target = float(preset.target_lufs)
        eff_ceiling = float(preset.ceiling_dbtp)
        eff_tol = float(preset.tolerance_lufs)

    if max_relative_spread_db is not None and float(max_relative_spread_db) < 0.0:
        raise ParameterValidationError(
            f"max_relative_spread_db must be >= 0, got {max_relative_spread_db}",
            parameter="max_relative_spread_db",
            value=max_relative_spread_db,
        )

    n_tracks = len(tracks)
    default_cap = min(os.cpu_count() or 1, 4)
    workers = (
        max(1, int(max_workers)) if max_workers is not None else max(1, default_cap)
    )
    eff_workers = min(workers, n_tracks)

    if eff_workers > 1 and n_tracks > 1:
        with ThreadPoolExecutor(max_workers=eff_workers) as pool:
            pre_lufs: list[float] = list(
                pool.map(lambda t: float(_measure_integrated_lufs(t)), tracks)
            )
    else:
        pre_lufs = [float(_measure_integrated_lufs(t)) for t in tracks]

    weighted_terms = [
        (float(t.num_samples), 10.0 ** (v / 10.0))
        for t, v in zip(tracks, pre_lufs, strict=True)
        if np.isfinite(v) and t.num_samples > 0
    ]
    if weighted_terms:
        # Duration-weighted energy mean LUFS across non-silent tracks
        total_w = sum(w for w, _ in weighted_terms)
        mean_energy = sum(w * e for w, e in weighted_terms) / max(total_w, 1.0)
        album_pre_lufs = float(10.0 * np.log10(max(mean_energy, 1e-12)))
    else:
        album_pre_lufs = eff_target

    def _master_one(
        item: tuple[AudioBuffer, float],
    ) -> tuple[AudioBuffer, float, float, float, str, str, float]:
        buf, raw_lufs = item
        if not np.isfinite(raw_lufs) or buf.num_samples == 0:
            lin_pk = (
                max(float(buf.data.max()), float(-buf.data.min()))
                if buf.num_samples > 0
                else 0.0
            )
            return (
                buf,
                float("-inf"),
                float("-inf"),
                0.0,
                "+0.00 dB",
                f"{lin_pk:.6f}",
                lin_pk,
            )

        if preserve_relative_loudness:
            offset_db = float(raw_lufs - album_pre_lufs)
            if max_relative_spread_db is not None:
                spread = float(max_relative_spread_db)
                offset_db = float(np.clip(offset_db, -spread, spread))
            track_target = eff_target + offset_db
        else:
            track_target = eff_target

        metrics: dict[str, float] = {}
        m_buf, m_tp_opt = _master_bus_with_true_peak(
            buf,
            target_lufs=track_target,
            ceiling_dbtp=eff_ceiling,
            tolerance_lufs=eff_tol,
            look=look,
            require_8x_true_peak=True,
            metrics_out=metrics,
        )
        m_lufs = (
            float(metrics["lufs"])
            if "lufs" in metrics
            else float(_measure_integrated_lufs(m_buf))
        )
        m_tp = (
            float(m_tp_opt)
            if m_tp_opt is not None
            else float(measure_true_peak_dbtp(m_buf, oversample=8, quality="VHQ"))
        )
        lin_pk = (
            max(float(m_buf.data.max()), float(-m_buf.data.min()))
            if m_buf.num_samples > 0
            else 0.0
        )
        return (
            m_buf,
            m_lufs,
            m_tp,
            float(m_lufs - raw_lufs) if np.isfinite(m_lufs) else 0.0,
            _format_rg_gain(m_lufs),
            f"{lin_pk:.6f}",
            lin_pk,
        )

    can_parallel_master = (
        eff_workers > 1
        and n_tracks > 1
        and not (look is not None and object_uses_dawdreamer(look))
    )
    items = list(zip(tracks, pre_lufs, strict=True))
    if can_parallel_master:
        with ThreadPoolExecutor(max_workers=eff_workers) as pool:
            results = list(pool.map(_master_one, items))
    else:
        results = [_master_one(it) for it in items]

    mastered_tracks = [r[0] for r in results]
    post_lufs = [r[1] for r in results]
    post_peaks_dbtp = [r[2] for r in results]
    applied_gains = [r[3] for r in results]
    rg_track_gains = [r[4] for r in results]
    rg_track_peaks = [r[5] for r in results]
    track_lin_peaks = [r[6] for r in results]

    non_empty = [t.data for t in mastered_tracks if t.num_samples > 0]
    if non_empty:
        sr = int(mastered_tracks[0].sample_rate)
        album_lufs = float(measure_integrated_lufs_sequence(non_empty, sample_rate=sr))
        album_lin_peak = max(track_lin_peaks) if track_lin_peaks else 0.0
    else:
        album_lufs = float("-inf")
        album_lin_peak = 0.0

    finite_tps = [tp for tp in post_peaks_dbtp if np.isfinite(tp)]
    album_tp = max(finite_tps) if finite_tps else float("-inf")

    return AlbumMasterResult(
        tracks=mastered_tracks,
        track_lufs=post_lufs,
        track_true_peaks_dbtp=post_peaks_dbtp,
        album_lufs=album_lufs,
        album_true_peak_dbtp=album_tp,
        replaygain_album_gain=_format_rg_gain(album_lufs),
        replaygain_album_peak=f"{album_lin_peak:.6f}",
        replaygain_track_gains=rg_track_gains,
        replaygain_track_peaks=rg_track_peaks,
        applied_gain_db=applied_gains,
    )
