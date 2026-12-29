"""True stereo convolution reverb with sculpted cinema/studio impulse responses."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Annotated

import numpy as np

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.dsp import (
    MAX_AUTO_TAIL_SEC,
    TAIL_FADE_MS,
    apply_tail_fade_out,
    estimate_delay_tail_sec,
    oversampled_process,
    resolve_tail_samples,
    safe_lfilter,
    safe_sosfilt,
    safe_sosfiltfilt,
    validate_oversample,
    validate_tail_sec,
)
from vibewhl.core.errors import ParameterValidationError, VibewhlDeprecationWarning
from vibewhl.core.params import Param
from vibewhl.fx.validation import (
    validate_drive_db,
    validate_finite,
    validate_hz,
    validate_range,
    validate_time,
)

# (rt60_sec, pre_delay_ms, er_level, damping_hz, seed)
REVERB_PRESETS: dict[str, tuple[float, float, float, float, int]] = {
    "tight_room": (0.55, 8.0, 0.55, 7200.0, 101),
    "studio_plate": (1.60, 18.0, 0.35, 8500.0, 202),
    "concert_hall": (2.60, 28.0, 0.45, 5800.0, 303),
    "cinema_cathedral": (4.20, 40.0, 0.40, 4800.0, 404),
    "shimmer": (5.00, 35.0, 0.25, 7000.0, 505),
    "supermassive": (8.00, 55.0, 0.30, 6500.0, 606),
}

SHIMMER_REVERB_PRESETS: frozenset[str] = frozenset(
    {"shimmer", "super", "supermassive", "super_massive", "massive"}
)


def validate_shimmer_reverb_preset(preset: str) -> str:
    """Validate and normalize a ``shimmer_reverb`` preset name."""
    key = str(preset).strip().lower()
    if key not in SHIMMER_REVERB_PRESETS:
        valid = ", ".join(sorted(SHIMMER_REVERB_PRESETS))
        raise ValueError(f"Unknown shimmer_reverb preset '{preset}'. Valid: {valid}")
    return key


def validate_convolution_reverb_params(
    *,
    preset: str = "concert_hall",
    rt60_sec: float | None = None,
    pre_delay_ms: float | None = None,
    hp_hz: float = 250.0,
    lp_hz: float = 7500.0,
    ir_path: str | Path | None = None,
    ir_name: str | None = None,
) -> None:
    """Eagerly validate convolution_reverb arguments without loading or convolving audio."""
    if rt60_sec is not None and float(rt60_sec) <= 0.0:
        raise ValueError(f"convolution_reverb rt60_sec must be > 0, got {rt60_sec!r}")
    if pre_delay_ms is not None and float(pre_delay_ms) < 0.0:
        raise ValueError(
            f"convolution_reverb pre_delay_ms must be >= 0, got {pre_delay_ms!r}"
        )
    if float(hp_hz) < 0.0:
        raise ValueError(f"convolution_reverb hp_hz must be >= 0, got {hp_hz!r}")
    if float(lp_hz) <= 0.0:
        raise ValueError(f"convolution_reverb lp_hz must be > 0, got {lp_hz!r}")

    if ir_path is not None:
        from vibewhl.core._hooks import get_asset_resolver_handlers

        resolve_asset, _, _ = get_asset_resolver_handlers()
        resolve_asset(
            ir_path,
            asset_type="ir",
            source_surface="convolution_reverb",
            must_exist=True,
        )
    elif ir_name is not None:
        from vibewhl.assets import IR_REGISTRY

        if ir_name not in IR_REGISTRY:
            valid = ", ".join(sorted(IR_REGISTRY))
            raise ValueError(f"Unknown IR name '{ir_name}'. Available: {valid}")
    else:
        if preset not in REVERB_PRESETS:
            valid = ", ".join(sorted(REVERB_PRESETS))
            raise ValueError(f"Unknown reverb preset '{preset}'. Available: {valid}")


@lru_cache(maxsize=16)
def _generate_ir_cached(
    preset: str = "concert_hall",
    *,
    rt60_sec: float | None = None,
    pre_delay_ms: float | None = None,
    damping_hz: float | None = None,
    true_stereo: bool = False,
) -> np.ndarray:
    """Synthesize a high-density, decorrelated stereo Impulse Response `(2, N)` @ 48 kHz.

    When ``true_stereo=True`` returns a 4-channel matrix ``(4, N)`` laid out as
    ``[L->L, L->R, R->L, R->R]`` for true-stereo convolution.  The default
    ``(2, N)`` result is preserved for backward compatibility.
    """
    from scipy.signal import butter

    if preset not in REVERB_PRESETS:
        valid = ", ".join(sorted(REVERB_PRESETS))
        raise ValueError(f"Unknown reverb preset '{preset}'. Available: {valid}")

    p_rt60, p_pre, er_lvl, p_damp, seed = REVERB_PRESETS[preset]
    rt60 = float(rt60_sec if rt60_sec is not None else p_rt60)
    pre_ms = float(pre_delay_ms if pre_delay_ms is not None else p_pre)
    damp = float(damping_hz if damping_hz is not None else p_damp)

    rng = np.random.default_rng(seed)
    pre_samps = max(0, round((pre_ms / 1000.0) * SAMPLE_RATE))
    tail_samps = max(SAMPLE_RATE // 4, round(min(rt60 * 1.15, 6.0) * SAMPLE_RATE))
    total = pre_samps + tail_samps

    ir = np.zeros((2, total), dtype=np.float32)

    # 1. Early reflections (decorrelated L/R room taps between 6ms and 55ms)
    er_times_ms = np.array([7.3, 12.1, 17.8, 23.4, 31.2, 39.7, 48.5], dtype=np.float64)
    for idx, t_ms in enumerate(er_times_ms):
        amp = er_lvl * (0.76**idx)
        for ch in range(2):
            jitter = float(rng.uniform(-1.6, 1.6))
            pos = pre_samps + max(1, round(((t_ms + jitter) / 1000.0) * SAMPLE_RATE))
            if pos < total:
                sign = 1.0 if rng.random() > 0.5 else -1.0
                ir[ch, pos] += float(sign * amp)

    # 2. Diffuse late tail with two-band frequency-dependent decay (highs decay faster)
    t = np.arange(tail_samps, dtype=np.float64) / SAMPLE_RATE
    # Smooth onset ramp (~25ms) so tail blooms naturally behind early reflections
    onset = np.clip(t / 0.025, 0.0, 1.0)
    decay_low = np.exp(-6.907755 * t / max(0.1, rt60)) * onset
    decay_high = np.exp(-6.907755 * t / max(0.08, rt60 * 0.42)) * onset

    sos_lp = butter(
        2, min(damp, SAMPLE_RATE * 0.45), btype="low", fs=SAMPLE_RATE, output="sos"
    )
    sos_hp = butter(
        2, min(damp, SAMPLE_RATE * 0.45), btype="high", fs=SAMPLE_RATE, output="sos"
    )

    # Blend a coherent hall core with decorrelated stereo diffusion for lush, phase-safe width
    common_noise = rng.standard_normal(tail_samps)
    for ch in range(2):
        side_noise = rng.standard_normal(tail_samps)
        noise = 0.55 * common_noise + 0.83 * side_noise
        low_band = safe_sosfilt(sos_lp, noise) * decay_low
        high_band = safe_sosfilt(sos_hp, noise) * decay_high * 0.55
        ir[ch, pre_samps:] += (low_band + high_band).astype(np.float32)

    # Normalize EACH channel to unit L2 energy (pooled normalization left a
    # ~0.13 dB inter-channel imbalance depending on the random draws).
    for ch in range(2):
        ch_norm = float(np.sqrt(np.sum(ir[ch].astype(np.float64) ** 2)))
        if ch_norm > 1e-9:
            ir[ch] = (ir[ch] / ch_norm).astype(np.float32)
    if not true_stereo:
        ir.flags.writeable = False
        return ir

    # True-stereo 4-channel matrix [L->L, L->R, R->L, R->R]: the same-tune
    # diagonal terms carry the direct room response; cross-feed terms add
    # decorrelated opposite-ear diffusion at a gentle level.
    rng_cross = np.random.default_rng(seed + 7919)
    tail_len = total - pre_samps
    t_tail = np.arange(tail_len, dtype=np.float64) / SAMPLE_RATE
    onset_tail = np.clip(t_tail / 0.030, 0.0, 1.0)
    decay_cross = np.exp(-6.907755 * t_tail / max(0.1, rt60 * 0.85)) * onset_tail
    cross = np.zeros((2, total), dtype=np.float32)
    for ch in range(2):
        nz = rng_cross.standard_normal(tail_len)
        nz = safe_sosfilt(sos_lp, nz) * decay_cross
        cross[ch, pre_samps:] = nz.astype(np.float32)
    cross_energy = float(np.sqrt(np.sum(cross.astype(np.float64) ** 2) / 2.0))
    if cross_energy > 1e-9:
        # Cross terms sit ~-6 dB relative to the already-normalized main diagonal (l2_norm == 1.0).
        cross = (cross * (0.5 / cross_energy)).astype(np.float32)
    matrix = np.vstack(
        [
            ir[0:1],
            cross[0:1],
            cross[1:2],
            ir[1:2],
        ]
    ).astype(np.float32)
    # Normalize overall matrix energy to keep wet gain comparable to 2ch IR.
    mat_norm = float(np.sqrt(np.sum(matrix.astype(np.float64) ** 2) / 2.0))
    if mat_norm > 1e-9:
        matrix = (matrix / mat_norm).astype(np.float32)
    matrix.flags.writeable = False
    return matrix


def generate_ir(
    preset: str = "concert_hall",
    *,
    rt60_sec: Annotated[
        float | None,
        Param(min=0.05, unit="s", description="Optional reverb decay time (RT60)"),
    ] = None,
    pre_delay_ms: Annotated[
        float | None,
        Param(min=0.0, unit="ms", description="Optional pre-delay before wet onset"),
    ] = None,
    damping_hz: Annotated[
        float | None,
        Param(
            min=20.0,
            max=21600.0,
            unit="Hz",
            description="Optional high-frequency damping cutoff",
        ),
    ] = None,
    true_stereo: bool = False,
) -> np.ndarray:
    """Return a writable copy of the cached generated impulse response."""
    return _generate_ir_cached(
        preset,
        rt60_sec=rt60_sec,
        pre_delay_ms=pre_delay_ms,
        damping_hz=damping_hz,
        true_stereo=true_stereo,
    ).copy()


def _ir_file_cache_key(ir_path: str | Path) -> tuple[str, int, int]:
    """Return a cache key ``(resolved_path, mtime_ns, size)`` for an IR file."""
    from vibewhl.core._hooks import get_asset_resolver_handlers

    resolve_asset, _, _ = get_asset_resolver_handlers()
    resolved = resolve_asset(
        ir_path,
        asset_type="ir",
        source_surface="convolution_reverb",
        must_exist=True,
    )
    assert resolved is not None
    st = resolved.stat()
    return (str(resolved), st.st_mtime_ns, st.st_size)


@lru_cache(maxsize=16)
def _load_ir_channels_cached(
    resolved_path: str, mtime_ns: int, size: int
) -> np.ndarray:
    """Load, resample, and normalize an IR file with bounded caching."""
    del mtime_ns, size
    import soundfile as sf
    from scipy.signal import resample_poly

    frames, sr = sf.read(resolved_path, dtype="float32", always_2d=True)
    arr = frames.T.astype(np.float32)  # (C, M)
    channels = arr.shape[0]
    if channels not in (2, 4):
        if channels == 1:
            arr = np.vstack([arr, arr])
        else:
            raise ValueError(
                f"Convolution IR must be mono, stereo, or 4-channel true stereo; got {channels} channels"
            )
    if int(sr) != SAMPLE_RATE:
        up = SAMPLE_RATE
        down = int(sr)
        from math import gcd

        g = gcd(up, down)
        arr = resample_poly(arr, up // g, down // g, axis=1).astype(np.float32)
    if arr.shape[0] == 4:
        # True-stereo 4-channel matrix [LL, LR, RL, RR]: use pooled matrix norm
        # (matching _generate_ir_cached) so cross-feed ratios and stereo imaging
        # stay intact while keeping wet gain calibrated to 2-channel IRs.
        mat_norm = float(np.sqrt(np.sum(arr.astype(np.float64) ** 2) / 2.0))
        if mat_norm > 1e-12:
            arr = (arr / mat_norm).astype(np.float32)
    else:
        # Normalize EACH channel to unit L2 energy (same convention as 2-channel
        # generated IRs) so wet levels stay predictable and balanced.
        for ch in range(arr.shape[0]):
            ch_norm = float(np.sqrt(np.sum(arr[ch].astype(np.float64) ** 2)))
            if ch_norm > 1e-12:
                arr[ch] = (arr[ch] / ch_norm).astype(np.float32)
    arr.flags.writeable = False
    return arr


def _load_ir_channels(ir_path: str | Path) -> np.ndarray:
    """Load a 2-channel or 4-channel convolution IR as float32 ``(C, M)`` at 48 kHz."""
    return _load_ir_channels_cached(*_ir_file_cache_key(ir_path))


def stereo_ir_to_true_stereo(
    ir: np.ndarray,
    *,
    crossfeed: float = 0.55,
    cross_delay_ms: float = 7.5,
) -> np.ndarray:
    """Promote a 2-channel stereo IR ``(2, M)`` to a 4-channel ``[LL, LR, RL, RR]`` matrix.

    Uses slightly asymmetric cross-channel reflection delays and preserves total
    IR energy so wet level matches the original 2-channel IR. If ``ir`` is
    already 4-channel, it is returned unchanged.
    """
    arr = np.asarray(ir, dtype=np.float32)
    if arr.ndim == 2 and arr.shape[0] == 4:
        return arr
    if arr.ndim != 2 or arr.shape[0] != 2:
        raise ValueError(
            f"stereo_ir_to_true_stereo expects shape (2, M) or (4, M), got {arr.shape}"
        )
    m = arr.shape[1]
    if m == 0:
        return np.zeros((4, 0), dtype=np.float32)
    cf = float(np.clip(crossfeed, 0.0, 1.0))
    d_lr = min(m - 1, max(1, round(cross_delay_ms * 1e-3 * SAMPLE_RATE)))
    d_rl = min(m - 1, max(1, round(cross_delay_ms * 1.17 * 1e-3 * SAMPLE_RATE)))
    ll = arr[0].copy()
    rr = arr[1].copy()
    lr = np.zeros(m, dtype=np.float32)
    rl = np.zeros(m, dtype=np.float32)
    if d_lr < m:
        lr[d_lr:] = cf * arr[1, : m - d_lr]
    if d_rl < m:
        rl[d_rl:] = cf * arr[0, : m - d_rl]
    matrix = np.vstack([ll, lr, rl, rr]).astype(np.float32)
    orig_energy = float(np.sum(arr.astype(np.float64) ** 2))
    mat_energy = float(np.sum(matrix.astype(np.float64) ** 2))
    if orig_energy > 1e-12 and mat_energy > 1e-12:
        matrix *= float(np.sqrt(orig_energy / mat_energy))
    return matrix


@lru_cache(maxsize=16)
def _ir_spectrum_cached(ir_cache_key: tuple[object, ...], n_fft: int) -> np.ndarray:
    """Compute and cache ``rfft(ir, n=n_fft, axis=1)`` for a generated or file IR."""
    from scipy.fft import rfft

    kind = ir_cache_key[0]
    if kind == "generated":
        _, preset, rt60_sec, pre_delay_ms, damping_hz, true_stereo = ir_cache_key
        ir = _generate_ir_cached(
            preset,
            rt60_sec=rt60_sec,
            pre_delay_ms=pre_delay_ms,
            damping_hz=damping_hz,
            true_stereo=true_stereo,
        )
    elif kind == "file":
        _, resolved_path, mtime_ns, size, promote_true_stereo = ir_cache_key
        ir = _load_ir_channels_cached(resolved_path, mtime_ns, size)
        if promote_true_stereo and ir.shape[0] == 2:
            ir = stereo_ir_to_true_stereo(ir)
    else:
        raise ValueError(f"Unknown IR spectrum cache key kind: {kind!r}")
    spec = rfft(ir, n=n_fft, axis=1)
    spec.flags.writeable = False
    return spec


_MAX_AUTO_TAIL_SEC: float = MAX_AUTO_TAIL_SEC
_TAIL_FADE_MS: float = TAIL_FADE_MS


def _validate_tail_sec(tail_sec: float | None) -> float | None:
    """Deprecated private shim; use :func:`vibewhl.core.dsp.validate_tail_sec`."""
    warnings.warn(
        "vibewhl.fx.reverb._validate_tail_sec is deprecated; "
        "import validate_tail_sec from vibewhl.core.dsp instead.",
        VibewhlDeprecationWarning,
        stacklevel=2,
    )
    return validate_tail_sec(tail_sec)


def _apply_tail_fade_out(arr: np.ndarray, fade_ms: float = _TAIL_FADE_MS) -> np.ndarray:
    """Deprecated private shim; use :func:`vibewhl.core.dsp.apply_tail_fade_out`."""
    warnings.warn(
        "vibewhl.fx.reverb._apply_tail_fade_out is deprecated; "
        "import apply_tail_fade_out from vibewhl.core.dsp instead.",
        VibewhlDeprecationWarning,
        stacklevel=2,
    )
    return apply_tail_fade_out(arr, fade_ms=fade_ms, sample_rate=SAMPLE_RATE)


def _estimate_delay_tail_sec(
    delay_seconds: float,
    feedback: float,
    *,
    max_sec: float = _MAX_AUTO_TAIL_SEC,
) -> float:
    """Deprecated private shim; use :func:`vibewhl.core.dsp.estimate_delay_tail_sec`."""
    warnings.warn(
        "vibewhl.fx.reverb._estimate_delay_tail_sec is deprecated; "
        "import estimate_delay_tail_sec from vibewhl.core.dsp instead.",
        VibewhlDeprecationWarning,
        stacklevel=2,
    )
    return estimate_delay_tail_sec(delay_seconds, feedback, max_sec=max_sec)


def _resolve_tail_samples(
    n: int,
    *,
    natural_tail_samples: int,
    preserve_tail: bool,
    tail_sec: float | None,
    is_iir: bool = False,
) -> tuple[int, bool]:
    """Deprecated private shim; use :func:`vibewhl.core.dsp.resolve_tail_samples`."""
    warnings.warn(
        "vibewhl.fx.reverb._resolve_tail_samples is deprecated; "
        "import resolve_tail_samples from vibewhl.core.dsp instead.",
        VibewhlDeprecationWarning,
        stacklevel=2,
    )
    return resolve_tail_samples(
        n,
        natural_tail_samples=natural_tail_samples,
        preserve_tail=preserve_tail,
        tail_sec=tail_sec,
        is_iir=is_iir,
        sample_rate=SAMPLE_RATE,
        max_tail_sec=_MAX_AUTO_TAIL_SEC,
    )


def _apply_ir(
    buf: AudioBuffer,
    ir: np.ndarray,
    *,
    hp_hz: float,
    lp_hz: float,
    ir_cache_key: tuple[object, ...] | None = None,
    preserve_tail: bool = False,
    tail_sec: float | None = None,
) -> np.ndarray:
    """Convolve ``buf`` with a 2-channel dual-mono or 4-channel true-stereo IR.

    By default (``preserve_tail=False`` and ``tail_sec=None``), the reverb tail
    is truncated at the input length ``n``.  Set ``preserve_tail=True`` to retain
    the full ``n + m - 1`` convolution tail, or ``tail_sec`` to extend output up
    to ``min(n + m - 1, n + round(tail_sec * SAMPLE_RATE))`` with a smooth
    cosine fade-out when truncated before ``n + m - 1``.
    """
    from scipy.fft import irfft, next_fast_len, rfft
    from scipy.signal import butter

    validated_tail = validate_tail_sec(tail_sec)
    n = buf.num_samples
    m = ir.shape[1]
    if n == 0 or m == 0:
        return np.zeros((2, n), dtype=np.float32)

    full_len = n + m - 1
    out_len, apply_fade = resolve_tail_samples(
        n,
        natural_tail_samples=max(0, m - 1),
        preserve_tail=preserve_tail,
        tail_sec=validated_tail,
        is_iir=False,
        sample_rate=SAMPLE_RATE,
        max_tail_sec=MAX_AUTO_TAIL_SEC,
    )

    n_fft = next_fast_len(full_len, real=True)
    x_spec = rfft(buf.data, n=n_fft, axis=1)
    if ir_cache_key is not None:
        h_spec = _ir_spectrum_cached(ir_cache_key, n_fft)
    else:
        h_spec = rfft(ir, n=n_fft, axis=1)

    if h_spec.ndim == 2 and h_spec.shape[0] == 4:
        # [LL, LR, RL, RR]: L input -> LL to L + LR to R; R input -> RL to L + RR to R.
        y_spec = np.empty(x_spec.shape, dtype=np.result_type(x_spec, h_spec))
        y_spec[0] = x_spec[0] * h_spec[0] + x_spec[1] * h_spec[2]
        y_spec[1] = x_spec[0] * h_spec[1] + x_spec[1] * h_spec[3]
    else:
        y_spec = x_spec * h_spec[:2]

    wet_arr = irfft(y_spec, n=n_fft, axis=1)[:, :out_len].astype(np.float32, copy=False)

    if hp_hz > 20.0:
        sos_hp = butter(
            2,
            min(hp_hz, SAMPLE_RATE * 0.45),
            btype="high",
            fs=SAMPLE_RATE,
            output="sos",
        )
        wet_arr = safe_sosfilt(sos_hp, wet_arr, axis=1).astype(np.float32)
    if lp_hz < SAMPLE_RATE * 0.45:
        sos_lp = butter(2, lp_hz, btype="low", fs=SAMPLE_RATE, output="sos")
        wet_arr = safe_sosfilt(sos_lp, wet_arr, axis=1).astype(np.float32)

    if apply_fade:
        wet_arr = apply_tail_fade_out(
            wet_arr, fade_ms=TAIL_FADE_MS, sample_rate=SAMPLE_RATE
        )
    return wet_arr


def _resolve_wet_dry_mix(
    mix: float | None,
    wet: float | None,
    dry: float | None,
    *,
    default_wet: float,
    default_dry: float,
    wet_name: str = "wet",
    dry_name: str = "dry",
    fn_name: str,
) -> tuple[float, float]:
    """Resolve canonical ``mix`` vs legacy ``wet``/``dry`` blend parameters."""
    if mix is not None:
        if wet is not None or dry is not None:
            raise ValueError(
                f"{fn_name}: cannot specify both 'mix' and legacy '{wet_name}'/'{dry_name}' parameters"
            )
        m = float(np.clip(mix, 0.0, 1.0))
        return m, 1.0 - m
    if wet is not None or dry is not None:
        warnings.warn(
            f"{fn_name}: '{wet_name}'/'{dry_name}' parameters are deprecated; use 'mix' instead.",
            VibewhlDeprecationWarning,
            stacklevel=3,
        )
    return (
        default_wet if wet is None else float(wet),
        default_dry if dry is None else float(dry),
    )


def _resolve_legacy_reverb_mix(
    mix: float | None,
    wet: float | None,
    dry: float | None,
    *,
    default_wet: float,
    default_dry: float,
) -> tuple[float | None, float]:
    """Convert optional legacy ``wet``/``dry`` into canonical ``(mix, output_scale)`` without mutating warning filters."""
    if wet is None and dry is None:
        return mix, 1.0
    eff_wet = default_wet if wet is None else float(wet)
    eff_dry = default_dry if dry is None else float(dry)
    if eff_wet >= 0.0 and eff_dry >= 0.0:
        total = eff_wet + eff_dry
        if total <= 1e-12:
            return 0.0, 0.0
        return eff_wet / total, total
    return float(np.clip(eff_wet, 0.0, 1.0)), 1.0


def _apply_legacy_reverb_scale(buf: AudioBuffer, scale: float) -> AudioBuffer:
    """Apply legacy wet+dry output scale when non-unit."""
    if abs(scale - 1.0) > 1e-6:
        return AudioBuffer(
            (buf.data * np.float32(scale)).astype(np.float32, copy=False)
        )
    return buf


def _build_shimmer_stage_fn(
    *,
    stage_name: str,
    fn: Callable[..., AudioBuffer],
    preset: str,
    wet: float | None,
    dry: float | None,
    mix: float | None,
    rt60_sec: float,
    shift_semitones: float,
    feedback: float,
    hp_hz: float,
    lp_hz: float,
    preserve_tail: bool,
    tail_sec: float | None,
) -> Callable[[AudioBuffer], AudioBuffer]:
    """Validate and build a thread-safe render stage for shimmer/supermassive reverb."""
    if mix is not None and (wet is not None or dry is not None):
        raise ParameterValidationError(
            f"FXChain.{stage_name}: cannot specify both 'mix' and legacy 'wet'/'dry' parameters"
        )
    if wet is not None or dry is not None:
        warnings.warn(
            f"FXChain.{stage_name}: 'wet'/'dry' parameters are deprecated; use 'mix' instead.",
            VibewhlDeprecationWarning,
            stacklevel=3,
        )
    validate_shimmer_reverb_preset(preset)
    validate_tail_sec(tail_sec)
    eff_mix, legacy_scale = _resolve_legacy_reverb_mix(
        mix, wet, dry, default_wet=0.35, default_dry=1.0
    )

    def _apply(b: AudioBuffer) -> AudioBuffer:
        return _apply_legacy_reverb_scale(
            fn(
                b,
                preset=preset,
                mix=eff_mix,
                rt60_sec=rt60_sec,
                shift_semitones=shift_semitones,
                feedback=feedback,
                hp_hz=hp_hz,
                lp_hz=lp_hz,
                preserve_tail=preserve_tail,
                tail_sec=tail_sec,
            ),
            legacy_scale,
        )

    return _apply


def convolve_reverb(
    buf: AudioBuffer,
    *,
    preset: str = "concert_hall",
    wet: Annotated[
        float | None,
        Param(
            min=0.0,
            unit="ratio",
            description="Wet reverb send level",
            deprecated=True,
        ),
    ] = None,
    dry: Annotated[
        float | None,
        Param(
            min=0.0,
            unit="ratio",
            description="Dry pass-through level",
            deprecated=True,
        ),
    ] = None,
    mix: Annotated[
        float | None,
        Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet mix blend"),
    ] = None,
    rt60_sec: Annotated[
        float | None,
        Param(min=0.05, unit="s", description="Optional reverb decay time (RT60)"),
    ] = None,
    pre_delay_ms: Annotated[
        float | None,
        Param(min=0.0, unit="ms", description="Optional pre-delay before wet onset"),
    ] = None,
    hp_hz: Annotated[
        float,
        Param(
            min=20.0,
            max=21600.0,
            unit="Hz",
            description="Wet-return high-pass frequency",
        ),
    ] = 250.0,
    lp_hz: Annotated[
        float,
        Param(
            min=20.0,
            max=21600.0,
            unit="Hz",
            description="Wet-return low-pass frequency",
        ),
    ] = 7500.0,
    ir_path: str | Path | None = None,
    ir_name: str | None = None,
    true_stereo: bool = True,
    preserve_tail: bool = False,
    tail_sec: float | None = None,
) -> AudioBuffer:
    """Apply true stereo convolution reverb with Abbey Road return filtering.

    2-channel IRs are convolved dual-mono (or seeded into a 4-channel
    true-stereo matrix when ``true_stereo`` is true and using a generated IR);
    4-channel IR WAVs are interpreted as ``[LL, LR, RL, RR]`` true-stereo and
    mixed with full cross-feed. Pass ``ir_name`` (e.g. ``'openair-york-minster'``)
    to fetch and convolve a curated on-demand OpenAIR measured space.

    By default output length matches ``buf.num_samples``. Pass
    ``preserve_tail=True`` to retain the full ``n + m - 1`` reverb tail with
    zero-padded dry audio, or ``tail_sec`` to extend output by up to
    ``tail_sec`` seconds with a smooth cosine fade-out when truncated.
    """
    hp_hz = validate_hz("hp_hz", hp_hz, allow_zero=True)
    lp_hz = validate_hz("lp_hz", lp_hz, allow_zero=False)
    if wet is not None:
        wet = validate_finite("wet", wet)
    if dry is not None:
        dry = validate_finite("dry", dry)
    if mix is not None:
        mix = validate_range("mix", mix, min_value=0.0, max_value=1.0)
    if rt60_sec is not None:
        rt60_sec = validate_time("rt60_sec", rt60_sec, allow_zero=False, unit="s")
    if pre_delay_ms is not None:
        pre_delay_ms = validate_time(
            "pre_delay_ms", pre_delay_ms, allow_zero=True, unit="ms"
        )
    wet_eff, dry_eff = _resolve_wet_dry_mix(
        mix, wet, dry, default_wet=0.28, default_dry=1.0, fn_name="convolve_reverb"
    )
    validate_tail_sec(tail_sec)
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    if wet_eff == 0.0 and dry_eff == 1.0 and not preserve_tail and tail_sec is None:
        return AudioBuffer(buf.data.copy())

    resolved_ir_path = ir_path
    if resolved_ir_path is None and ir_name is not None:
        from vibewhl.assets import ensure_ir

        resolved_ir_path = ensure_ir(ir_name)

    if resolved_ir_path is not None:
        file_key = _ir_file_cache_key(resolved_ir_path)
        ir = _load_ir_channels_cached(*file_key)
        promote_true_stereo = bool(
            ir_name is not None and true_stereo and ir.shape[0] == 2
        )
        ir_cache_key: tuple[object, ...] = ("file", *file_key, promote_true_stereo)
    else:
        # Generated IRs use the true-stereo matrix unless explicitly disabled.
        use_true_stereo = bool(true_stereo)
        ir = _generate_ir_cached(
            preset,
            rt60_sec=rt60_sec,
            pre_delay_ms=pre_delay_ms,
            true_stereo=use_true_stereo,
        )
        ir_cache_key = (
            "generated",
            preset,
            rt60_sec,
            pre_delay_ms,
            None,
            use_true_stereo,
        )

    wet_arr = _apply_ir(
        buf,
        ir,
        hp_hz=hp_hz,
        lp_hz=lp_hz,
        ir_cache_key=ir_cache_key,
        preserve_tail=preserve_tail,
        tail_sec=tail_sec,
    )
    out_len = wet_arr.shape[1]
    if out_len > buf.num_samples:
        dry_arr = np.zeros((2, out_len), dtype=np.float32)
        dry_arr[:, : buf.num_samples] = buf.data
    else:
        dry_arr = buf.data
    out = dry_eff * dry_arr + wet_eff * wet_arr
    return AudioBuffer(out.astype(np.float32))


_FAUST_SHIMMER_DSP = """
declare name "shimmer_reverb";
import("stdfaust.lib");

t60      = hslider("t60", 4.0, 0.5, 30.0, 0.1);
shift    = hslider("shift", 12.0, -24.0, 24.0, 0.1);
fb       = hslider("feedback", 0.55, 0.0, 0.80, 0.01);
hp_hz    = hslider("hp_hz", 180.0, 20.0, 2000.0, 1.0);
lp_hz    = hslider("lp_hz", 8500.0, 500.0, 20000.0, 10.0);
size     = hslider("size", 1.4, 0.5, 5.0, 0.05);

fb_mono  = + : *(0.5) : ef.transpose(1024, 256, shift) : fi.highpass(1, hp_hz) : fi.lowpass(1, lp_hz) : *(fb) : ma.tanh <: (_, _);
rev      = re.zita_rev1_stereo(20.0, 300.0, 6000.0, t60, t60 * 0.72, ma.SR);
band     = fi.highpass(2, hp_hz) : fi.lowpass(2, lp_hz);

process  = (((+, +) : rev) ~ fb_mono) : (band, band);
"""

_FAUST_SUPERMASSIVE_DSP = """
declare name "supermassive_reverb";
import("stdfaust.lib");

dt       = hslider("dt", 0.45, 0.05, 2.0, 0.01);
damp     = hslider("damp", 0.25, 0.0, 0.95, 0.01);
size     = hslider("size", 2.2, 0.5, 5.0, 0.05);
diff     = hslider("diff", 0.85, 0.0, 0.99, 0.01);
fb       = hslider("feedback", 0.65, 0.0, 0.85, 0.01);
shift    = hslider("shift", 12.0, -24.0, 24.0, 0.1);
hp_hz    = hslider("hp_hz", 180.0, 20.0, 2000.0, 1.0);
lp_hz    = hslider("lp_hz", 8500.0, 500.0, 20000.0, 10.0);

fb_mono  = + : *(0.5) : ef.transpose(1024, 256, shift) : fi.highpass(1, hp_hz) : fi.lowpass(1, lp_hz) : *(fb * 0.65) : ma.tanh <: (_, _);
rev      = re.greyhole(dt, damp, size, diff, fb, 0.35, 1.6);
band     = fi.highpass(2, hp_hz) : fi.lowpass(2, lp_hz);

process  = (((+, +) : rev) ~ fb_mono) : (band, band);
"""


def _run_faust_shimmer_reverb(
    buf: AudioBuffer,
    *,
    supermassive: bool,
    rt60_sec: float,
    shift_semitones: float,
    feedback: float,
    hp_hz: float,
    lp_hz: float,
) -> np.ndarray:
    """Render Faust ``re.jpverb``/``re.greyhole`` + ``ef.transpose`` pitch-shifted feedback wet signal."""
    from vibewhl.core.faust_util import acquire_faust_engine

    proc_name = "supermassive_reverb" if supermassive else "shimmer_reverb"
    dsp_code = _FAUST_SUPERMASSIVE_DSP if supermassive else _FAUST_SHIMMER_DSP

    hp = float(np.clip(hp_hz, 20.0, 2000.0))
    lp = float(np.clip(lp_hz, max(hp + 100.0, 500.0), 20000.0))
    shift = float(np.clip(shift_semitones, -24.0, 24.0))
    if supermassive:
        fb_val = float(np.clip(feedback, 0.0, 0.85))
        dt_val = float(np.clip(0.25 + 0.03 * float(rt60_sec), 0.1, 1.8))
        size_val = float(np.clip(1.4 + 0.12 * float(rt60_sec), 1.0, 4.5))
        params = {
            "dt": dt_val,
            "damp": 0.22,
            "size": size_val,
            "diff": 0.88,
            "feedback": fb_val,
            "shift": shift,
            "hp_hz": hp,
            "lp_hz": lp,
        }
    else:
        fb_val = float(np.clip(feedback, 0.0, 0.78))
        t60_val = float(np.clip(rt60_sec, 0.5, 30.0))
        params = {
            "t60": t60_val,
            "shift": shift,
            "feedback": fb_val,
            "hp_hz": hp,
            "lp_hz": lp,
            "size": float(np.clip(1.0 + 0.1 * t60_val, 0.8, 3.5)),
        }

    with acquire_faust_engine(
        dsp_code,
        sample_rate=SAMPLE_RATE,
        block_size=4096,
        num_voices=0,
        playback_names=("in",),
        processor_name=proc_name,
    ) as pooled:
        engine = pooled.engine
        fx = pooled.processor
        playback = pooled.set_playback_data("in", buf.data)

        for desc in pooled.params_desc:
            name = desc["name"]
            for key, val in params.items():
                if name.endswith(f"/{key}"):
                    fx.set_parameter(name, val)

        engine.load_graph([(playback, []), (fx, ["in"])])
        engine.render(buf.duration_seconds)
        out = engine.get_audio().astype(np.float32)
    return AudioBuffer(out).pad_or_trim(buf.num_samples).data


def shimmer_reverb(
    buf: AudioBuffer,
    *,
    preset: str = "shimmer",
    wet: Annotated[
        float | None,
        Param(
            min=0.0,
            unit="ratio",
            description="Wet shimmer reverb level",
            deprecated=True,
        ),
    ] = None,
    dry: Annotated[
        float | None,
        Param(
            min=0.0,
            unit="ratio",
            description="Dry pass-through level",
            deprecated=True,
        ),
    ] = None,
    mix: Annotated[
        float | None,
        Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet mix blend"),
    ] = None,
    rt60_sec: Annotated[
        float,
        Param(min=0.5, max=30.0, unit="s", description="Reverb decay time (RT60)"),
    ] = 4.0,
    shift_semitones: Annotated[
        float,
        Param(
            min=-24.0,
            max=24.0,
            unit="semitones",
            description="Feedback pitch shift interval",
        ),
    ] = 12.0,
    feedback: Annotated[
        float,
        Param(min=0.0, max=0.78, unit="ratio", description="Shimmer feedback amount"),
    ] = 0.55,
    hp_hz: Annotated[
        float,
        Param(
            min=20.0, max=2000.0, unit="Hz", description="Wet high-pass filter cutoff"
        ),
    ] = 180.0,
    lp_hz: Annotated[
        float,
        Param(
            min=500.0, max=20000.0, unit="Hz", description="Wet low-pass filter cutoff"
        ),
    ] = 8500.0,
    preserve_tail: bool = False,
    tail_sec: Annotated[
        float | None,
        Param(
            min=0.0, max=30.0, unit="s", description="Optional explicit tail duration"
        ),
    ] = None,
) -> AudioBuffer:
    """Faust-backed shimmer / supermassive lush reverb with pitch-shifted feedback.

    Uses ``stdfaust.lib`` ``re.jpverb`` (``preset='shimmer'``) or ``re.greyhole``
    (``preset='supermassive'``) coupled with ``ef.transpose`` inside a band-limited,
    soft-saturated feedback loop.
    """
    key = validate_shimmer_reverb_preset(preset)
    validate_tail_sec(tail_sec)
    wet_eff, dry_eff = _resolve_wet_dry_mix(
        mix, wet, dry, default_wet=0.35, default_dry=1.0, fn_name="shimmer_reverb"
    )
    rt60_eff = float(rt60_sec)
    if rt60_eff < 0.5:
        warnings.warn(
            f"shimmer_reverb rt60_sec={rt60_eff} is below the 0.5s Faust floor; clamping to 0.5s.",
            UserWarning,
            stacklevel=2,
        )
        rt60_eff = 0.5
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    natural_tail_sec = min(
        MAX_AUTO_TAIL_SEC, rt60_eff * (1.0 + 0.5 * float(np.clip(feedback, 0.0, 0.85)))
    )
    out_len, apply_fade = resolve_tail_samples(
        buf.num_samples,
        natural_tail_samples=round(natural_tail_sec * SAMPLE_RATE),
        preserve_tail=preserve_tail,
        tail_sec=tail_sec,
        is_iir=True,
        sample_rate=SAMPLE_RATE,
        max_tail_sec=MAX_AUTO_TAIL_SEC,
    )
    if wet_eff == 0.0 and dry_eff == 1.0 and out_len == buf.num_samples:
        return AudioBuffer(buf.data.copy())
    if float(np.max(np.abs(buf.data))) == 0.0:
        return AudioBuffer.silence(out_len)
    is_super = key in ("super", "supermassive", "super_massive", "massive")
    shift_eff = float(shift_semitones)

    work_buf = buf.pad_or_trim(out_len) if out_len > buf.num_samples else buf
    wet_arr = _run_faust_shimmer_reverb(
        work_buf,
        supermassive=is_super,
        rt60_sec=rt60_eff,
        shift_semitones=shift_eff,
        feedback=float(feedback),
        hp_hz=float(hp_hz),
        lp_hz=float(lp_hz),
    )
    if not np.all(np.isfinite(wet_arr)):
        wet_arr = np.nan_to_num(wet_arr, nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(np.max(np.abs(wet_arr)))
    if peak > 1.0:
        wet_arr = wet_arr * (1.0 / peak)
    if apply_fade:
        wet_arr = apply_tail_fade_out(
            wet_arr.astype(np.float64, copy=True),
            fade_ms=TAIL_FADE_MS,
            sample_rate=SAMPLE_RATE,
        )
    out = dry_eff * work_buf.data.astype(np.float64) + wet_eff * wet_arr.astype(
        np.float64
    )
    return AudioBuffer(out.astype(np.float32))


def supermassive_reverb(
    buf: AudioBuffer,
    *,
    preset: str = "supermassive",
    wet: Annotated[
        float | None,
        Param(
            min=0.0,
            unit="ratio",
            description="Wet reverb level",
            deprecated=True,
        ),
    ] = None,
    dry: Annotated[
        float | None,
        Param(
            min=0.0,
            unit="ratio",
            description="Dry pass-through level",
            deprecated=True,
        ),
    ] = None,
    mix: Annotated[
        float | None,
        Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet mix blend"),
    ] = None,
    rt60_sec: Annotated[
        float,
        Param(min=0.5, max=30.0, unit="s", description="Reverb decay time (RT60)"),
    ] = 8.0,
    shift_semitones: Annotated[
        float,
        Param(
            min=-24.0,
            max=24.0,
            unit="semitones",
            description="Feedback pitch shift interval",
        ),
    ] = 12.0,
    feedback: Annotated[
        float,
        Param(min=0.0, max=0.85, unit="ratio", description="Feedback density amount"),
    ] = 0.55,
    hp_hz: Annotated[
        float,
        Param(
            min=20.0, max=2000.0, unit="Hz", description="Wet high-pass filter cutoff"
        ),
    ] = 180.0,
    lp_hz: Annotated[
        float,
        Param(
            min=500.0, max=20000.0, unit="Hz", description="Wet low-pass filter cutoff"
        ),
    ] = 8500.0,
    preserve_tail: bool = False,
    tail_sec: Annotated[
        float | None,
        Param(
            min=0.0, max=30.0, unit="s", description="Optional explicit tail duration"
        ),
    ] = None,
) -> AudioBuffer:
    """Supermassive wall-of-sound preset (shimmer reverb with long true-stereo decay)."""
    return shimmer_reverb(
        buf,
        preset=preset,
        wet=wet,
        dry=dry,
        mix=mix,
        rt60_sec=rt60_sec,
        shift_semitones=shift_semitones,
        feedback=feedback,
        hp_hz=hp_hz,
        lp_hz=lp_hz,
        preserve_tail=preserve_tail,
        tail_sec=tail_sec,
    )


def mono_below_hz(buf: AudioBuffer, cutoff_hz: float = 120.0) -> AudioBuffer:
    """Sum frequencies below `cutoff_hz` to rock-solid mono while preserving stereo highs."""
    from scipy.signal import butter

    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    fc = float(np.clip(cutoff_hz, 30.0, 500.0))
    # Zero-phase LR4-magnitude split applied to the SIDE signal only: mid is preserved
    # bit-exactly, and the complementary residual cannot bump at/above crossover
    # (the old causal residual structure measured +1.76 dB side gain at fc).
    x = buf.data.astype(np.float64)
    mid = 0.5 * (x[0] + x[1])
    side = 0.5 * (x[0] - x[1])
    sos_lp = butter(2, fc, btype="low", fs=SAMPLE_RATE, output="sos")
    if side.shape[0] > 64:
        side_low = safe_sosfiltfilt(sos_lp, side)
    else:
        side_low = safe_sosfilt(sos_lp, side)
    side_high = side - side_low
    out = np.vstack([mid + side_high, mid - side_high])
    return AudioBuffer(out.astype(np.float32))


def ping_pong_delay(
    buf: AudioBuffer,
    *,
    delay_seconds: float = 0.375,
    feedback: float = 0.32,
    mix: float = 0.22,
    hp_hz: float = 300.0,
    lp_hz: float = 5500.0,
    preserve_tail: bool = False,
    tail_sec: float | None = None,
) -> AudioBuffer:
    """Filtered stereo ping-pong delay (L -> R -> L bouncing echoes)."""
    from scipy.signal import butter

    delay_seconds = validate_time(
        "delay_seconds", delay_seconds, allow_zero=False, unit="s"
    )
    feedback = validate_range("feedback", feedback, min_value=0.0, max_value=1.0)
    mix = validate_range("mix", mix, min_value=0.0, max_value=1.0)
    hp_hz = validate_hz("hp_hz", hp_hz, allow_zero=True)
    lp_hz = validate_hz("lp_hz", lp_hz, allow_zero=False)
    validate_tail_sec(tail_sec)
    if buf.num_samples == 0 or (mix <= 0.0 and not preserve_tail and tail_sec is None):
        return AudioBuffer(buf.data.copy())
    n = buf.num_samples
    d_samps = max(1, round(delay_seconds * SAMPLE_RATE))
    fb = float(np.clip(feedback, 0.0, 0.85))
    natural_tail_sec = estimate_delay_tail_sec(
        delay_seconds, fb, max_sec=MAX_AUTO_TAIL_SEC
    )
    out_len, apply_fade = resolve_tail_samples(
        n,
        natural_tail_samples=round(natural_tail_sec * SAMPLE_RATE),
        preserve_tail=preserve_tail,
        tail_sec=tail_sec,
        is_iir=True,
        sample_rate=SAMPLE_RATE,
        max_tail_sec=MAX_AUTO_TAIL_SEC,
    )
    if mix <= 0.0:
        return buf.pad_or_trim(out_len)
    nyq_limit = SAMPLE_RATE * 0.45
    hp_cut = float(np.clip(hp_hz, 0.0, nyq_limit))
    lp_cut = float(np.clip(lp_hz, 20.0, nyq_limit))
    use_hp = hp_cut > 20.0
    use_lp = lp_hz < nyq_limit
    if use_hp and use_lp and hp_cut >= lp_cut:
        hp_cut = max(20.0, lp_cut * 0.85)
        use_hp = hp_cut > 20.0 and hp_cut < lp_cut

    sos_hp = (
        butter(2, hp_cut, btype="high", fs=SAMPLE_RATE, output="sos")
        if use_hp
        else None
    )
    sos_lp = (
        butter(2, lp_cut, btype="low", fs=SAMPLE_RATE, output="sos") if use_lp else None
    )

    wet_l = np.zeros(out_len, dtype=np.float64)
    wet_r = np.zeros(out_len, dtype=np.float64)
    tap_sig = np.zeros(out_len, dtype=np.float64)
    tap_sig[:n] = 0.5 * (
        buf.data[0].astype(np.float64) + buf.data[1].astype(np.float64)
    )

    # Filter the running feedback signal on each repeat so echoes darken progressively.
    tap_gain = 1.0
    tap_idx = 1
    while tap_idx * d_samps < out_len and tap_gain > 1e-4:
        offset = tap_idx * d_samps
        seg = tap_sig[: out_len - offset]
        if sos_hp is not None:
            seg = safe_sosfilt(sos_hp, seg)
        if sos_lp is not None:
            seg = safe_sosfilt(sos_lp, seg)
        if tap_idx % 2 == 1:
            wet_l[offset:] += seg
        else:
            wet_r[offset:] += seg
        tap_sig = seg * fb
        tap_gain *= fb
        tap_idx += 1

    wet = np.vstack([wet_l, wet_r])
    if apply_fade:
        wet = apply_tail_fade_out(wet, fade_ms=TAIL_FADE_MS, sample_rate=SAMPLE_RATE)
    dry = np.zeros((2, out_len), dtype=np.float64)
    dry[:, :n] = buf.data.astype(np.float64)
    m = float(np.clip(mix, 0.0, 1.0))
    out = (1.0 - m) * dry + m * wet
    return AudioBuffer(out.astype(np.float32))


def analog_saturate(
    buf: AudioBuffer,
    *,
    drive_db: float = 6.0,
    mix: float = 0.35,
    oversample: int = 4,
) -> AudioBuffer:
    """Warm analog soft-clipping saturation with automatic level compensation."""
    from scipy.signal import lfilter_zi

    factor = validate_oversample(oversample)
    drive_db = validate_drive_db("drive_db", drive_db)
    mix = validate_range("mix", mix, min_value=0.0, max_value=1.0)
    if buf.num_samples == 0 or mix <= 0.0:
        return AudioBuffer(buf.data.copy())
    drive = float(10.0 ** (drive_db / 20.0))
    drive32 = np.float32(drive)
    # Subtle asymmetric even+odd harmonic warmth. Divide by `drive` for unity
    # small-signal slope (the old max(1, tanh(drive)) denominator left +2.6 dB at
    # small levels); block the asymmetric term's DC post-blend so dry/wet mixing
    # remains phase-aligned at sub-bass frequencies.

    def _sat(sig: np.ndarray) -> np.ndarray:
        driven = sig * drive32
        return np.tanh(driven + np.float32(0.08) * (driven * driven)) / drive32

    wet = oversampled_process(buf.data, _sat, oversample=factor, frames_first=True)
    m = float(np.clip(mix, 0.0, 1.0))
    blended = (1.0 - m) * buf.data.astype(np.float64) + m * wet.astype(np.float64)
    a_dc = float(np.exp(-2.0 * np.pi * 10.0 / SAMPLE_RATE))
    zi_dc = lfilter_zi([1.0 - a_dc], [1.0, -a_dc])
    lp_out, _ = safe_lfilter(
        [1.0 - a_dc],
        [1.0, -a_dc],
        blended,
        axis=1,
        zi=zi_dc[:, np.newaxis] * blended[:, :1],
    )
    out = blended - lp_out
    return AudioBuffer(out.astype(np.float32))


# Mark pure-NumPy/SciPy processors in this module as worker-thread safe so
# object_uses_dawdreamer() only serializes actual Faust processors (shimmer/supermassive).
convolve_reverb._worker_safe = True  # type: ignore[attr-defined]
mono_below_hz._worker_safe = True  # type: ignore[attr-defined]
ping_pong_delay._worker_safe = True  # type: ignore[attr-defined]
analog_saturate._worker_safe = True  # type: ignore[attr-defined]
