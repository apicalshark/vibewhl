"""Modular frequency-split, mid-side, and stereo utility FX racks."""

from __future__ import annotations

import itertools
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from pedalboard import (
    HighpassFilter,
    HighShelfFilter,
    LowShelfFilter,
    PeakFilter,
    Pedalboard,
)
from scipy import signal
from scipy.fft import next_fast_len

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.fx._pedalboard import run_pedalboard
from vibewhl.fx.routing import _smooth_band_mask

if TYPE_CHECKING:
    from vibewhl.fx.chain import FXChain

_MIN_CROSSOVER_HZ = 20.0
_MAX_CROSSOVER_HZ = 20000.0
_INV_SQRT2 = float(1.0 / np.sqrt(2.0))


def _validate_crossovers(crossovers: Sequence[float]) -> list[float]:
    """Validate strictly ascending crossover frequencies inside (20.0, 20000.0) Hz."""
    freqs = [float(f) for f in crossovers]
    if not freqs:
        raise ValueError("crossovers must contain at least one frequency in (20.0, 20000.0) Hz")
    for f in freqs:
        if not np.isfinite(f) or not (_MIN_CROSSOVER_HZ < f < _MAX_CROSSOVER_HZ):
            raise ValueError(
                f"Crossover frequency {f} Hz is outside the valid range "
                f"({_MIN_CROSSOVER_HZ}, {_MAX_CROSSOVER_HZ}) Hz"
            )
    for prev, curr in itertools.pairwise(freqs):
        if curr <= prev:
            raise ValueError(
                f"Crossover frequencies must be strictly ascending, got {freqs}"
            )
    return freqs


def _is_chain_like_param(key: str, value: Any, *, has_inspect: bool = False) -> bool:
    """Return True if a stage param holds sub-chain/rack objects expanded elsewhere."""
    if hasattr(value, "_stages") or (hasattr(value, "processor") and hasattr(value, "params")):
        return True
    if callable(getattr(value, "inspect", None)):
        return True
    if isinstance(value, (list, tuple)):
        if any(
            hasattr(item, "_stages")
            or (hasattr(item, "processor") and hasattr(item, "params"))
            or callable(getattr(item, "inspect", None))
            for item in value
        ):
            return True
        if has_inspect and key == "chains":
            return True
    return bool(
        has_inspect
        and key in ("mid_chain", "side_chain")
        and (value is None or callable(value))
    )


def _serialize_fx_stage_obj(idx: int, stage: Any) -> dict[str, Any]:
    """Serialize one FXStage-like object for rack introspection without circular imports."""
    nm = getattr(stage, "name", None)
    if not nm:
        raw_nm = getattr(stage, "__name__", None)
        nm = raw_nm if raw_nm and raw_nm != "<lambda>" else type(stage).__name__
    processor = getattr(stage, "processor", None)
    inspect_fn = getattr(processor, "inspect", None)
    proc_info: Mapping[str, Any] | None = None
    if callable(inspect_fn):
        res = inspect_fn()
        if isinstance(res, Mapping):
            proc_info = res
    has_inspect = proc_info is not None

    raw_params = getattr(stage, "params", None)
    params_dict: dict[str, Any] = {}
    if isinstance(raw_params, Mapping):
        for k, v in raw_params.items():
            key = str(k)
            if _is_chain_like_param(key, v, has_inspect=has_inspect):
                continue
            params_dict[key] = v

    enabled = bool(getattr(stage, "enabled", True))
    mix = float(getattr(stage, "mix", 1.0))
    if proc_info is not None:
        if isinstance(proc_info.get("enabled"), bool):
            enabled = bool(enabled and proc_info["enabled"])
        proc_mix = proc_info.get("mix")
        if isinstance(proc_mix, (int, float, np.integer, np.floating)) and not isinstance(
            proc_mix, bool
        ):
            mix = mix * float(proc_mix)

    entry: dict[str, Any] = {
        "index": int(idx),
        "name": str(nm),
        "method_name": getattr(stage, "method_name", None),
        "enabled": enabled,
        "mix": mix,
        "params": params_dict,
    }
    if proc_info is not None:
        for k, v in proc_info.items():
            key = str(k)
            if key in ("index", "name", "method_name", "enabled", "mix", "params"):
                continue
            entry[key] = v
    return entry


def _serialize_fx_branch(branch: Any) -> dict[str, Any]:
    """Recursively serialize a rack sub-chain (`None`, `FXChain`, `FXStage`, rack, or callable)."""
    if branch is None:
        return {"type": "dry", "stages": []}
    inspect_fn = getattr(branch, "inspect", None)
    if callable(inspect_fn):
        info = inspect_fn()
        if isinstance(info, Mapping):
            out = dict(info)
            out.setdefault("type", type(branch).__name__)
            return out
    stages = getattr(branch, "_stages", None)
    if isinstance(stages, Sequence) and not isinstance(stages, (str, bytes)):
        return {
            "type": type(branch).__name__,
            "stages": [_serialize_fx_stage_obj(i, st) for i, st in enumerate(stages)],
        }
    if hasattr(branch, "processor") and hasattr(branch, "params"):
        return {
            "type": type(branch).__name__,
            "stages": [_serialize_fx_stage_obj(0, branch)],
        }
    raw_nm = getattr(branch, "__name__", None)
    nm = raw_nm if raw_nm and raw_nm != "<lambda>" else type(branch).__name__
    return {"type": "callable", "name": str(nm)}


def _run_branch(branch: Any, buf: AudioBuffer, n: int) -> np.ndarray:
    """Execute a branch processor (`None`, `FXChain`, or callable) and return (2, n) float64."""
    if branch is None:
        return buf.data.astype(np.float64, copy=False)
    if hasattr(branch, "process") and callable(branch.process):
        out = branch.process(AudioBuffer(buf.data.copy()))
        return out.pad_or_trim(n).data.astype(np.float64, copy=False)
    if callable(branch):
        out = branch(AudioBuffer(buf.data.copy()))
        if not isinstance(out, AudioBuffer):
            out = AudioBuffer.from_array(np.asarray(out))
        return out.pad_or_trim(n).data.astype(np.float64, copy=False)
    raise TypeError(f"FX branch of type {type(branch).__name__} is not processible")


def _lr4_sos(fc: float, *, high: bool) -> np.ndarray:
    """2nd-order Butterworth SOS; cascading twice forms 4th-order Linkwitz-Riley (LR4)."""
    btype = "highpass" if high else "lowpass"
    return signal.butter(2, float(fc), btype=btype, fs=SAMPLE_RATE, output="sos")


def _lr4_filter(x: np.ndarray, sos: np.ndarray) -> np.ndarray:
    return signal.sosfilt(sos, signal.sosfilt(sos, x, axis=1), axis=1)


def _split_lr4_bands(data: np.ndarray, crossovers: Sequence[float]) -> list[np.ndarray]:
    """Split (2, N) float64 audio into N >= 2 phase-aligned LR4 bands."""
    lp_sos = [_lr4_sos(fc, high=False) for fc in crossovers]
    hp_sos = [_lr4_sos(fc, high=True) for fc in crossovers]

    bands: list[np.ndarray] = []
    rest = data
    for lp, hp in zip(lp_sos, hp_sos, strict=True):
        bands.append(_lr4_filter(rest, lp))
        rest = _lr4_filter(rest, hp)
    bands.append(rest)

    # All-pass align earlier bands with subsequent crossovers so summing all bands
    # yields a pure cascade of complementary all-pass filters (exact unity magnitude).
    num_crossovers = len(crossovers)
    for i in range(num_crossovers - 1):
        b = bands[i]
        for j in range(i + 1, num_crossovers):
            b = _lr4_filter(b, lp_sos[j]) + _lr4_filter(b, hp_sos[j])
        bands[i] = b
    return bands


def _split_linear_phase_bands(
    data: np.ndarray,
    crossovers: Sequence[float],
    width_oct: float = 0.22,
) -> list[np.ndarray]:
    """Split (2, N) float64 audio into N >= 2 zero-phase FFT bands summing to unity."""
    n = data.shape[1]
    if n == 0:
        return [np.zeros((2, 0), dtype=np.float64) for _ in range(len(crossovers) + 1)]
    pad = min(n - 1, 2048) if n > 1 else 0
    n_fft = next_fast_len(n + 2 * pad)
    padded = np.pad(data, ((0, 0), (pad, pad)), mode="reflect") if pad > 0 else data
    freqs = np.fft.rfftfreq(n_fft, 1.0 / float(SAMPLE_RATE))
    rem = np.ones_like(freqs, dtype=np.float64)
    masks: list[np.ndarray] = []
    for fc in crossovers:
        lp_mask = _smooth_band_mask(freqs, None, fc, width_oct=width_oct)
        hp_mask = _smooth_band_mask(freqs, fc, None, width_oct=width_oct)
        masks.append(rem * lp_mask)
        rem = rem * hp_mask
    masks.append(rem)

    spec_l = np.fft.rfft(padded[0], n=n_fft)
    spec_r = np.fft.rfft(padded[1], n=n_fft)
    bands: list[np.ndarray] = []
    for mask in masks:
        band_l = np.fft.irfft(spec_l * mask, n=n_fft)[pad : pad + n]
        band_r = np.fft.irfft(spec_r * mask, n=n_fft)[pad : pad + n]
        bands.append(np.vstack([band_l, band_r]))
    return bands


class FrequencySplitFX:
    """Multiband frequency-split FX container supporting 2+ bands.

    Splits stereo audio using either phase-aligned 4th-order Linkwitz-Riley (LR4)
    IIR crossovers or zero-phase FFT masks (``linear_phase=True``), processes each
    band with an independent ``FXChain`` or callable, and sums the active bands.
    """

    def __init__(
        self,
        crossovers: Sequence[float],
        chains: Sequence[FXChain | Callable[[AudioBuffer], AudioBuffer] | None] | None = None,
        *,
        weights: Sequence[float] | None = None,
        mutes: Sequence[bool] | None = None,
        solos: Sequence[bool] | None = None,
        linear_phase: bool = False,
        width_oct: float = 0.22,
        enabled: bool = True,
        mix: float = 1.0,
    ) -> None:
        self.crossovers: list[float] = _validate_crossovers(crossovers)
        num_bands = len(self.crossovers) + 1

        if chains is None:
            self.chains: list[Any] = [None] * num_bands
        else:
            chain_list = list(chains)
            if len(chain_list) != num_bands:
                raise ValueError(
                    f"FrequencySplitFX: expected {num_bands} band chains for "
                    f"{len(self.crossovers)} crossovers, got {len(chain_list)}"
                )
            self.chains = chain_list

        if weights is None:
            self.weights: list[float] = [1.0] * num_bands
        else:
            if len(weights) != num_bands:
                raise ValueError(
                    f"FrequencySplitFX: expected {num_bands} weights, got {len(weights)}"
                )
            self.weights = [float(w) for w in weights]

        if mutes is None:
            self.mutes: list[bool] = [False] * num_bands
        else:
            if len(mutes) != num_bands:
                raise ValueError(
                    f"FrequencySplitFX: expected {num_bands} mute flags, got {len(mutes)}"
                )
            self.mutes = [bool(m) for m in mutes]

        if solos is None:
            self.solos: list[bool] = [False] * num_bands
        else:
            if len(solos) != num_bands:
                raise ValueError(
                    f"FrequencySplitFX: expected {num_bands} solo flags, got {len(solos)}"
                )
            self.solos = [bool(s) for s in solos]

        self.linear_phase: bool = bool(linear_phase)
        self.width_oct: float = float(width_oct)
        self.enabled: bool = bool(enabled)
        self.mix: float = float(np.clip(float(mix), 0.0, 1.0))

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        if not self.enabled or self.mix <= 0.0:
            return AudioBuffer(buf.data.copy())

        n = buf.num_samples
        dry = buf.data.astype(np.float64)
        if self.linear_phase:
            bands = _split_linear_phase_bands(dry, self.crossovers, width_oct=self.width_oct)
        else:
            bands = _split_lr4_bands(dry, self.crossovers)

        any_solo = any(self.solos)
        out = np.zeros((2, n), dtype=np.float64)
        for band_data, branch, weight, muted, soloed in zip(
            bands, self.chains, self.weights, self.mutes, self.solos, strict=True
        ):
            if any_solo:
                if not soloed or muted:
                    continue
            elif muted:
                continue
            if weight == 0.0:
                continue
            if branch is None:
                processed = band_data
            else:
                band_buf = AudioBuffer(band_data.astype(np.float32))
                processed = _run_branch(branch, band_buf, n)
            out += weight * processed

        if self.mix < 1.0:
            out = (1.0 - self.mix) * dry + self.mix * out
        return AudioBuffer(out.astype(np.float32))

    def inspect(self) -> dict[str, Any]:
        """Return structured read-only rack settings and recursively serialized band chains."""
        bands: list[dict[str, Any]] = []
        num_crossovers = len(self.crossovers)
        for idx, (branch, weight, muted, soloed) in enumerate(
            zip(self.chains, self.weights, self.mutes, self.solos, strict=True)
        ):
            bands.append(
                {
                    "index": idx,
                    "low_hz": None if idx == 0 else float(self.crossovers[idx - 1]),
                    "high_hz": None if idx == num_crossovers else float(self.crossovers[idx]),
                    "weight": float(weight),
                    "mute": bool(muted),
                    "solo": bool(soloed),
                    **_serialize_fx_branch(branch),
                }
            )
        return {
            "type": "FrequencySplitFX",
            "enabled": bool(self.enabled),
            "mix": float(self.mix),
            "crossovers": [float(f) for f in self.crossovers],
            "weights": [float(w) for w in self.weights],
            "mutes": [bool(m) for m in self.mutes],
            "solos": [bool(s) for s in self.solos],
            "linear_phase": bool(self.linear_phase),
            "width_oct": float(self.width_oct),
            "bands": bands,
        }

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


class MidSideFX:
    """Mid/Side stereo routing container with orthogonal ``1 / sqrt(2)`` encoding.

    Encodes stereo ``(L, R)`` into orthogonal Mid and Side signals, processes
    ``mid_chain`` and ``side_chain`` independently, and decodes back to ``(L, R)``.
    """

    def __init__(
        self,
        mid_chain: FXChain | Callable[[AudioBuffer], AudioBuffer] | None = None,
        side_chain: FXChain | Callable[[AudioBuffer], AudioBuffer] | None = None,
        *,
        mid_gain_db: float = 0.0,
        side_gain_db: float = 0.0,
        enabled: bool = True,
        mix: float = 1.0,
    ) -> None:
        self.mid_chain: Any = mid_chain
        self.side_chain: Any = side_chain
        self.mid_gain_db: float = float(mid_gain_db)
        self.side_gain_db: float = float(side_gain_db)
        self.enabled: bool = bool(enabled)
        self.mix: float = float(np.clip(float(mix), 0.0, 1.0))

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        if not self.enabled or self.mix <= 0.0:
            return AudioBuffer(buf.data.copy())

        n = buf.num_samples
        dry = buf.data.astype(np.float64)
        mid = (dry[0] + dry[1]) * _INV_SQRT2
        side = (dry[0] - dry[1]) * _INV_SQRT2

        if self.mid_chain is not None:
            mid_in = AudioBuffer(np.vstack([mid, mid]).astype(np.float32))
            mid_proc = _run_branch(self.mid_chain, mid_in, n)
            mid = 0.5 * (mid_proc[0] + mid_proc[1])

        if self.side_chain is not None:
            side_in = AudioBuffer(np.vstack([side, side]).astype(np.float32))
            side_proc = _run_branch(self.side_chain, side_in, n)
            side = 0.5 * (side_proc[0] + side_proc[1])

        if abs(self.mid_gain_db) > 1e-9:
            mid = mid * float(10.0 ** (self.mid_gain_db / 20.0))
        if abs(self.side_gain_db) > 1e-9:
            side = side * float(10.0 ** (self.side_gain_db / 20.0))

        out_l = (mid + side) * _INV_SQRT2
        out_r = (mid - side) * _INV_SQRT2
        out = np.vstack([out_l, out_r])

        if self.mix < 1.0:
            out = (1.0 - self.mix) * dry + self.mix * out
        return AudioBuffer(out.astype(np.float32))

    def inspect(self) -> dict[str, Any]:
        """Return structured read-only M/S rack settings and recursively serialized chains."""
        return {
            "type": "MidSideFX",
            "enabled": bool(self.enabled),
            "mix": float(self.mix),
            "mid_gain_db": float(self.mid_gain_db),
            "side_gain_db": float(self.side_gain_db),
            "mid_chain": _serialize_fx_branch(self.mid_chain),
            "side_chain": _serialize_fx_branch(self.side_chain),
        }

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


def _build_eq_processor(
    *,
    hp_hz: float | None,
    low_hz: float,
    low_db: float,
    peak_hz: float,
    peak_db: float,
    peak_q: float,
    high_hz: float,
    high_db: float,
) -> Callable[[AudioBuffer], AudioBuffer] | None:
    plugins: list[Any] = []
    if hp_hz is not None and float(hp_hz) > 0.0:
        plugins.append(HighpassFilter(cutoff_frequency_hz=float(hp_hz)))
    if abs(float(low_db)) > 1e-6:
        plugins.append(LowShelfFilter(cutoff_frequency_hz=float(low_hz), gain_db=float(low_db)))
    if abs(float(peak_db)) > 1e-6:
        plugins.append(
            PeakFilter(
                cutoff_frequency_hz=float(peak_hz),
                gain_db=float(peak_db),
                q=float(peak_q),
            )
        )
    if abs(float(high_db)) > 1e-6:
        plugins.append(
            HighShelfFilter(cutoff_frequency_hz=float(high_hz), gain_db=float(high_db))
        )
    if not plugins:
        return None
    board = Pedalboard(plugins)

    def _apply(b: AudioBuffer) -> AudioBuffer:
        out = run_pedalboard(board, b.data, SAMPLE_RATE)
        return AudioBuffer(out).pad_or_trim(b.num_samples)

    return _apply


def mid_side_eq(
    buf: AudioBuffer,
    *,
    mid_hp_hz: float | None = None,
    mid_low_hz: float = 120.0,
    mid_low_db: float = 0.0,
    mid_peak_hz: float = 1000.0,
    mid_peak_db: float = 0.0,
    mid_peak_q: float = 1.0,
    mid_high_hz: float = 8000.0,
    mid_high_db: float = 0.0,
    side_hp_hz: float | None = None,
    side_low_hz: float = 120.0,
    side_low_db: float = 0.0,
    side_peak_hz: float = 2500.0,
    side_peak_db: float = 0.0,
    side_peak_q: float = 1.0,
    side_high_hz: float = 8000.0,
    side_high_db: float = 0.0,
) -> AudioBuffer:
    """Apply independent high-pass, low-shelf, peak, and high-shelf EQ to Mid and Side."""
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    mid_proc = _build_eq_processor(
        hp_hz=mid_hp_hz,
        low_hz=mid_low_hz,
        low_db=mid_low_db,
        peak_hz=mid_peak_hz,
        peak_db=mid_peak_db,
        peak_q=mid_peak_q,
        high_hz=mid_high_hz,
        high_db=mid_high_db,
    )
    side_proc = _build_eq_processor(
        hp_hz=side_hp_hz,
        low_hz=side_low_hz,
        low_db=side_low_db,
        peak_hz=side_peak_hz,
        peak_db=side_peak_db,
        peak_q=side_peak_q,
        high_hz=side_high_hz,
        high_db=side_high_db,
    )
    return MidSideFX(mid_proc, side_proc).process(buf)


def multiband_imager(
    buf: AudioBuffer,
    crossovers: Sequence[float] = (140.0, 3500.0),
    widths: Sequence[float] = (0.0, 1.0, 1.25),
    *,
    linear_phase: bool = False,
) -> AudioBuffer:
    """Split audio by crossover frequencies and apply per-band stereo width."""
    freqs = _validate_crossovers(crossovers)
    width_list = [float(w) for w in widths]
    expected_bands = len(freqs) + 1
    if len(width_list) != expected_bands:
        raise ValueError(
            f"multiband_imager: expected {expected_bands} width values for "
            f"{len(freqs)} crossovers, got {len(width_list)}"
        )
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    chains = [
        (lambda b, w=w: b.apply_width(w)) if abs(w - 1.0) >= 1e-6 else None
        for w in width_list
    ]
    return FrequencySplitFX(freqs, chains, linear_phase=linear_phase).process(buf)


def haas_delay(
    buf: AudioBuffer,
    delay_ms: float = 12.0,
    *,
    channel: Literal["left", "right"] = "right",
    mix: float = 1.0,
) -> AudioBuffer:
    """Delay left or right channel by 0.1..40.0 ms with fractional-sample interpolation."""
    d_ms = float(delay_ms)
    if not np.isfinite(d_ms) or not (0.1 <= d_ms <= 40.0):
        raise ValueError(f"haas_delay delay_ms must be in [0.1, 40.0], got {delay_ms}")
    ch_norm = str(channel).lower()
    if ch_norm not in ("left", "right"):
        raise ValueError(f"haas_delay channel must be 'left' or 'right', got {channel!r}")
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)

    mix_clamped = float(np.clip(float(mix), 0.0, 1.0))
    if mix_clamped <= 0.0:
        return AudioBuffer(buf.data.copy())

    n = buf.num_samples
    dry = buf.data.astype(np.float64)
    wet = dry.copy()
    ch_idx = 0 if ch_norm == "left" else 1
    delay_samples = d_ms * (float(SAMPLE_RATE) / 1000.0)
    sample_grid = np.arange(n, dtype=np.float64)
    wet[ch_idx] = np.interp(sample_grid - delay_samples, sample_grid, dry[ch_idx], left=0.0, right=0.0)

    if mix_clamped < 1.0:
        out = (1.0 - mix_clamped) * dry + mix_clamped * wet
    else:
        out = wet
    return AudioBuffer(out.astype(np.float32))


def channel_utility(
    buf: AudioBuffer,
    *,
    dc_block: bool = False,
    swap_lr: bool = False,
    mono: bool = False,
    invert_left: bool = False,
    invert_right: bool = False,
    gain_db: float = 0.0,
) -> AudioBuffer:
    """Studio channel utility: 10 Hz DC blocker, L/R swap, phase invert, mono sum, trim gain."""
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)

    data = buf.data.astype(np.float64, copy=True)

    if dc_block:
        sos = signal.butter(2, 10.0, btype="highpass", fs=SAMPLE_RATE, output="sos")
        data = signal.sosfilt(sos, data, axis=1)

    if swap_lr:
        data = data[[1, 0], :]

    if invert_left:
        data[0] = -data[0]
    if invert_right:
        data[1] = -data[1]

    if mono:
        m = 0.5 * (data[0] + data[1])
        data[0] = m
        data[1] = m

    if abs(float(gain_db)) > 1e-9:
        data *= float(10.0 ** (float(gain_db) / 20.0))

    return AudioBuffer(data.astype(np.float32))
