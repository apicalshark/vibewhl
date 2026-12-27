"""Modular frequency-split, mid-side, and stereo utility FX processors."""

from __future__ import annotations

import itertools
import warnings
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Annotated, Any, Literal, Protocol, runtime_checkable

import numpy as np
from pedalboard import (
    HighpassFilter,
    HighShelfFilter,
    LowShelfFilter,
    PeakFilter,
    Pedalboard,
)

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.catalog import Param
from vibewhl.core.dsp import safe_sosfilt
from vibewhl.core.errors import ParameterValidationError, TypeValidationError
from vibewhl.core.validation import ValidationIssue
from vibewhl.fx._pedalboard import run_pedalboard
from vibewhl.fx.routing import _smooth_band_mask

if TYPE_CHECKING:
    from vibewhl.core.presets import Preset
    from vibewhl.core.timeline import Timeline
    from vibewhl.fx.chain import FXChain


@runtime_checkable
class FXContainerContextProtocol(Protocol):
    """Protocol for FX containers that accept and forward render context."""

    _accepts_fx_context: bool

    def process(
        self,
        buf: AudioBuffer,
        *,
        timeline: Timeline | None = None,
        sidechain_trigger: AudioBuffer | None = None,
    ) -> AudioBuffer: ...


_MIN_CROSSOVER_HZ = 20.0
_MAX_CROSSOVER_HZ = 20000.0
_INV_SQRT2 = float(1.0 / np.sqrt(2.0))


def _validate_crossovers(crossovers: Sequence[float]) -> list[float]:
    """Validate strictly ascending crossover frequencies inside (20.0, 20000.0) Hz."""
    freqs = [float(f) for f in crossovers]
    if not freqs:
        raise ParameterValidationError(
            "crossovers must contain at least one frequency in (20.0, 20000.0) Hz"
        )
    for f in freqs:
        if not np.isfinite(f) or not (_MIN_CROSSOVER_HZ < f < _MAX_CROSSOVER_HZ):
            raise ParameterValidationError(
                f"Crossover frequency {f} Hz is outside the valid range "
                f"({_MIN_CROSSOVER_HZ}, {_MAX_CROSSOVER_HZ}) Hz"
            )
    for prev, curr in itertools.pairwise(freqs):
        if curr <= prev:
            raise ParameterValidationError(
                f"Crossover frequencies must be strictly ascending, got {freqs}"
            )
    return freqs


def _validate_haas_delay_params(
    delay_ms: float = 12.0,
    channel: str = "right",
    mix: float = 1.0,
) -> tuple[float, str, float]:
    """Validate haas_delay parameters without running DSP."""
    if isinstance(delay_ms, bool):
        raise TypeValidationError(
            f"haas_delay delay_ms must be in [0.1, 40.0], got {delay_ms!r}"
        )
    try:
        d_ms = float(delay_ms)
    except (TypeError, ValueError) as exc:
        raise ParameterValidationError(
            f"haas_delay delay_ms must be in [0.1, 40.0], got {delay_ms!r}"
        ) from exc
    if not np.isfinite(d_ms) or not (0.1 <= d_ms <= 40.0):
        raise ParameterValidationError(
            f"haas_delay delay_ms must be in [0.1, 40.0], got {delay_ms}"
        )
    if not isinstance(channel, str) or channel.lower() not in ("left", "right"):
        raise ParameterValidationError(
            f"haas_delay channel must be 'left' or 'right', got {channel!r}"
        )
    ch_norm = channel.lower()
    if isinstance(mix, bool):
        raise TypeValidationError(
            f"haas_delay mix must be a finite number in [0.0, 1.0], got {mix!r}"
        )
    try:
        mix_f = float(mix)
    except (TypeError, ValueError) as exc:
        raise ParameterValidationError(
            f"haas_delay mix must be a finite number in [0.0, 1.0], got {mix!r}"
        ) from exc
    if not np.isfinite(mix_f) or not (0.0 <= mix_f <= 1.0):
        raise ParameterValidationError(
            f"haas_delay mix must be in [0.0, 1.0], got {mix}"
        )
    return d_ms, ch_norm, mix_f


def _validate_multiband_imager_params(
    crossovers: Sequence[float] = (140.0, 3500.0),
    widths: Sequence[float] = (0.0, 1.0, 1.25),
) -> tuple[list[float], list[float]]:
    """Validate multiband_imager crossovers and per-band widths without running DSP."""
    freqs = _validate_crossovers(crossovers)
    width_list = [float(w) for w in widths]
    for idx, w in enumerate(width_list):
        if not np.isfinite(w):
            raise ParameterValidationError(
                f"multiband_imager widths[{idx}] must be finite, got {w!r}"
            )
    expected_bands = len(freqs) + 1
    if len(width_list) != expected_bands:
        raise ParameterValidationError(
            f"multiband_imager: expected {expected_bands} width values for "
            f"{len(freqs)} crossovers, got {len(width_list)}"
        )
    return freqs, width_list


def _is_valid_branch(branch: Any) -> bool:
    if branch is None:
        return True
    if hasattr(branch, "process") and callable(branch.process):
        return True
    return callable(branch)


def _validate_branch_issues(branch: Any, location: str) -> list[ValidationIssue]:
    if branch is None:
        return []
    if hasattr(branch, "validate") and callable(branch.validate):
        return list(branch.validate(location=location))
    if not _is_valid_branch(branch):
        return [
            ValidationIssue(
                severity="error",
                code="invalid_fx_branch",
                location=location,
                message=f"FX branch of type {type(branch).__name__} is not processible.",
                hint="Pass an FXChain, a callable(AudioBuffer) -> AudioBuffer, or None.",
            )
        ]
    return []


def _validate_branch(branch: Any) -> Any:
    """Validate that a rack branch is `None`, has a callable `process`, or is callable."""
    if branch is None:
        return None
    if (hasattr(branch, "process") and callable(branch.process)) or callable(branch):
        return branch
    raise TypeValidationError(
        f"FX branch of type {type(branch).__name__} is not processible"
    )


def _validate_band_index(band: int, num_bands: int) -> int:
    """Validate and normalize a band index against ``num_bands``."""
    if isinstance(band, bool) or not isinstance(band, (int, np.integer)):
        raise TypeValidationError(
            f"Band index must be an int, got {type(band).__name__}"
        )
    idx = int(band)
    if idx < 0:
        idx += num_bands
    if not (0 <= idx < num_bands):
        raise IndexError(f"Band index {band} out of range (num_bands={num_bands})")
    return idx


from vibewhl.core.errors import validate_finite_float as _validate_finite_float


def _validate_width_oct(value: float) -> float:
    val = _validate_finite_float("width_oct", value)
    if val <= 0.0:
        raise ParameterValidationError(f"width_oct must be > 0.0, got {value!r}")
    return val


def _validate_mix(value: float) -> float:
    val = _validate_finite_float("mix", value)
    return float(np.clip(val, 0.0, 1.0))


def _inspect_branch(branch: Any) -> Any:
    """Return JSON-friendly inspection metadata for a rack branch processor."""
    if branch is None:
        return None
    inspect_fn = getattr(branch, "inspect", None)
    if callable(inspect_fn):
        return inspect_fn()
    raw_name = getattr(branch, "__name__", None)
    name = (
        str(raw_name) if raw_name and raw_name != "<lambda>" else type(branch).__name__
    )
    return {"type": type(branch).__name__, "name": name}


def _is_chain_like_param(key: str, value: Any, *, has_inspect: bool = False) -> bool:
    """Return True if a stage param holds sub-chain/rack objects expanded elsewhere."""
    if hasattr(value, "_stages") or (
        hasattr(value, "processor") and hasattr(value, "params")
    ):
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
        if isinstance(
            proc_mix, (int, float, np.integer, np.floating)
        ) and not isinstance(proc_mix, bool):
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


def _estimate_branch_latency_samples(branch: Any) -> int:
    """Return reported latency in samples (>= 0) for an FX branch, chain, or stage."""
    if branch is None:
        return 0
    raw_lat = getattr(branch, "latency_samples", None)
    if callable(raw_lat):
        raw_lat = raw_lat()
    if isinstance(raw_lat, (int, float, np.integer, np.floating)) and not isinstance(
        raw_lat, bool
    ):
        return max(0, round(float(raw_lat)))
    stages = getattr(branch, "_stages", None)
    if isinstance(stages, Sequence) and not isinstance(stages, (str, bytes)):
        total = 0
        for st in stages:
            if not getattr(st, "enabled", True):
                continue
            st_params = getattr(st, "params", None)
            if isinstance(st_params, Mapping) and "latency_samples" in st_params:
                val = st_params["latency_samples"]
                if isinstance(val, (int, float, np.integer, np.floating)):
                    total += max(0, round(float(val)))
                    continue
            proc = getattr(st, "processor", None)
            if proc is not None:
                total += _estimate_branch_latency_samples(proc)
        return total
    return 0


def _pad_min_length(data: np.ndarray, min_len: int) -> np.ndarray:
    """Pad (2, M) array with trailing zeros only if M < min_len (never truncates tails)."""
    if data.shape[1] >= min_len:
        return data
    pad = min_len - data.shape[1]
    return np.pad(data, ((0, 0), (0, pad)), mode="constant")


def _delay_leading_samples(
    data: np.ndarray, delay_samples: int, target_len: int
) -> np.ndarray:
    """Delay a 1D or 2D array by ``delay_samples`` leading zeros and pad to ``target_len``.

    Zero-copy fast path when ``delay_samples == 0`` and ``data.shape[-1] >= target_len``.
    """
    d = max(0, int(delay_samples))
    n = data.shape[-1]
    if d == 0 and n >= target_len:
        return data
    out_len = max(target_len, d + n)
    if data.ndim == 1:
        out = np.zeros(out_len, dtype=data.dtype)
        out[d : d + n] = data
        return out
    out = np.zeros((data.shape[0], out_len), dtype=data.dtype)
    out[:, d : d + n] = data
    return out


def _align_latency_branches(
    branches: list[tuple[np.ndarray, int]],
    base_len: int,
) -> tuple[list[np.ndarray], int, int]:
    """Align rendered branch arrays to the maximum branch latency with zero-copy fast path.

    Returns ``(aligned_arrays, out_len, max_latency)``.
    """
    if not branches:
        return [], base_len, 0
    max_lat = max(lat for _, lat in branches)
    if max_lat == 0:
        out_len = max(base_len, max(arr.shape[-1] for arr, _ in branches))
        return [arr for arr, _ in branches], out_len, 0
    out_len = max(
        base_len + max_lat,
        max(arr.shape[-1] + (max_lat - lat) for arr, lat in branches),
    )
    aligned = [
        _delay_leading_samples(arr, max_lat - lat, out_len) for arr, lat in branches
    ]
    return aligned, out_len, max_lat


def _run_branch(
    branch: Any,
    buf: AudioBuffer,
    n: int,
    *,
    timeline: Timeline | None = None,
    sidechain_trigger: AudioBuffer | None = None,
    sidechain_resolver: Callable[[str], AudioBuffer | None] | None = None,
) -> np.ndarray:
    """Execute a branch processor (`None`, `FXChain`, container, or callable) and return (2, >=n) float64."""
    if branch is None:
        return _pad_min_length(buf.data.astype(np.float64, copy=False), n)
    if hasattr(branch, "process") and callable(branch.process):
        if getattr(branch, "_accepts_fx_context", False) or hasattr(branch, "_stages"):
            out = branch.process(
                AudioBuffer(buf.data.copy()),
                timeline=timeline,
                sidechain_trigger=sidechain_trigger,
                sidechain_resolver=sidechain_resolver,
            )
        else:
            out = branch.process(AudioBuffer(buf.data.copy()))
        return _pad_min_length(out.data.astype(np.float64, copy=False), n)
    if callable(branch):
        out = branch(AudioBuffer(buf.data.copy()))
        if not isinstance(out, AudioBuffer):
            out = AudioBuffer.from_array(np.asarray(out))
        return _pad_min_length(out.data.astype(np.float64, copy=False), n)
    raise TypeValidationError(
        f"FX branch of type {type(branch).__name__} is not processible"
    )


def _lr4_sos(fc: float, *, high: bool) -> np.ndarray:
    """2nd-order Butterworth SOS; cascading twice forms 4th-order Linkwitz-Riley (LR4)."""
    from scipy import signal

    btype = "highpass" if high else "lowpass"
    return signal.butter(2, float(fc), btype=btype, fs=SAMPLE_RATE, output="sos")


def _lr4_filter(x: np.ndarray, sos: np.ndarray) -> np.ndarray:
    return safe_sosfilt(np.vstack((sos, sos)), x, axis=1)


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


def _align_lr4_dry(data: np.ndarray, crossovers: Sequence[float]) -> np.ndarray:
    """Pass dry audio through the matching cascade of LR4 all-pass filters."""
    aligned = data
    for fc in crossovers:
        lp = _lr4_sos(fc, high=False)
        hp = _lr4_sos(fc, high=True)
        aligned = _lr4_filter(aligned, lp) + _lr4_filter(aligned, hp)
    return aligned


def _split_linear_phase_bands(
    data: np.ndarray,
    crossovers: Sequence[float],
    width_oct: float = 0.22,
) -> list[np.ndarray]:
    """Split (2, N) float64 audio into N >= 2 zero-phase FFT bands summing to unity."""
    from scipy.fft import next_fast_len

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

    _accepts_fx_context: bool = True

    def __init__(
        self,
        crossovers: Annotated[
            Sequence[float],
            Param(
                min=_MIN_CROSSOVER_HZ,
                max=_MAX_CROSSOVER_HZ,
                unit="Hz",
                description="Strictly ascending crossover frequencies inside (20, 20000) Hz",
            ),
        ],
        chains: Sequence[FXChain | Callable[[AudioBuffer], AudioBuffer] | None]
        | None = None,
        *,
        weights: Annotated[
            Sequence[float] | None,
            Param(description="Per-band linear output gain weights"),
        ] = None,
        mutes: Annotated[
            Sequence[bool] | None,
            Param(description="Per-band mute flags"),
        ] = None,
        solos: Annotated[
            Sequence[bool] | None,
            Param(description="Per-band solo flags"),
        ] = None,
        linear_phase: Annotated[
            bool,
            Param(
                description="Use zero-phase FFT crossover masks instead of LR4 IIR filters"
            ),
        ] = False,
        width_oct: Annotated[
            float,
            Param(
                min=0.0,
                unit="octaves",
                description="Linear-phase FFT crossover transition width in octaves (> 0)",
            ),
        ] = 0.22,
        enabled: Annotated[
            bool,
            Param(description="Enable or bypass the frequency-split rack"),
        ] = True,
        mix: Annotated[
            float,
            Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet mix ratio"),
        ] = 1.0,
    ) -> None:
        self._crossovers: list[float] = _validate_crossovers(crossovers)
        num_bands = len(self._crossovers) + 1
        self._chains: list[Any] = [None] * num_bands
        self._weights: list[float] = [1.0] * num_bands
        self._mutes: list[bool] = [False] * num_bands
        self._solos: list[bool] = [False] * num_bands

        if chains is not None:
            self.chains = chains
        if weights is not None:
            self.weights = weights
        if mutes is not None:
            self.mutes = mutes
        if solos is not None:
            self.solos = solos

        self._linear_phase: bool = bool(linear_phase)
        self._width_oct: float = _validate_width_oct(width_oct)
        self._enabled: bool = bool(enabled)
        self._mix: float = _validate_mix(mix)

    @property
    def num_bands(self) -> int:
        return len(self._crossovers) + 1

    @property
    def crossovers(self) -> list[float]:
        return list(self._crossovers)

    @crossovers.setter
    def crossovers(self, value: Sequence[float]) -> None:
        freqs = _validate_crossovers(value)
        if len(freqs) + 1 != len(self._chains):
            raise ParameterValidationError(
                f"FrequencySplitFX: expected {len(self._chains) - 1} crossovers for "
                f"{len(self._chains)} bands, got {len(freqs)}; use set_crossovers() to resize bands"
            )
        self._crossovers = freqs

    @property
    def chains(self) -> list[Any]:
        return list(self._chains)

    @chains.setter
    def chains(
        self,
        value: Sequence[FXChain | Callable[[AudioBuffer], AudioBuffer] | None],
    ) -> None:
        chain_list = list(value)
        num_bands = self.num_bands
        if len(chain_list) != num_bands:
            raise ParameterValidationError(
                f"FrequencySplitFX: expected {num_bands} band chains for "
                f"{len(self._crossovers)} crossovers, got {len(chain_list)}"
            )
        self._chains = [_validate_branch(branch) for branch in chain_list]

    @property
    def weights(self) -> list[float]:
        return list(self._weights)

    @weights.setter
    def weights(self, value: Sequence[float]) -> None:
        weight_list = list(value)
        num_bands = self.num_bands
        if len(weight_list) != num_bands:
            raise ParameterValidationError(
                f"FrequencySplitFX: expected {num_bands} weights, got {len(weight_list)}"
            )
        self._weights = [_validate_finite_float("weight", w) for w in weight_list]

    @property
    def mutes(self) -> list[bool]:
        return list(self._mutes)

    @mutes.setter
    def mutes(self, value: Sequence[bool]) -> None:
        mute_list = list(value)
        num_bands = self.num_bands
        if len(mute_list) != num_bands:
            raise ParameterValidationError(
                f"FrequencySplitFX: expected {num_bands} mute flags, got {len(mute_list)}"
            )
        self._mutes = [bool(m) for m in mute_list]

    @property
    def solos(self) -> list[bool]:
        return list(self._solos)

    @solos.setter
    def solos(self, value: Sequence[bool]) -> None:
        solo_list = list(value)
        num_bands = self.num_bands
        if len(solo_list) != num_bands:
            raise ParameterValidationError(
                f"FrequencySplitFX: expected {num_bands} solo flags, got {len(solo_list)}"
            )
        self._solos = [bool(s) for s in solo_list]

    @property
    def linear_phase(self) -> bool:
        return self._linear_phase

    @linear_phase.setter
    def linear_phase(self, value: bool) -> None:
        self._linear_phase = bool(value)

    @property
    def width_oct(self) -> float:
        return self._width_oct

    @width_oct.setter
    def width_oct(self, value: float) -> None:
        self._width_oct = _validate_width_oct(value)

    @property
    def enabled(self) -> bool:
        return self._enabled

    @enabled.setter
    def enabled(self, value: bool) -> None:
        self._enabled = bool(value)

    @property
    def mix(self) -> float:
        return self._mix

    @mix.setter
    def mix(self, value: float) -> None:
        self._mix = _validate_mix(value)

    def set_crossovers(
        self,
        crossovers: Sequence[float],
        *,
        chains: Sequence[FXChain | Callable[[AudioBuffer], AudioBuffer] | None]
        | None = None,
        weights: Sequence[float] | None = None,
        mutes: Sequence[bool] | None = None,
        solos: Sequence[bool] | None = None,
    ) -> FrequencySplitFX:
        """Update crossover frequencies (and optionally resize band chains/controls)."""
        freqs = _validate_crossovers(crossovers)
        new_num_bands = len(freqs) + 1
        same_count = new_num_bands == len(self._chains)

        if not same_count and chains is None:
            raise ParameterValidationError(
                f"FrequencySplitFX: changing band count from {len(self._chains)} to "
                f"{new_num_bands} requires passing matching chains"
            )

        if chains is not None:
            chain_list = list(chains)
            if len(chain_list) != new_num_bands:
                raise ParameterValidationError(
                    f"FrequencySplitFX: expected {new_num_bands} band chains for "
                    f"{len(freqs)} crossovers, got {len(chain_list)}"
                )
            next_chains = [_validate_branch(branch) for branch in chain_list]
        else:
            next_chains = list(self._chains)

        if weights is not None:
            weight_list = list(weights)
            if len(weight_list) != new_num_bands:
                raise ParameterValidationError(
                    f"FrequencySplitFX: expected {new_num_bands} weights, got {len(weight_list)}"
                )
            next_weights = [_validate_finite_float("weight", w) for w in weight_list]
        else:
            next_weights = list(self._weights) if same_count else [1.0] * new_num_bands

        if mutes is not None:
            mute_list = list(mutes)
            if len(mute_list) != new_num_bands:
                raise ParameterValidationError(
                    f"FrequencySplitFX: expected {new_num_bands} mute flags, got {len(mute_list)}"
                )
            next_mutes = [bool(m) for m in mute_list]
        else:
            next_mutes = list(self._mutes) if same_count else [False] * new_num_bands

        if solos is not None:
            solo_list = list(solos)
            if len(solo_list) != new_num_bands:
                raise ParameterValidationError(
                    f"FrequencySplitFX: expected {new_num_bands} solo flags, got {len(solo_list)}"
                )
            next_solos = [bool(s) for s in solo_list]
        else:
            next_solos = list(self._solos) if same_count else [False] * new_num_bands

        self._crossovers = freqs
        self._chains = next_chains
        self._weights = next_weights
        self._mutes = next_mutes
        self._solos = next_solos
        return self

    def set_band_chain(
        self,
        band: int,
        chain: FXChain | Callable[[AudioBuffer], AudioBuffer] | None,
    ) -> FrequencySplitFX:
        """Replace the processor chain on a single band."""
        idx = _validate_band_index(band, self.num_bands)
        self._chains[idx] = _validate_branch(chain)
        return self

    def set_band_weight(self, band: int, weight: float) -> FrequencySplitFX:
        """Set the linear gain weight on a single band."""
        idx = _validate_band_index(band, self.num_bands)
        self._weights[idx] = _validate_finite_float("weight", weight)
        return self

    def mute_band(self, band: int, muted: bool = True) -> FrequencySplitFX:
        """Mute or unmute a single band."""
        idx = _validate_band_index(band, self.num_bands)
        self._mutes[idx] = bool(muted)
        return self

    def solo_band(self, band: int, soloed: bool = True) -> FrequencySplitFX:
        """Solo or unsolo a single band."""
        idx = _validate_band_index(band, self.num_bands)
        self._solos[idx] = bool(soloed)
        return self

    def bypass(self, bypassed: bool = True) -> FrequencySplitFX:
        """Bypass (``bypassed=True``) or re-enable (``bypassed=False``) the rack."""
        self._enabled = not bool(bypassed)
        return self

    def validate(self, *, location: str = "frequency_split") -> list[ValidationIssue]:
        """Preflight-validate crossover frequencies, band lists, and nested chains."""
        issues: list[ValidationIssue] = []
        valid_crossovers: list[float] | None = None
        try:
            valid_crossovers = _validate_crossovers(self.crossovers)
        except (ValueError, TypeError) as exc:
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="invalid_frequency_split_crossovers",
                    location=f"{location}.crossovers",
                    message=str(exc),
                    hint=(
                        "Provide strictly ascending finite crossover frequencies "
                        f"in ({_MIN_CROSSOVER_HZ}, {_MAX_CROSSOVER_HZ}) Hz."
                    ),
                )
            )

        if valid_crossovers is not None:
            expected_bands = len(valid_crossovers) + 1
            if len(self.chains) != expected_bands:
                issues.append(
                    ValidationIssue(
                        severity="error",
                        code="invalid_frequency_split_bands",
                        location=f"{location}.chains",
                        message=(
                            f"FrequencySplitFX: expected {expected_bands} band chains for "
                            f"{len(valid_crossovers)} crossovers, got {len(self.chains)}."
                        ),
                        hint=f"Provide {expected_bands} band chains (one per band).",
                    )
                )
            if len(self.weights) != expected_bands:
                issues.append(
                    ValidationIssue(
                        severity="error",
                        code="invalid_frequency_split_weights",
                        location=f"{location}.weights",
                        message=(
                            f"FrequencySplitFX: expected {expected_bands} weights, "
                            f"got {len(self.weights)}."
                        ),
                        hint=f"Provide {expected_bands} finite band weights.",
                    )
                )
            if len(self.mutes) != expected_bands:
                issues.append(
                    ValidationIssue(
                        severity="error",
                        code="invalid_frequency_split_mutes",
                        location=f"{location}.mutes",
                        message=(
                            f"FrequencySplitFX: expected {expected_bands} mute flags, "
                            f"got {len(self.mutes)}."
                        ),
                        hint=f"Provide {expected_bands} boolean mute flags.",
                    )
                )
            if len(self.solos) != expected_bands:
                issues.append(
                    ValidationIssue(
                        severity="error",
                        code="invalid_frequency_split_solos",
                        location=f"{location}.solos",
                        message=(
                            f"FrequencySplitFX: expected {expected_bands} solo flags, "
                            f"got {len(self.solos)}."
                        ),
                        hint=f"Provide {expected_bands} boolean solo flags.",
                    )
                )

        for idx, w in enumerate(self.weights):
            if (
                isinstance(w, bool)
                or not isinstance(w, (int, float, np.floating))
                or not np.isfinite(float(w))
            ):
                issues.append(
                    ValidationIssue(
                        severity="error",
                        code="invalid_frequency_split_weight",
                        location=f"{location}.weights[{idx}]",
                        message=f"Band weight[{idx}] must be a finite number, got {w!r}.",
                        hint="Set band weights to finite floats (e.g. 1.0).",
                    )
                )

        if (
            isinstance(self.width_oct, bool)
            or not isinstance(self.width_oct, (int, float, np.floating))
            or not np.isfinite(float(self.width_oct))
            or float(self.width_oct) <= 0.0
        ):
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="invalid_frequency_split_width_oct",
                    location=f"{location}.width_oct",
                    message=f"width_oct must be a positive finite number, got {self.width_oct!r}.",
                    hint="Set width_oct to a positive float (e.g. 0.22).",
                )
            )

        if (
            isinstance(self.mix, bool)
            or not isinstance(self.mix, (int, float, np.floating))
            or not np.isfinite(float(self.mix))
            or not (0.0 <= float(self.mix) <= 1.0)
        ):
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="invalid_frequency_split_mix",
                    location=f"{location}.mix",
                    message=f"mix must be a finite number in [0.0, 1.0], got {self.mix!r}.",
                    hint="Set mix to a float between 0.0 and 1.0.",
                )
            )

        for idx, branch in enumerate(self.chains):
            issues.extend(_validate_branch_issues(branch, f"{location}.chains[{idx}]"))

        return issues

    def process(
        self,
        buf: AudioBuffer,
        *,
        timeline: Timeline | None = None,
        sidechain_trigger: AudioBuffer | None = None,
        sidechain_resolver: Callable[[str], AudioBuffer | None] | None = None,
    ) -> AudioBuffer:
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        if not self._enabled or self._mix <= 0.0:
            return AudioBuffer(buf.data.copy())

        n = buf.num_samples
        dry = buf.data.astype(np.float64)
        if self._linear_phase:
            bands = _split_linear_phase_bands(
                dry, self._crossovers, width_oct=self._width_oct
            )
        else:
            bands = _split_lr4_bands(dry, self._crossovers)

        any_solo = any(self._solos)
        band_outputs: list[tuple[float, np.ndarray, int]] = []
        for band_data, branch, weight, muted, soloed in zip(
            bands, self._chains, self._weights, self._mutes, self._solos, strict=True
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
                lat = 0
            else:
                band_buf = AudioBuffer(band_data.astype(np.float32))
                processed = _run_branch(
                    branch,
                    band_buf,
                    n,
                    timeline=timeline,
                    sidechain_trigger=sidechain_trigger,
                    sidechain_resolver=sidechain_resolver,
                )
                lat = _estimate_branch_latency_samples(branch)
            band_outputs.append((weight, processed, lat))

        aligned_branches, out_len, max_lat = _align_latency_branches(
            [(proc, lat) for _, proc, lat in band_outputs], n
        )
        out = np.zeros((2, out_len), dtype=np.float64)
        for (weight, _, _), aligned_proc in zip(
            band_outputs, aligned_branches, strict=True
        ):
            out[:, : aligned_proc.shape[1]] += weight * aligned_proc

        if self._mix < 1.0:
            aligned_dry = (
                dry if self._linear_phase else _align_lr4_dry(dry, self._crossovers)
            )
            aligned_dry = _delay_leading_samples(aligned_dry, max_lat, out_len)
            out = (1.0 - self._mix) * aligned_dry + self._mix * out
        return AudioBuffer(out.astype(np.float32))

    @property
    def latency_samples(self) -> int:
        """Maximum reported branch latency across active bands in samples (>= 0)."""
        if not self._enabled:
            return 0
        any_solo = any(self._solos)
        max_lat = 0
        for branch, weight, muted, soloed in zip(
            self._chains, self._weights, self._mutes, self._solos, strict=True
        ):
            if any_solo:
                if not soloed or muted:
                    continue
            elif muted:
                continue
            if weight == 0.0 or branch is None:
                continue
            max_lat = max(max_lat, _estimate_branch_latency_samples(branch))
        return max_lat

    def align_dry(self, buf: AudioBuffer) -> AudioBuffer:
        """Return *buf* phase- and latency-aligned to the crossover network for dry/wet blending."""
        if buf.num_samples == 0:
            return buf
        lat = self.latency_samples
        needs_lr4 = not self._linear_phase and bool(self._crossovers)
        if not needs_lr4 and lat == 0:
            return buf
        aligned = (
            _align_lr4_dry(buf.data.astype(np.float64), self._crossovers)
            if needs_lr4
            else buf.data.astype(np.float64, copy=False)
        )
        if lat > 0:
            aligned = _delay_leading_samples(aligned, lat, buf.num_samples + lat)
        return AudioBuffer(aligned.astype(np.float32))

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
                    "high_hz": None
                    if idx == num_crossovers
                    else float(self.crossovers[idx]),
                    "weight": float(weight),
                    "mute": bool(muted),
                    "solo": bool(soloed),
                    "chain": _inspect_branch(branch),
                    **_serialize_fx_branch(branch),
                }
            )
        return {
            "type": "FrequencySplitFX",
            "enabled": bool(self.enabled),
            "mix": float(self.mix),
            "num_bands": self.num_bands,
            "crossovers": [float(f) for f in self.crossovers],
            "weights": [float(w) for w in self.weights],
            "mutes": [bool(m) for m in self.mutes],
            "solos": [bool(s) for s in self.solos],
            "linear_phase": bool(self.linear_phase),
            "width_oct": float(self.width_oct),
            "bands": bands,
        }

    def to_preset(
        self,
        name: str = "frequency_split",
        *,
        description: str = "",
        tags: list[str] | None = None,
    ) -> Preset:
        """Serialize this FrequencySplitFX rack into a portable ``Preset``."""
        from vibewhl.core.presets import Preset
        from vibewhl.fx._preset_hooks import _serialize_fx_branch_to_preset_dict

        return Preset(
            name=name,
            kind="audio_effect_rack",
            tags=list(tags) if tags is not None else ["frequency_split"],
            params={
                "rack_type": "frequency_split",
                "crossovers": [float(f) for f in self.crossovers],
                "chains": [
                    _serialize_fx_branch_to_preset_dict(ch, label=f"band_{i}")
                    for i, ch in enumerate(self.chains)
                ],
                "weights": [float(w) for w in self.weights],
                "mutes": [bool(m) for m in self.mutes],
                "solos": [bool(s) for s in self.solos],
                "linear_phase": bool(self.linear_phase),
                "width_oct": float(self.width_oct),
                "enabled": bool(self.enabled),
                "mix": float(self.mix),
            },
        )

    @classmethod
    def from_preset(cls, preset: Preset | Mapping[str, Any]) -> FrequencySplitFX:
        """Reconstruct a ``FrequencySplitFX`` from a ``Preset`` or dict payload."""
        from vibewhl.fx._preset_hooks import _deserialize_fx_branch_from_preset_dict

        params = (
            dict(preset.params)
            if hasattr(preset, "params") and isinstance(preset.params, Mapping)
            else dict(preset)
        )
        raw_chains = params.get("chains", [])
        chains = [_deserialize_fx_branch_from_preset_dict(ch) for ch in raw_chains]
        return cls(
            crossovers=params.get("crossovers", (200.0, 2000.0)),
            chains=chains,
            weights=params.get("weights"),
            mutes=params.get("mutes"),
            solos=params.get("solos"),
            linear_phase=bool(params.get("linear_phase", False)),
            width_oct=float(params.get("width_oct", 0.22)),
            enabled=bool(params.get("enabled", True)),
            mix=float(params.get("mix", 1.0)),
        )

    def uses_dawdreamer(self, _seen: set[int] | None = None) -> bool:
        """Return True if any frequency band chain invokes DawDreamer/Faust."""
        from vibewhl.core.faust_util import object_uses_dawdreamer

        seen = set() if _seen is None else _seen
        seen.add(id(self))
        return any(object_uses_dawdreamer(ch, seen) for ch in self._chains)

    def freeze_payload(self) -> dict[str, Any]:
        """Return deterministic state for track freeze fingerprinting."""
        return {
            "type": f"{type(self).__module__}.{type(self).__qualname__}",
            "crossovers": [float(f) for f in self._crossovers],
            "chains": list(self._chains),
            "weights": [float(w) for w in self._weights],
            "mutes": [bool(m) for m in self._mutes],
            "solos": [bool(s) for s in self._solos],
            "linear_phase": bool(self._linear_phase),
            "width_oct": float(self._width_oct),
            "enabled": bool(self._enabled),
            "mix": float(self._mix),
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
        mid_gain_db: Annotated[
            float,
            Param(unit="dB", description="Mid channel output gain trim in dB"),
        ] = 0.0,
        side_gain_db: Annotated[
            float,
            Param(unit="dB", description="Side channel output gain trim in dB"),
        ] = 0.0,
        enabled: Annotated[
            bool,
            Param(description="Enable or bypass the Mid/Side rack"),
        ] = True,
        mix: Annotated[
            float,
            Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet mix ratio"),
        ] = 1.0,
    ) -> None:
        self._mid_chain: Any = _validate_branch(mid_chain)
        self._side_chain: Any = _validate_branch(side_chain)
        self._mid_gain_db: float = _validate_finite_float("mid_gain_db", mid_gain_db)
        self._side_gain_db: float = _validate_finite_float("side_gain_db", side_gain_db)
        self._enabled: bool = bool(enabled)
        self._mix: float = _validate_mix(mix)

    @property
    def mid_chain(self) -> Any:
        return self._mid_chain

    @mid_chain.setter
    def mid_chain(
        self, value: FXChain | Callable[[AudioBuffer], AudioBuffer] | None
    ) -> None:
        self._mid_chain = _validate_branch(value)

    @property
    def side_chain(self) -> Any:
        return self._side_chain

    @side_chain.setter
    def side_chain(
        self, value: FXChain | Callable[[AudioBuffer], AudioBuffer] | None
    ) -> None:
        self._side_chain = _validate_branch(value)

    def uses_dawdreamer(self, _seen: set[int] | None = None) -> bool:
        """Return True if either the Mid or Side chain invokes DawDreamer/Faust."""
        from vibewhl.core.faust_util import object_uses_dawdreamer

        seen = set() if _seen is None else _seen
        seen.add(id(self))
        return object_uses_dawdreamer(self._mid_chain, seen) or object_uses_dawdreamer(
            self._side_chain, seen
        )

    def freeze_payload(self) -> dict[str, Any]:
        """Return deterministic state for track freeze fingerprinting."""
        return {
            "type": f"{type(self).__module__}.{type(self).__qualname__}",
            "mid_chain": self._mid_chain,
            "side_chain": self._side_chain,
            "mid_gain_db": float(self._mid_gain_db),
            "side_gain_db": float(self._side_gain_db),
            "enabled": bool(self._enabled),
            "mix": float(self._mix),
        }

    @property
    def mid_gain_db(self) -> float:
        return self._mid_gain_db

    @mid_gain_db.setter
    def mid_gain_db(self, value: float) -> None:
        self._mid_gain_db = _validate_finite_float("mid_gain_db", value)

    @property
    def side_gain_db(self) -> float:
        return self._side_gain_db

    @side_gain_db.setter
    def side_gain_db(self, value: float) -> None:
        self._side_gain_db = _validate_finite_float("side_gain_db", value)

    @property
    def enabled(self) -> bool:
        return self._enabled

    @enabled.setter
    def enabled(self, value: bool) -> None:
        self._enabled = bool(value)

    @property
    def mix(self) -> float:
        return self._mix

    @mix.setter
    def mix(self, value: float) -> None:
        self._mix = _validate_mix(value)

    def set_mid_chain(
        self,
        chain: FXChain | Callable[[AudioBuffer], AudioBuffer] | None,
    ) -> MidSideFX:
        """Replace the Mid channel processor chain."""
        self.mid_chain = chain
        return self

    def set_side_chain(
        self,
        chain: FXChain | Callable[[AudioBuffer], AudioBuffer] | None,
    ) -> MidSideFX:
        """Replace the Side channel processor chain."""
        self.side_chain = chain
        return self

    def set_mid_gain_db(self, gain_db: float) -> MidSideFX:
        """Set Mid channel trim gain in dB."""
        self.mid_gain_db = gain_db
        return self

    def set_side_gain_db(self, gain_db: float) -> MidSideFX:
        """Set Side channel trim gain in dB."""
        self.side_gain_db = gain_db
        return self

    def bypass(self, bypassed: bool = True) -> MidSideFX:
        """Bypass (``bypassed=True``) or re-enable (``bypassed=False``) the rack."""
        self._enabled = not bool(bypassed)
        return self

    def validate(self, *, location: str = "mid_side") -> list[ValidationIssue]:
        """Preflight-validate Mid/Side gains, mix, and nested mid/side chains."""
        issues: list[ValidationIssue] = []
        for field_name in ("mid_gain_db", "side_gain_db"):
            val = getattr(self, field_name)
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float, np.floating))
                or not np.isfinite(float(val))
            ):
                issues.append(
                    ValidationIssue(
                        severity="error",
                        code="invalid_mid_side_gain",
                        location=f"{location}.{field_name}",
                        message=f"{field_name} must be a finite number, got {val!r}.",
                        hint="Set gain in dB to a finite float (e.g. 0.0).",
                    )
                )
        if (
            isinstance(self.mix, bool)
            or not isinstance(self.mix, (int, float, np.floating))
            or not np.isfinite(float(self.mix))
            or not (0.0 <= float(self.mix) <= 1.0)
        ):
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="invalid_mid_side_mix",
                    location=f"{location}.mix",
                    message=f"mix must be a finite number in [0.0, 1.0], got {self.mix!r}.",
                    hint="Set mix to a float between 0.0 and 1.0.",
                )
            )
        issues.extend(_validate_branch_issues(self.mid_chain, f"{location}.mid_chain"))
        issues.extend(
            _validate_branch_issues(self.side_chain, f"{location}.side_chain")
        )
        return issues

    _accepts_fx_context: bool = True

    def process(
        self,
        buf: AudioBuffer,
        *,
        timeline: Timeline | None = None,
        sidechain_trigger: AudioBuffer | None = None,
        sidechain_resolver: Callable[[str], AudioBuffer | None] | None = None,
    ) -> AudioBuffer:
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        if not self._enabled or self._mix <= 0.0:
            return AudioBuffer(buf.data.copy())

        n = buf.num_samples
        dry = buf.data.astype(np.float64)
        mid = (dry[0] + dry[1]) * _INV_SQRT2
        side = (dry[0] - dry[1]) * _INV_SQRT2

        mid_lat = 0
        if self._mid_chain is not None:
            mid_in = AudioBuffer(np.vstack([mid, mid]).astype(np.float32))
            mid_proc = _run_branch(
                self._mid_chain,
                mid_in,
                n,
                timeline=timeline,
                sidechain_trigger=sidechain_trigger,
                sidechain_resolver=sidechain_resolver,
            )
            mid = 0.5 * (mid_proc[0] + mid_proc[1])
            mid_lat = _estimate_branch_latency_samples(self._mid_chain)

        side_lat = 0
        if self._side_chain is not None:
            side_in = AudioBuffer(np.vstack([side, side]).astype(np.float32))
            side_proc = _run_branch(
                self._side_chain,
                side_in,
                n,
                timeline=timeline,
                sidechain_trigger=sidechain_trigger,
                sidechain_resolver=sidechain_resolver,
            )
            side = 0.5 * (side_proc[0] + side_proc[1])
            side_lat = _estimate_branch_latency_samples(self._side_chain)

        aligned_ms, out_len, max_lat = _align_latency_branches(
            [(mid, mid_lat), (side, side_lat)], n
        )
        mid, side = aligned_ms[0], aligned_ms[1]
        if mid.size < out_len:
            mid = np.pad(mid, (0, out_len - mid.size), mode="constant")
        if side.size < out_len:
            side = np.pad(side, (0, out_len - side.size), mode="constant")

        if abs(self._mid_gain_db) > 1e-9:
            mid = mid * float(10.0 ** (self._mid_gain_db / 20.0))
        if abs(self._side_gain_db) > 1e-9:
            side = side * float(10.0 ** (self._side_gain_db / 20.0))

        out_l = (mid + side) * _INV_SQRT2
        out_r = (mid - side) * _INV_SQRT2
        out = np.vstack([out_l, out_r])

        if self._mix < 1.0:
            aligned_dry = _delay_leading_samples(dry, max_lat, out_len)
            out = (1.0 - self._mix) * aligned_dry + self._mix * out
        return AudioBuffer(out.astype(np.float32))

    @property
    def latency_samples(self) -> int:
        """Maximum reported latency across Mid and Side chains in samples (>= 0)."""
        if not self._enabled:
            return 0
        return max(
            _estimate_branch_latency_samples(self._mid_chain),
            _estimate_branch_latency_samples(self._side_chain),
        )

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

    def to_preset(
        self,
        name: str = "mid_side",
        *,
        description: str = "",
        tags: list[str] | None = None,
    ) -> Preset:
        """Serialize this MidSideFX rack into a portable ``Preset``."""
        from vibewhl.core.presets import Preset
        from vibewhl.fx._preset_hooks import _serialize_fx_branch_to_preset_dict

        return Preset(
            name=name,
            kind="audio_effect_rack",
            tags=list(tags) if tags is not None else ["mid_side"],
            params={
                "rack_type": "mid_side",
                "mid_chain": _serialize_fx_branch_to_preset_dict(
                    self.mid_chain, label="mid_chain"
                ),
                "side_chain": _serialize_fx_branch_to_preset_dict(
                    self.side_chain, label="side_chain"
                ),
                "mid_gain_db": float(self.mid_gain_db),
                "side_gain_db": float(self.side_gain_db),
                "enabled": bool(self.enabled),
                "mix": float(self.mix),
            },
        )

    @classmethod
    def from_preset(cls, preset: Preset | Mapping[str, Any]) -> MidSideFX:
        """Reconstruct a ``MidSideFX`` from a ``Preset`` or dict payload."""
        from vibewhl.fx._preset_hooks import _deserialize_fx_branch_from_preset_dict

        params = (
            dict(preset.params)
            if hasattr(preset, "params") and isinstance(preset.params, Mapping)
            else dict(preset)
        )
        return cls(
            mid_chain=_deserialize_fx_branch_from_preset_dict(params.get("mid_chain")),
            side_chain=_deserialize_fx_branch_from_preset_dict(
                params.get("side_chain")
            ),
            mid_gain_db=float(params.get("mid_gain_db", 0.0)),
            side_gain_db=float(params.get("side_gain_db", 0.0)),
            enabled=bool(params.get("enabled", True)),
            mix=float(params.get("mix", 1.0)),
        )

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
        plugins.append(
            LowShelfFilter(cutoff_frequency_hz=float(low_hz), gain_db=float(low_db))
        )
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
    freqs, width_list = _validate_multiband_imager_params(crossovers, widths)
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
    d_ms, ch_norm, mix_clamped = _validate_haas_delay_params(
        delay_ms=delay_ms, channel=channel, mix=mix
    )
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)

    if mix_clamped <= 0.0:
        return AudioBuffer(buf.data.copy())

    n = buf.num_samples
    dry = buf.data.astype(np.float64)
    wet = dry.copy()
    ch_idx = 0 if ch_norm == "left" else 1
    delay_samples = d_ms * (float(SAMPLE_RATE) / 1000.0)
    sample_grid = np.arange(n, dtype=np.float64)
    wet[ch_idx] = np.interp(
        sample_grid - delay_samples, sample_grid, dry[ch_idx], left=0.0, right=0.0
    )

    if mix_clamped < 1.0:
        out = (1.0 - mix_clamped) * dry + mix_clamped * wet
    else:
        out = wet
    return AudioBuffer(out.astype(np.float32))


def track_utility(
    buf: AudioBuffer,
    *,
    dc_block: bool = False,
    swap_lr: bool = False,
    mono: bool = False,
    invert_left: bool = False,
    invert_right: bool = False,
    gain_db: float = 0.0,
) -> AudioBuffer:
    """Studio track utility: 10 Hz DC blocker, L/R swap, phase invert, mono sum, trim gain."""
    from scipy import signal

    if buf.num_samples == 0:
        return AudioBuffer.silence(0)

    data = buf.data.astype(np.float64, copy=True)

    if dc_block:
        sos = signal.butter(2, 10.0, btype="highpass", fs=SAMPLE_RATE, output="sos")
        data = safe_sosfilt(sos, data, axis=1)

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
    """Deprecated alias for :func:`track_utility`."""
    warnings.warn(
        "channel_utility() is deprecated; use track_utility() instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return track_utility(
        buf,
        dc_block=dc_block,
        swap_lr=swap_lr,
        mono=mono,
        invert_left=invert_left,
        invert_right=invert_right,
        gain_db=gain_db,
    )


def phase_align(
    buf: AudioBuffer,
    *,
    reference: AudioBuffer | None = None,
    max_shift_ms: float = 20.0,
    polarity_check: bool = True,
    sub_sample: bool = True,
    mix: float = 1.0,
) -> AudioBuffer:
    """Time- and polarity-align ``buf`` to a ``reference`` AudioBuffer via GCC-PHAT cross-correlation."""
    from scipy.fft import irfft, next_fast_len, rfft, rfftfreq

    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    m = float(np.clip(float(mix), 0.0, 1.0))
    if reference is None or reference.num_samples == 0 or m <= 0.0:
        return AudioBuffer(buf.data.copy())
    max_ms = float(np.clip(float(max_shift_ms), 0.1, 100.0))
    max_lag = min(buf.num_samples - 1, max(1, round(max_ms * 1e-3 * SAMPLE_RATE)))

    n = buf.num_samples
    dry = buf.data.astype(np.float64)
    ref_n = min(n, reference.num_samples)
    sig_m = 0.5 * (dry[0, :ref_n] + dry[1, :ref_n])
    ref_m = 0.5 * (
        reference.data[0, :ref_n].astype(np.float64)
        + reference.data[1, :ref_n].astype(np.float64)
    )
    if (
        float(np.sqrt(np.mean(sig_m**2))) <= 1e-12
        or float(np.sqrt(np.mean(ref_m**2))) <= 1e-12
    ):
        return AudioBuffer(buf.data.copy())

    nfft = int(next_fast_len(ref_n * 2))
    s_fft = rfft(sig_m, n=nfft)
    r_fft = rfft(ref_m, n=nfft)
    cross = r_fft * np.conj(s_fft)
    # Mild PHAT weighting keeps sharp transient peaks without amplifying silent bins
    denom = np.maximum(np.abs(cross), 1e-9 * np.max(np.abs(cross)) + 1e-15)
    cc = irfft(cross / np.sqrt(denom), n=nfft)

    # Extract lag window [-max_lag, +max_lag]
    pos = cc[: max_lag + 1]
    neg = cc[nfft - max_lag :]
    window = np.concatenate([neg, pos])  # index k corresponds to lag = k - max_lag

    if polarity_check:
        idx = int(np.argmax(np.abs(window)))
        invert = bool(window[idx] < 0.0)
    else:
        idx = int(np.argmax(window))
        invert = False

    lag = float(idx - max_lag)
    if sub_sample and 0 < idx < window.size - 1:
        y_m1 = abs(float(window[idx - 1]))
        y_0 = abs(float(window[idx]))
        y_p1 = abs(float(window[idx + 1]))
        denom_p = y_m1 - 2.0 * y_0 + y_p1
        if abs(denom_p) > 1e-12:
            delta = float(np.clip(0.5 * (y_m1 - y_p1) / denom_p, -0.5, 0.5))
            lag += delta

    # Shift dry by +lag samples (positive lag means buf was early relative to reference -> delay it)
    nfft_shift = int(next_fast_len(n + max_lag + 64))
    freqs = rfftfreq(nfft_shift, d=1.0)
    phase_ramp = np.exp(-2j * np.pi * freqs * lag)
    wet = np.empty_like(dry)
    for ch in range(2):
        shifted = irfft(rfft(dry[ch], n=nfft_shift) * phase_ramp, n=nfft_shift)[:n]
        wet[ch] = -shifted if invert else shifted

    out = (1.0 - m) * dry + m * wet
    return AudioBuffer(out.astype(np.float32))
