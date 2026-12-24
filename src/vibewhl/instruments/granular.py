"""Polyphonic Granular Synthesizer instrument.

Supports deterministic overlap-add granular synthesis from any ``AudioBuffer``,
audio file path, or bundled sample key with configurable grain size, density,
scan position, position spray, pitch jitter, window shapes (``hann``, ``tukey``,
``gaussian``), stereo spread, multi-mode biquad filter, ADSR envelope,
``cc_events``, ``pitch_bends``, ``param_automation``, and microtonal ``tuning``.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

import numpy as np
import soxr

from vibewhl.core._asset_resolver import (
    AssetReference,
    looks_like_filesystem_path,
    resolve_asset_path,
)
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.catalog import Param
from vibewhl.core.dsp import (
    _SINC_HALF_WIDTH,
    _SINC_LUT_MAX,
    _SINC_OVERSAMPLE,
    _get_jit_kernel,
    _get_kaiser_sinc_lut,
    oversampled_process,
)
from vibewhl.core.timeline import CCEvent, NoteEvent, PitchBendEvent, Timeline
from vibewhl.instruments._tuning import hz_to_semitone_offset, resolve_note_hz
from vibewhl.instruments.protocol import (
    ChannelMidiCache,
    ExpressiveInstrumentMixin,
    ParameterSpec,
    apply_note_expression_post,
    build_note_expression_curves,
    extend_for_sustain,
    resolve_render_timeline,
)
from vibewhl.instruments.sampler import (
    _adsr_envelope,
    _resolve_audio_source,
)
from vibewhl.instruments.sfz import _apply_sfz_filter

if TYPE_CHECKING:
    from vibewhl.core.presets import Preset

WindowType = Literal["hann", "tukey", "gaussian"]
_VALID_FILTER_TYPES: tuple[str, ...] = (
    "lpf_1p",
    "hpf_1p",
    "lpf_2p",
    "lpf_4p",
    "hpf_2p",
    "hpf_4p",
    "bpf_2p",
    "brf_2p",
)
_OLA_WEIGHT_FLOOR: float = 0.01
_SINC_FC_SCALE: float = 0.85
_SINC_BLOCK_SIZE: int = 2048
_GRANULAR_PITCH_CACHE_MAXSIZE: int = 64
_SOXR_GRAIN_PAD: int = 64


def _pitch_resample_padded(stereo: np.ndarray, semitones: float) -> np.ndarray:
    """Resample `(2, N)` stereo audio by `semitones` using odd-reflection-padded `soxr` VHQ."""
    in_len = stereo.shape[1]
    if abs(semitones) < 1e-4 or in_len < 2:
        return stereo
    ratio = float(2.0 ** (semitones / 12.0))
    pad = min(1024, in_len - 1)
    work = (
        np.pad(stereo, ((0, 0), (pad, pad)), mode="reflect", reflect_type="odd")
        if pad > 0
        else stereo
    )
    src_rate = max(1.0, float(SAMPLE_RATE) * ratio)
    pitched_fc = soxr.resample(
        np.ascontiguousarray(work.T, dtype=np.float32),
        src_rate,
        float(SAMPLE_RATE),
        quality="VHQ",
    )
    pitched_full = pitched_fc.T
    pad_out = round(pad / ratio)
    expected_len = max(2, round(in_len / ratio))
    if pitched_full.shape[1] < 2:
        return np.pad(
            np.ascontiguousarray(pitched_full, dtype=np.float32),
            ((0, 0), (0, max(0, 2 - pitched_full.shape[1]))),
            mode="edge",
        )
    start = min(pad_out, max(0, pitched_full.shape[1] - 2))
    end = min(pitched_full.shape[1], start + expected_len)
    out = np.ascontiguousarray(pitched_full[:, start:end], dtype=np.float32)
    if out.shape[1] < 2:
        out = np.pad(out, ((0, 0), (0, 2 - out.shape[1])), mode="edge")
    return out


def _sinc_resample_grain_kernel(
    seg: np.ndarray,
    read_pos: np.ndarray,
    base_offset: int,
    eff_half: int,
    fc: float,
    sinc_lut: np.ndarray,
    sinc_oversample: float,
    sinc_lut_max: int,
) -> np.ndarray:
    """Numba-jittable stereo 32-tap Kaiser-windowed sinc resampler."""
    n_out = read_pos.size
    out = np.zeros((2, n_out), dtype=np.float32)
    t_start = -eff_half + 1
    t_end = eff_half + 1
    for i in range(n_out):
        p = read_pos[i]
        idx0 = int(math.floor(p))  # noqa: RUF046
        acc_l = 0.0
        acc_r = 0.0
        w_sum = 0.0
        for off in range(t_start, t_end):
            tap = idx0 + off
            dt = abs(p - tap) * fc
            scaled = dt * sinc_oversample
            if scaled < sinc_lut_max:
                li = int(scaled)
                lf = scaled - li
                w = (sinc_lut[li] + lf * (sinc_lut[li + 1] - sinc_lut[li])) * fc
                seg_i = tap - base_offset
                acc_l += seg[0, seg_i] * w
                acc_r += seg[1, seg_i] * w
                w_sum += w
        if abs(w_sum) > 1e-12:
            inv_w = 1.0 / w_sum
            out[0, i] = np.float32(acc_l * inv_w)
            out[1, i] = np.float32(acc_r * inv_w)
        else:
            out[0, i] = np.float32(acc_l)
            out[1, i] = np.float32(acc_r)
    return out


def _sinc_resample_grain(
    src_f64: np.ndarray,
    read_pos: np.ndarray,
    pitch_ratio: float,
) -> np.ndarray:
    """Resample `(2, M)` float64 source at `read_pos` using the 32-tap Kaiser-windowed sinc LUT."""
    src_len = src_f64.shape[1]
    n_out = read_pos.size
    if src_len < 2 or n_out <= 0:
        return np.zeros((2, max(0, n_out)), dtype=np.float32)

    fc = min(1.0, _SINC_FC_SCALE / max(1.0, pitch_ratio))
    eff_half = math.ceil(_SINC_HALF_WIDTH / max(fc, 0.25))

    min_idx = math.floor(float(read_pos[0])) - eff_half + 1
    max_idx = math.floor(float(read_pos[-1])) + eff_half
    pad_left = max(0, -min_idx)
    pad_right = max(0, max_idx - (src_len - 1))
    slice_start = max(0, min_idx)
    slice_end = min(src_len, max_idx + 1)
    seg = src_f64[:, slice_start:slice_end]
    if pad_left > 0 or pad_right > 0:
        if seg.shape[1] > max(pad_left, pad_right):
            seg = np.pad(
                seg, ((0, 0), (pad_left, pad_right)), mode="reflect", reflect_type="odd"
            )
        else:
            seg = np.pad(seg, ((0, 0), (pad_left, pad_right)), mode="edge")

    base_offset = slice_start - pad_left
    sinc_lut = _get_kaiser_sinc_lut()

    kernel = _get_jit_kernel(_sinc_resample_grain_kernel)
    if hasattr(kernel, "signatures"):
        return kernel(
            seg,
            read_pos,
            base_offset,
            eff_half,
            fc,
            sinc_lut,
            float(_SINC_OVERSAMPLE),
            _SINC_LUT_MAX,
        )

    offsets = np.arange(-eff_half + 1, eff_half + 1, dtype=np.int64)
    out = np.zeros((2, n_out), dtype=np.float32)

    for start in range(0, n_out, _SINC_BLOCK_SIZE):
        end = min(n_out, start + _SINC_BLOCK_SIZE)
        p_blk = read_pos[start:end]
        idx0 = np.floor(p_blk).astype(np.int64)
        tap_idx = idx0[:, np.newaxis] + offsets[np.newaxis, :] - base_offset
        dt = (
            np.abs(
                p_blk[:, np.newaxis] - (idx0[:, np.newaxis] + offsets[np.newaxis, :])
            )
            * fc
        )
        scaled = dt * float(_SINC_OVERSAMPLE)
        li = np.minimum(scaled.astype(np.int64), _SINC_LUT_MAX)
        lf = scaled - li
        in_range = scaled < _SINC_LUT_MAX
        weights = (
            np.where(
                in_range, sinc_lut[li] + lf * (sinc_lut[li + 1] - sinc_lut[li]), 0.0
            )
            * fc
        )
        w_sum = np.sum(weights, axis=1, keepdims=True)
        weights = np.where(np.abs(w_sum) > 1e-12, weights / w_sum, weights)

        out[0, start:end] = np.sum(seg[0, tap_idx] * weights, axis=1).astype(np.float32)
        out[1, start:end] = np.sum(seg[1, tap_idx] * weights, axis=1).astype(np.float32)

    return out


def _soxr_resample_grain(
    padded_src_cl: np.ndarray,
    pad: int,
    src_len: int,
    src_start: float,
    eff_len: int,
    pitch_ratio: float,
) -> np.ndarray:
    """Resample a single grain from channel-last reflection-padded float32 audio via `soxr` HQ."""
    if src_len < 2 or eff_len <= 0:
        return np.zeros((2, max(0, eff_len)), dtype=np.float32)

    padded_len = padded_src_cl.shape[0]
    p_start = float(pad) + float(src_start)

    # Unity-pitch fast path: direct slice or 2-tap fractional linear interpolation
    if abs(pitch_ratio - 1.0) < 1e-4:
        i0 = math.floor(p_start)
        frac = p_start - i0
        i0 = max(0, min(i0, max(0, padded_len - eff_len)))
        if frac < 1e-4 or i0 + eff_len >= padded_len:
            seg = padded_src_cl[i0 : i0 + eff_len]
            out = np.ascontiguousarray(seg.T, dtype=np.float32)
        else:
            s0 = padded_src_cl[i0 : i0 + eff_len]
            s1 = padded_src_cl[i0 + 1 : i0 + 1 + eff_len]
            w0 = np.float32(1.0 - frac)
            w1 = np.float32(frac)
            out = np.ascontiguousarray((s0 * w0 + s1 * w1).T, dtype=np.float32)
        if out.shape[1] < eff_len:
            out = np.pad(out, ((0, 0), (0, eff_len - out.shape[1])), mode="edge")
        return out

    guard = min(pad, max(16, math.ceil(32.0 * pitch_ratio)))
    in_span = eff_len * pitch_ratio
    seg_start = max(0, math.floor(p_start) - guard)
    seg_end = min(padded_len, math.ceil(p_start + in_span) + guard + 2)
    seg_cl = padded_src_cl[seg_start:seg_end]
    if seg_cl.shape[0] < 2:
        return np.zeros((2, eff_len), dtype=np.float32)

    src_rate = max(1.0, float(SAMPLE_RATE) * pitch_ratio)
    out_cl = soxr.resample(seg_cl, src_rate, float(SAMPLE_RATE), quality="HQ")
    out_offset = max(0, round((p_start - seg_start) / pitch_ratio))
    if out_cl.shape[0] == 0:
        return np.zeros((2, eff_len), dtype=np.float32)
    if out_offset >= out_cl.shape[0]:
        out_offset = max(0, out_cl.shape[0] - eff_len)
    sliced = out_cl[out_offset : out_offset + eff_len]
    out = np.ascontiguousarray(sliced.T, dtype=np.float32)
    if out.shape[1] < eff_len:
        out = np.pad(out, ((0, 0), (0, eff_len - out.shape[1])), mode="edge")
    return out


def _soft_knee_ceiling(arr: np.ndarray) -> np.ndarray:
    """Apply smooth tanh soft-knee limiting above 0.8 magnitude."""
    mag = np.abs(arr)
    over = mag > 0.8
    if not np.any(over):
        return arr
    res = arr.copy()
    res[over] = np.sign(arr[over]) * (0.8 + 0.2 * np.tanh((mag[over] - 0.8) / 0.2))
    return res


def _make_grain_window(length: int, window_type: WindowType) -> np.ndarray:
    """Return a float32 grain window of `length` samples."""
    n = max(2, int(length))
    wt = window_type.lower()
    if wt == "hann":
        win = 0.5 - 0.5 * np.cos(
            2.0 * np.pi * np.arange(n, dtype=np.float64) / float(n)
        )
    elif wt == "tukey":
        from scipy.signal.windows import tukey

        win = tukey(n, alpha=0.5, sym=False)
    elif wt == "gaussian":
        from scipy.signal.windows import gaussian

        std = max(1.0, 0.2 * n)
        win = gaussian(n, std=std, sym=False)
        # Ensure endpoints taper cleanly to zero
        win = win - float(min(win[0], win[-1]))
        peak = float(np.max(win))
        if peak > 1e-8:
            win = win / peak
    else:
        raise ValueError(
            f"Unsupported granular window '{window_type}'. Expected 'hann', 'tukey', or 'gaussian'."
        )
    return win.astype(np.float32)


def _eval_automation_curve(
    src: Any,
    tl: Timeline,
    total_samples: int,
    target: str,
) -> np.ndarray | None:
    """Evaluate a modulator / AutomationLane / ndarray into a `(total_samples,)` float32 curve."""
    if src is None:
        return None
    if isinstance(src, np.ndarray):
        arr = np.asarray(src, dtype=np.float32).reshape(-1)
    elif isinstance(src, (int, float)):
        return np.full(total_samples, float(src), dtype=np.float32)
    else:
        from vibewhl.core.modulation import evaluate_modulator

        arr = np.asarray(
            evaluate_modulator(src, tl, total_samples, target=target),
            dtype=np.float32,
        ).reshape(-1)
    if arr.size == 0:
        return np.zeros(total_samples, dtype=np.float32)
    if arr.size < total_samples:
        arr = np.pad(arr, (0, total_samples - arr.size), mode="edge")
    return arr[:total_samples]


class GranularSynth(ExpressiveInstrumentMixin):
    """Playable polyphonic granular synthesizer driven by any AudioBuffer or sample source."""

    def __init__(
        self,
        source: str | Path | AudioBuffer,
        *,
        root_note: Annotated[
            int,
            Param(
                min=0,
                max=127,
                step=1,
                unit="MIDI note",
                description="Unity-pitch MIDI root note",
            ),
        ] = 60,
        grain_ms: Annotated[
            float,
            Param(
                min=2.0,
                max=1000.0,
                unit="ms",
                description="Grain duration in milliseconds",
            ),
        ] = 65.0,
        density: Annotated[
            float,
            Param(
                min=0.5,
                max=200.0,
                unit="grains/s",
                description="Grain trigger density per second",
            ),
        ] = 18.0,
        position: Annotated[
            float,
            Param(
                min=0.0,
                max=1.0,
                unit="ratio",
                description="Normalized playback position in source buffer",
            ),
        ] = 0.0,
        scan_rate: Annotated[
            float,
            Param(
                min=-4.0,
                max=4.0,
                unit="ratio/s",
                description="Normalized scan velocity through source buffer",
            ),
        ] = 0.0,
        spray: Annotated[
            float,
            Param(
                min=0.0,
                max=1.0,
                unit="ratio",
                description="Random grain position jitter amount",
            ),
        ] = 0.0,
        pitch_jitter: Annotated[
            float,
            Param(
                min=0.0,
                max=24.0,
                unit="semitones",
                description="Random per-grain pitch deviation",
            ),
        ] = 0.0,
        window: Annotated[
            WindowType, Param(description="Grain envelope window shape")
        ] = "hann",
        stereo_spread: Annotated[
            float,
            Param(
                min=0.0,
                max=1.0,
                unit="ratio",
                description="Random per-grain stereo pan spread",
            ),
        ] = 0.0,
        filter_type: Annotated[
            str,
            Param(
                choices=_VALID_FILTER_TYPES, description="Voice biquad filter topology"
            ),
        ] = "lpf_2p",
        cutoff_hz: Annotated[
            float | None,
            Param(
                min=25.0,
                max=21600.0,
                unit="Hz",
                description="Optional voice filter cutoff frequency",
            ),
        ] = None,
        resonance_db: Annotated[
            float,
            Param(
                min=0.0, max=24.0, unit="dB", description="Voice filter resonance gain"
            ),
        ] = 0.0,
        attack_s: Annotated[
            float,
            Param(
                min=0.001, max=10.0, unit="s", description="Voice envelope attack time"
            ),
        ] = 0.02,
        decay_s: Annotated[
            float,
            Param(min=0.0, max=10.0, unit="s", description="Voice envelope decay time"),
        ] = 0.15,
        sustain: Annotated[
            float,
            Param(
                min=0.0,
                max=1.0,
                unit="ratio",
                description="Voice envelope sustain level",
            ),
        ] = 0.85,
        release_s: Annotated[
            float,
            Param(
                min=0.005, max=10.0, unit="s", description="Voice envelope release time"
            ),
        ] = 0.25,
        seed: Annotated[
            int,
            Param(
                min=0,
                unit="seed",
                description="Deterministic PRNG seed for grain scatter",
            ),
        ] = 42,
        reverse_prob: Annotated[
            float,
            Param(
                min=0.0,
                max=1.0,
                unit="ratio",
                description="Probability that an individual grain plays in reverse",
            ),
        ] = 0.0,
        grain_rate_note: str | None = None,
        grain_size_note: str | None = None,
        lfo1_rate: float = 4.0,
        lfo1_waveform: str = "sine",
        lfo2_rate: float = 0.8,
        lfo2_waveform: str = "tri",
        aux_attack_s: float = 0.01,
        aux_decay_s: float = 0.25,
        aux_sustain: float = 0.0,
        aux_release_s: float = 0.2,
        mod_routes: Sequence[Any] | None = None,
        voice_mode: str = "poly",
        glide_ms: float = 0.0,
    ) -> None:
        from vibewhl.instruments._voice_mod import (
            parse_mod_routes,
            resolve_tempo_sync_beats,
            validate_voice_mode,
        )

        wt = str(window).lower()
        if wt not in ("hann", "tukey", "gaussian"):
            raise ValueError(
                f"Unsupported granular window '{window}'. Expected 'hann', 'tukey', or 'gaussian'."
            )
        self.source: str | None = (
            str(source) if isinstance(source, (str, Path)) else None
        )
        self.buffer: AudioBuffer = _resolve_audio_source(source)
        self.root_note: int = int(root_note)
        self.grain_ms: float = max(2.0, float(grain_ms))
        self.density: float = max(0.5, float(density))
        self.position: float = float(np.clip(position, 0.0, 1.0))
        self.scan_rate: float = float(scan_rate)
        self.spray: float = float(np.clip(spray, 0.0, 1.0))
        self.pitch_jitter: float = max(0.0, float(pitch_jitter))
        self.window: WindowType = wt  # type: ignore[assignment]
        self.stereo_spread: float = float(np.clip(stereo_spread, 0.0, 1.0))
        self.filter_type: str = str(filter_type).lower()
        self.cutoff_hz: float | None = (
            float(cutoff_hz) if cutoff_hz is not None else None
        )
        self.resonance_db: float = max(0.0, float(resonance_db))
        self.attack_s: float = max(0.001, float(attack_s))
        self.decay_s: float = max(0.0, float(decay_s))
        self.sustain: float = float(np.clip(sustain, 0.0, 1.0))
        self.release_s: float = max(0.005, float(release_s))
        self.seed: int = int(seed)
        self.reverse_prob: float = float(np.clip(reverse_prob, 0.0, 1.0))
        if grain_rate_note is not None:
            resolve_tempo_sync_beats(grain_rate_note)
        if grain_size_note is not None:
            resolve_tempo_sync_beats(grain_size_note)
        self.grain_rate_note: str | None = grain_rate_note
        self.grain_size_note: str | None = grain_size_note
        self.lfo1_rate: float = max(0.01, float(lfo1_rate))
        self.lfo1_waveform: str = str(lfo1_waveform).strip().lower()
        self.lfo2_rate: float = max(0.01, float(lfo2_rate))
        self.lfo2_waveform: str = str(lfo2_waveform).strip().lower()
        self.aux_attack_s: float = max(0.0005, float(aux_attack_s))
        self.aux_decay_s: float = max(0.001, float(aux_decay_s))
        self.aux_sustain: float = float(np.clip(aux_sustain, 0.0, 1.0))
        self.aux_release_s: float = max(0.002, float(aux_release_s))
        self.mod_routes = parse_mod_routes(mod_routes)
        self.voice_mode = validate_voice_mode(voice_mode)
        self.glide_ms: float = max(0.0, float(glide_ms))
        self._pitch_cache: OrderedDict[float, np.ndarray] = OrderedDict()
        self._pitch_cache_source_ref: np.ndarray | None = self.buffer.data
        self._padded_src_cl: np.ndarray | None = None
        self._padded_src_pad: int = 0
        self._padded_src_ref: np.ndarray | None = None

    def _ensure_source_caches_valid(self) -> None:
        """Invalidate cached pitched/padded views if `self.buffer.data` changed."""
        cur_data = self.buffer.data
        if self._pitch_cache_source_ref is not cur_data:
            self._pitch_cache.clear()
            self._pitch_cache_source_ref = cur_data
        if self._padded_src_ref is not cur_data:
            self._padded_src_cl = None
            self._padded_src_pad = 0
            self._padded_src_ref = cur_data

    def _get_padded_source_cl(
        self, min_pad: int = _SOXR_GRAIN_PAD
    ) -> tuple[np.ndarray, int]:
        """Return lazy channel-last reflection-padded float32 source `(M + 2*pad, 2)`."""
        self._ensure_source_caches_valid()
        src = self.buffer.data
        target_pad = min(max(min_pad, _SOXR_GRAIN_PAD), max(0, src.shape[1] - 1))
        if self._padded_src_cl is None or self._padded_src_pad < target_pad:
            if target_pad > 0:
                padded = np.pad(
                    src,
                    ((0, 0), (target_pad, target_pad)),
                    mode="reflect",
                    reflect_type="odd",
                )
            else:
                padded = src
            self._padded_src_cl = np.ascontiguousarray(padded.T, dtype=np.float32)
            self._padded_src_pad = target_pad
        return self._padded_src_cl, self._padded_src_pad

    @classmethod
    def default_parameter_specs(cls) -> dict[str, ParameterSpec]:
        return {
            "gain": ParameterSpec("gain", 1.0, min_value=0.0, max_value=None),
            "position": ParameterSpec(
                "position", 0.0, min_value=0.0, max_value=1.0, unit="ratio"
            ),
            "grain_ms": ParameterSpec(
                "grain_ms", 65.0, min_value=2.0, max_value=1000.0, unit="ms"
            ),
            "density": ParameterSpec(
                "density", 18.0, min_value=0.5, max_value=200.0, unit="grains/s"
            ),
            "spray": ParameterSpec(
                "spray", 0.0, min_value=0.0, max_value=1.0, unit="ratio"
            ),
            "stereo_spread": ParameterSpec(
                "stereo_spread", 0.0, min_value=0.0, max_value=1.0, unit="ratio"
            ),
            "cutoff_hz": ParameterSpec(
                "cutoff_hz",
                SAMPLE_RATE * 0.45,
                min_value=25.0,
                max_value=SAMPLE_RATE * 0.45,
                unit="Hz",
            ),
        }

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        """Return automatable parameter specifications matching render() param_automation hooks."""
        return {
            "gain": ParameterSpec("gain", 1.0, min_value=0.0, max_value=None),
            "position": ParameterSpec(
                "position",
                float(self.position),
                min_value=0.0,
                max_value=1.0,
                description="Normalized source scan position",
            ),
            "grain_ms": ParameterSpec(
                "grain_ms",
                float(self.grain_ms),
                min_value=2.0,
                max_value=None,
                unit="ms",
                description="Grain duration in milliseconds",
            ),
            "density": ParameterSpec(
                "density",
                float(self.density),
                min_value=0.5,
                max_value=None,
                unit="grains/s",
                description="Grain trigger rate per second",
            ),
            "spray": ParameterSpec(
                "spray",
                float(self.spray),
                min_value=0.0,
                max_value=1.0,
                description="Random grain position scatter",
            ),
            "stereo_spread": ParameterSpec(
                "stereo_spread",
                float(self.stereo_spread),
                min_value=0.0,
                max_value=1.0,
                description="Per-grain stereo pan spread",
            ),
            "cutoff_hz": ParameterSpec(
                "cutoff_hz",
                float(self.cutoff_hz)
                if self.cutoff_hz is not None
                else float(SAMPLE_RATE * 0.45),
                min_value=25.0,
                max_value=float(SAMPLE_RATE * 0.45),
                unit="Hz",
                description="Multi-mode filter cutoff frequency",
            ),
        }

    def parameter_defaults(self) -> dict[str, float]:
        """Return effective numeric defaults for automatable GranularSynth parameters."""
        return {
            name: float(spec.default) for name, spec in self.parameter_specs().items()
        }

    def validate(self, *, location: str = "granular_synth") -> list[Any]:
        """Preflight-validate GranularSynth configuration without synthesizing audio."""
        import math

        from vibewhl.core.validation import ValidationIssue

        issues: list[ValidationIssue] = []
        if self.buffer.num_samples <= 0:
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="empty_granular_source",
                    location=f"{location}.buffer",
                    message="GranularSynth source buffer has zero samples.",
                    hint="Provide a non-empty AudioBuffer or audio file.",
                )
            )
        if not (isinstance(self.root_note, int) and 0 <= self.root_note <= 127):
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="invalid_instrument_parameter",
                    location=f"{location}.root_note",
                    message=f"GranularSynth.root_note must be in [0, 127], got {self.root_note!r}.",
                    hint="Set root_note to an integer MIDI note 0..127.",
                )
            )
        for attr, lo, hi, strict_pos in (
            ("grain_ms", 0.0, None, True),
            ("density", 0.0, None, True),
            ("position", 0.0, 1.0, False),
            ("spray", 0.0, None, False),
            ("pitch_jitter", 0.0, None, False),
            ("stereo_spread", 0.0, 1.0, False),
            ("reverse_prob", 0.0, 1.0, False),
            ("attack_s", 0.0, None, False),
            ("decay_s", 0.0, None, False),
            ("sustain", 0.0, 1.0, False),
            ("release_s", 0.0, None, False),
        ):
            val = getattr(self, attr)
            try:
                fv = float(val)
            except (TypeError, ValueError):
                issues.append(
                    ValidationIssue(
                        severity="error",
                        code="invalid_instrument_parameter",
                        location=f"{location}.{attr}",
                        message=f"GranularSynth.{attr} must be numeric, got {val!r}.",
                        hint=f"Set {attr} to a finite number.",
                    )
                )
                continue
            if not math.isfinite(fv):
                issues.append(
                    ValidationIssue(
                        severity="error",
                        code="invalid_instrument_parameter",
                        location=f"{location}.{attr}",
                        message=f"GranularSynth.{attr} must be finite, got {val!r}.",
                        hint=f"Set {attr} to a finite number.",
                    )
                )
                continue
            if strict_pos and fv <= lo:
                issues.append(
                    ValidationIssue(
                        severity="error",
                        code="invalid_instrument_parameter",
                        location=f"{location}.{attr}",
                        message=f"GranularSynth.{attr} must be > {lo}, got {fv}.",
                        hint=f"Set {attr} > {lo}.",
                    )
                )
            elif not strict_pos and fv < lo:
                issues.append(
                    ValidationIssue(
                        severity="error",
                        code="invalid_instrument_parameter",
                        location=f"{location}.{attr}",
                        message=f"GranularSynth.{attr} must be >= {lo}, got {fv}.",
                        hint=f"Set {attr} >= {lo}.",
                    )
                )
            if hi is not None and fv > hi:
                issues.append(
                    ValidationIssue(
                        severity="error",
                        code="invalid_instrument_parameter",
                        location=f"{location}.{attr}",
                        message=f"GranularSynth.{attr} must be <= {hi}, got {fv}.",
                        hint=f"Set {attr} <= {hi}.",
                    )
                )
        return issues

    def inspect(self) -> dict[str, Any]:
        """Return read-only structural metadata for GranularSynth."""
        return {
            "root_note": int(self.root_note),
            "grain_ms": float(self.grain_ms),
            "density": float(self.density),
            "position": float(self.position),
            "scan_rate": float(self.scan_rate),
            "spray": float(self.spray),
            "pitch_jitter": float(self.pitch_jitter),
            "window": str(self.window),
            "stereo_spread": float(self.stereo_spread),
            "filter_type": str(self.filter_type),
            "cutoff_hz": float(self.cutoff_hz) if self.cutoff_hz is not None else None,
            "resonance_db": float(self.resonance_db),
            "attack_s": float(self.attack_s),
            "decay_s": float(self.decay_s),
            "sustain": float(self.sustain),
            "release_s": float(self.release_s),
            "seed": int(self.seed),
            "reverse_prob": float(self.reverse_prob),
            "grain_rate_note": self.grain_rate_note,
            "grain_size_note": self.grain_size_note,
            "lfo1_rate": float(self.lfo1_rate),
            "lfo1_waveform": str(self.lfo1_waveform),
            "lfo2_rate": float(self.lfo2_rate),
            "lfo2_waveform": str(self.lfo2_waveform),
            "mod_route_count": len(self.mod_routes),
            "voice_mode": str(self.voice_mode),
            "glide_ms": float(self.glide_ms),
        }

    def to_preset(
        self, name: str | None = None, *, tags: list[str] | None = None
    ) -> Preset:
        """Serialize this GranularSynth configuration to a lossless ``Preset``."""
        from vibewhl.core.presets import Preset

        if self.source is None:
            raise ValueError(
                "Cannot serialize GranularSynth constructed from an in-memory AudioBuffer without a source path/ID."
            )
        params: dict[str, Any] = {
            "root_note": self.root_note,
            "grain_ms": self.grain_ms,
            "density": self.density,
            "position": self.position,
            "scan_rate": self.scan_rate,
            "spray": self.spray,
            "pitch_jitter": self.pitch_jitter,
            "window": self.window,
            "stereo_spread": self.stereo_spread,
            "filter_type": self.filter_type,
            "resonance_db": self.resonance_db,
            "attack_s": self.attack_s,
            "decay_s": self.decay_s,
            "sustain": self.sustain,
            "release_s": self.release_s,
            "seed": self.seed,
            "reverse_prob": self.reverse_prob,
            "lfo1_rate": self.lfo1_rate,
            "lfo1_waveform": self.lfo1_waveform,
            "lfo2_rate": self.lfo2_rate,
            "lfo2_waveform": self.lfo2_waveform,
            "aux_attack_s": self.aux_attack_s,
            "aux_decay_s": self.aux_decay_s,
            "aux_sustain": self.aux_sustain,
            "aux_release_s": self.aux_release_s,
            "voice_mode": self.voice_mode,
            "glide_ms": self.glide_ms,
        }
        if self.grain_rate_note is not None:
            params["grain_rate_note"] = self.grain_rate_note
        if self.grain_size_note is not None:
            params["grain_size_note"] = self.grain_size_note
        if self.mod_routes:
            from vibewhl.instruments._voice_mod import serialize_mod_routes

            params["mod_routes"] = serialize_mod_routes(self.mod_routes)
        if self.cutoff_hz is not None:
            params["cutoff_hz"] = self.cutoff_hz
        return Preset(
            name=name or Path(self.source).stem,
            kind="granular",
            tags=list(tags or []),
            instrument=self.source,
            params=params,
        )

    @classmethod
    def from_preset(
        cls,
        preset: Preset,
        *,
        allow_external_paths: bool = False,
        allowed_root: str | Path | None = None,
    ) -> GranularSynth:
        """Reconstruct a ``GranularSynth`` from a ``Preset`` preserving all settings."""
        if preset.kind != "granular":
            raise ValueError(
                f"GranularSynth.from_preset() requires kind='granular', got '{preset.kind}'."
            )
        from vibewhl.core.presets import _validate_preset_paths, _validate_preset_source

        _validate_preset_paths(
            preset,
            allow_external_paths=allow_external_paths,
            allowed_root=allowed_root,
        )
        source = preset.instrument
        source_field = "instrument"
        if not source:
            for key in ("path", "sfz_path", "sf2_path", "source"):
                if preset.params.get(key):
                    source = str(preset.params[key])
                    source_field = f"params.{key}"
                    break
        if not source:
            raise ValueError(
                f"Granular preset '{preset.name}' requires `instrument` sample ID/path."
            )
        validated_source, is_bundled = _validate_preset_source(
            source,
            kind=preset.kind,
            preset_name=preset.name,
            field_name=source_field,
            allow_external_paths=allow_external_paths,
            allowed_root=allowed_root,
        )
        granular_params = {
            k: v
            for k, v in preset.params.items()
            if k not in ("path", "sfz_path", "sf2_path", "source")
        }
        if is_bundled:
            buf = _resolve_audio_source(validated_source, allow_filesystem=False)
            inst = cls(buf, **granular_params)
            inst.source = validated_source
            return inst
        return cls(validated_source, **granular_params)

    def _render_voice(
        self,
        *,
        base_semis: float,
        note_n: int,
        voice_n: int,
        start_idx: int,
        rng: np.random.Generator,
        pos_curve: np.ndarray | None,
        grain_ms_curve: np.ndarray | None,
        density_curve: np.ndarray | None,
        spray_curve: np.ndarray | None,
        spread_curve: np.ndarray | None,
        pb_curve: np.ndarray | None,
        cutoff_curve: np.ndarray | None,
        cc74_curve: np.ndarray | None,
        pitch_cache: dict[float, np.ndarray] | None = None,
        src_f64_cache: list[np.ndarray | None] | None = None,
        base_density: float | None = None,
        base_grain_ms: float | None = None,
    ) -> np.ndarray:
        src = self.buffer.data
        src_len = src.shape[1]
        if src_len < 2 or voice_n <= 0:
            return np.zeros((2, max(0, voice_n)), dtype=np.float32)

        eff_base_density = (
            float(base_density) if base_density is not None else self.density
        )
        eff_base_grain_ms = (
            float(base_grain_ms) if base_grain_ms is not None else self.grain_ms
        )

        voice = np.zeros((2, voice_n), dtype=np.float64)
        w_sum = np.zeros(voice_n, dtype=np.float64)
        window_cache: dict[int, np.ndarray] = {}

        # Use studio-grade soxr VHQ resampling once per unique pitch when pitch is constant;
        # fall back to per-grain 32-tap Kaiser-windowed sinc LUT for varying pitch.
        pb_is_constant = True
        const_pb_semis = 0.0
        if pb_curve is not None and pb_curve.size > 0:
            pb_min = float(np.min(pb_curve))
            pb_max = float(np.max(pb_curve))
            if (pb_max - pb_min) < 1e-4:
                const_pb_semis = pb_min
            else:
                pb_is_constant = False

        use_constant_pitch = self.pitch_jitter <= 1e-6 and pb_is_constant
        pitched_src: np.ndarray | None = None
        self._ensure_source_caches_valid()
        if use_constant_pitch:
            total_semis = base_semis + const_pb_semis
            pitch_key = round(total_semis, 6)
            if pitch_cache is not None:
                pitched_src = pitch_cache.get(pitch_key)
                if pitched_src is None:
                    pitched_src = _pitch_resample_padded(src, total_semis)
                    pitch_cache[pitch_key] = pitched_src
            else:
                pitched_src = self._pitch_cache.get(pitch_key)
                if pitched_src is not None:
                    self._pitch_cache.move_to_end(pitch_key)
                else:
                    pitched_src = _pitch_resample_padded(src, total_semis)
                    self._pitch_cache[pitch_key] = pitched_src
                    self._pitch_cache.move_to_end(pitch_key)
                    while len(self._pitch_cache) > _GRANULAR_PITCH_CACHE_MAXSIZE:
                        self._pitch_cache.popitem(last=False)

        padded_src_cl: np.ndarray | None = None
        padded_src_pad: int = 0
        if not use_constant_pitch:
            padded_src_cl, padded_src_pad = self._get_padded_source_cl()
        _ = src_f64_cache  # retained in signature for backwards compatibility

        t_pos = 0.0
        while t_pos < voice_n:
            idx_local = min(int(t_pos), voice_n - 1)
            idx_global = start_idx + idx_local

            cur_grain_ms = (
                max(2.0, float(grain_ms_curve[idx_local]))
                if grain_ms_curve is not None
                else eff_base_grain_ms
            )
            cur_density = (
                max(0.5, float(density_curve[idx_local]))
                if density_curve is not None
                else eff_base_density
            )
            cur_spray = (
                float(np.clip(spray_curve[idx_local], 0.0, 1.0))
                if spray_curve is not None
                else self.spray
            )
            cur_spread = (
                float(np.clip(spread_curve[idx_local], 0.0, 1.0))
                if spread_curve is not None
                else self.stereo_spread
            )

            # Determine scan position in [0, 1]
            if pos_curve is not None:
                base_pos = float(pos_curve[idx_local])
            else:
                elapsed_s = idx_local / float(SAMPLE_RATE)
                base_pos = self.position + self.scan_rate * elapsed_s
            if cur_spray > 1e-6:
                base_pos += float(rng.uniform(-cur_spray, cur_spray))
            norm_pos = float(np.clip(base_pos, 0.0, 1.0))

            grain_out_len = max(8, round(cur_grain_ms * 0.001 * SAMPLE_RATE))

            if pitched_src is not None:
                pitched_len = pitched_src.shape[1]
                eff_len = min(grain_out_len, pitched_len)
                is_truncated = eff_len < grain_out_len
                if eff_len not in window_cache:
                    window_cache[eff_len] = _make_grain_window(eff_len, self.window)
                win = window_cache[eff_len]

                max_p_start = max(0, pitched_len - eff_len)
                p_start = min(max_p_start, round(norm_pos * max_p_start))
                raw_l = pitched_src[0, p_start : p_start + eff_len]
                raw_r = pitched_src[1, p_start : p_start + eff_len]
                if self.reverse_prob > 1e-6 and float(rng.random()) < self.reverse_prob:
                    raw_l = raw_l[::-1]
                    raw_r = raw_r[::-1]
                g_l = raw_l * win
                g_r = raw_r * win
            else:
                # Pitch ratio for this grain (varying via pitch_jitter or pb_curve)
                grain_semis = base_semis
                if pb_curve is not None:
                    grain_semis += float(pb_curve[idx_local])
                if self.pitch_jitter > 1e-6:
                    grain_semis += float(
                        rng.uniform(-self.pitch_jitter, self.pitch_jitter)
                    )
                pitch_ratio = float(2.0 ** (grain_semis / 12.0))

                avail_out_len = max(2, math.floor((src_len - 1) / pitch_ratio) + 1)
                eff_len = min(grain_out_len, avail_out_len)
                is_truncated = eff_len < grain_out_len
                if eff_len not in window_cache:
                    window_cache[eff_len] = _make_grain_window(eff_len, self.window)
                win = window_cache[eff_len]

                src_span = max(0.0, (eff_len - 1) * pitch_ratio)
                max_src_start = max(0.0, float(src_len - 1) - src_span)
                src_start = norm_pos * max_src_start

                assert padded_src_cl is not None
                grain = _soxr_resample_grain(
                    padded_src_cl,
                    padded_src_pad,
                    src_len,
                    src_start,
                    eff_len,
                    pitch_ratio,
                )
                raw_l = grain[0]
                raw_r = grain[1]
                if self.reverse_prob > 1e-6 and float(rng.random()) < self.reverse_prob:
                    raw_l = raw_l[::-1]
                    raw_r = raw_r[::-1]
                g_l = raw_l * win
                g_r = raw_r * win

            # Per-grain stereo spread pan
            if cur_spread > 1e-4:
                pan = float(rng.uniform(-cur_spread, cur_spread))
                angle = (pan + 1.0) * (np.pi / 4.0)
                gl_gain = float(np.cos(angle)) * math.sqrt(2.0)
                gr_gain = float(np.sin(angle)) * math.sqrt(2.0)
                g_l = g_l * gl_gain
                g_r = g_r * gr_gain

            out_start = idx_local
            out_end = min(voice_n, out_start + eff_len)
            take = out_end - out_start
            if take > 0:
                voice[0, out_start:out_end] += g_l[:take]
                voice[1, out_start:out_end] += g_r[:take]
                if is_truncated:
                    w_sum[out_start:out_end] += 1.0
                else:
                    w_sum[out_start:out_end] += win[:take]

            # Advance to next grain onset (with slight deterministic jitter when spray > 0)
            hop = float(SAMPLE_RATE) / cur_density
            if cur_spray > 1e-6:
                hop *= float(
                    rng.uniform(1.0 - 0.15 * cur_spray, 1.0 + 0.15 * cur_spray)
                )
            t_pos += max(4.0, hop)
            _ = idx_global  # keep reference clear

        # Per-sample OLA window-sum normalization with smooth floor threshold
        norm = np.sqrt(w_sum * w_sum + _OLA_WEIGHT_FLOOR * _OLA_WEIGHT_FLOOR)
        voice_f32 = (voice / norm[np.newaxis, :]).astype(np.float32)

        # Apply ADSR amplitude envelope
        env = _adsr_envelope(
            voice_n,
            note_n,
            self.attack_s,
            self.decay_s,
            self.sustain,
            self.release_s,
        )
        voice_f32 *= env[np.newaxis, :]

        # Apply optional multi-mode filter (static, automated, or CC74-modulated)
        has_cutoff_auto = cutoff_curve is not None
        has_cc74 = cc74_curve is not None
        if self.cutoff_hz is not None or has_cutoff_auto or has_cc74:
            if has_cutoff_auto and cutoff_curve is not None:
                fc_curve = cutoff_curve.astype(np.float64).copy()
            else:
                base_fc = self.cutoff_hz if self.cutoff_hz is not None else 18000.0
                fc_curve = np.full(voice_n, base_fc, dtype=np.float64)
            if has_cc74 and cc74_curve is not None:
                # Map CC74 (0..1, centered at 0.5) to ±2 octaves
                fc_curve = fc_curve * np.power(
                    2.0, (cc74_curve.astype(np.float64) - 0.5) * 4.0
                )
            fc_curve = np.clip(fc_curve, 25.0, SAMPLE_RATE * 0.45)
            voice_f32 = _apply_sfz_filter(
                voice_f32,
                fil_type=self.filter_type,
                cutoff_hz=float(fc_curve[0]),
                resonance_db=self.resonance_db,
                cutoff_curve_hz=fc_curve,
            )

        return voice_f32

    def render(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: float | None = None,
        duration_seconds: float | None = None,
        tail_seconds: float = 0.0,
        cc_events: Sequence[CCEvent] | None = None,
        pitch_bends: Sequence[PitchBendEvent] | None = None,
        param_automation: Mapping[str, Any] | None = None,
        tuning: Any | None = None,
        seed: int | None = None,
    ) -> AudioBuffer:
        """Render polyphonic granular synthesis for `notes` to a canonical stereo AudioBuffer."""
        tl, total_samples = resolve_render_timeline(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            release_seconds=self.release_s,
        )
        if total_samples <= 0 or self.buffer.num_samples < 2:
            return AudioBuffer.silence(max(0, total_samples))

        auto = self._evaluate_param_automation(
            param_automation,
            tl,
            total_samples,
            aliases={"scan_position": "position", "cutoff": "cutoff_hz"},
        )
        pos_full = auto.get("position")
        grain_ms_full = auto.get("grain_ms")
        density_full = auto.get("density")
        spray_full = auto.get("spray")
        spread_full = auto.get("stereo_spread")
        cutoff_full = auto.get("cutoff_hz")

        midi_cache = ChannelMidiCache(cc_events, pitch_bends, tl, total_samples)

        from vibewhl.instruments._voice_mod import (
            allocate_voices,
            build_glide_semitones_ms,
            compute_tempo_synced_grain_params,
            evaluate_voice_mod_matrix,
        )

        sync_density, sync_grain_ms = compute_tempo_synced_grain_params(
            tl,
            grain_rate_note=self.grain_rate_note,
            grain_size_note=self.grain_size_note,
            default_density=self.density,
            default_grain_ms=self.grain_ms,
        )
        allocated = allocate_voices(
            notes, voice_mode=self.voice_mode, glide_ms=self.glide_ms
        )

        render_seed = self.seed if seed is None else int(seed)
        rng = np.random.default_rng(render_seed)
        out = np.zeros((2, total_samples), dtype=np.float32)
        rel_n = round(self.release_s * SAMPLE_RATE)

        for note, prev_pitch_alloc, _is_tie in allocated:
            start_idx = tl.beats_to_samples(note.start_beat)
            if start_idx >= total_samples:
                continue
            ch = int(note.channel)
            end_idx = tl.beats_to_samples(note.start_beat + note.duration_beats)
            sustain_downs, sustain_ups = midi_cache.sustain(ch)
            end_idx = extend_for_sustain(
                end_idx, sustain_downs, sustain_ups, total_samples
            )
            note_n = max(1, end_idx - start_idx)
            voice_n = min(note_n + rel_n, total_samples - start_idx)
            if voice_n <= 0:
                continue

            if tuning is not None or abs(note.fine_pitch_cents) > 1e-4:
                target_hz = resolve_note_hz(note.pitch, note.fine_pitch_cents, tuning)
                base_semis = hz_to_semitone_offset(target_hz, self.root_note)
            else:
                base_semis = float(note.pitch - self.root_note)

            # CC1 modulates scan position per channel when no explicit position automation is given
            cc1_ch = midi_cache.cc1(ch)
            eff_pos_full = pos_full if pos_full is not None else cc1_ch
            cc74_full = midi_cache.cc74(ch)
            cc11_full = midi_cache.cc11(ch)
            pb_ch, _ = midi_cache.pitch_bend(ch)
            pb_seg = (
                pb_ch[start_idx : start_idx + voice_n].copy()
                if pb_ch is not None
                else None
            )
            (
                expr_pb,
                expr_timbre,
                expr_pres,
                mod_x_off,
                mod_y_off,
            ) = build_note_expression_curves(
                note,
                prev_pitch=prev_pitch_alloc,
                start_idx=start_idx,
                voice_len=voice_n,
                tl=tl,
            )
            if expr_pb is not None:
                pb_seg = expr_pb if pb_seg is None else (pb_seg + expr_pb)
            elif prev_pitch_alloc is not None and self.glide_ms > 1e-3:
                g_curve = build_glide_semitones_ms(
                    prev_pitch_alloc, float(note.pitch), self.glide_ms, voice_n
                )
                if g_curve is not None:
                    pb_seg = g_curve if pb_seg is None else (pb_seg + g_curve)

            v_pos_curve = (
                eff_pos_full[start_idx : start_idx + voice_n].copy()
                if eff_pos_full is not None
                else None
            )
            v_grain_ms_curve = (
                grain_ms_full[start_idx : start_idx + voice_n].copy()
                if grain_ms_full is not None
                else None
            )
            v_density_curve = (
                density_full[start_idx : start_idx + voice_n].copy()
                if density_full is not None
                else None
            )
            v_spray_curve = (
                spray_full[start_idx : start_idx + voice_n].copy()
                if spray_full is not None
                else None
            )
            v_cutoff_curve = (
                cutoff_full[start_idx : start_idx + voice_n].copy()
                if cutoff_full is not None
                else None
            )
            v_amp_mod: np.ndarray | None = None
            v_pan_mod: np.ndarray | None = None
            if self.mod_routes:
                mods = evaluate_voice_mod_matrix(
                    self.mod_routes,
                    num_samples=voice_n,
                    note_n=note_n,
                    velocity=float(np.clip(note.velocity, 1, 127)) / 127.0,
                    pitch_midi=int(note.pitch),
                    lfo1_rate=self.lfo1_rate,
                    lfo1_waveform=self.lfo1_waveform,
                    lfo2_rate=self.lfo2_rate,
                    lfo2_waveform=self.lfo2_waveform,
                    aux_attack_s=self.aux_attack_s,
                    aux_decay_s=self.aux_decay_s,
                    aux_sustain=self.aux_sustain,
                    aux_release_s=self.aux_release_s,
                    pressure_curve=expr_pres,
                    timbre_curve=expr_timbre,
                    cc1_curve=cc1_ch[start_idx : start_idx + voice_n]
                    if cc1_ch is not None
                    else None,
                    cc74_curve=cc74_full[start_idx : start_idx + voice_n]
                    if cc74_full is not None
                    else None,
                    cc11_curve=cc11_full[start_idx : start_idx + voice_n]
                    if cc11_full is not None
                    else None,
                    seed=render_seed,
                )
                if "position" in mods:
                    base_p = (
                        v_pos_curve
                        if v_pos_curve is not None
                        else np.full(voice_n, self.position, dtype=np.float32)
                    )
                    v_pos_curve = np.clip(base_p + mods["position"], 0.0, 1.0)
                if "grain_ms" in mods or "grain_size" in mods:
                    gm_m = mods.get("grain_ms", mods.get("grain_size"))
                    assert gm_m is not None
                    base_gm = (
                        v_grain_ms_curve
                        if v_grain_ms_curve is not None
                        else np.full(voice_n, sync_grain_ms, dtype=np.float32)
                    )
                    v_grain_ms_curve = np.clip(
                        base_gm * np.power(2.0, gm_m.astype(np.float64)), 2.0, 1000.0
                    ).astype(np.float32)
                if "density" in mods:
                    base_d = (
                        v_density_curve
                        if v_density_curve is not None
                        else np.full(voice_n, sync_density, dtype=np.float32)
                    )
                    v_density_curve = np.clip(
                        base_d * np.power(2.0, mods["density"].astype(np.float64)),
                        0.5,
                        200.0,
                    ).astype(np.float32)
                if "spray" in mods:
                    base_sp = (
                        v_spray_curve
                        if v_spray_curve is not None
                        else np.full(voice_n, self.spray, dtype=np.float32)
                    )
                    v_spray_curve = np.clip(base_sp + mods["spray"], 0.0, 1.0)
                if "pitch" in mods:
                    p_semi = mods["pitch"] * np.float32(12.0)
                    pb_seg = p_semi if pb_seg is None else (pb_seg + p_semi)
                if "cutoff" in mods:
                    base_c = (
                        v_cutoff_curve
                        if v_cutoff_curve is not None
                        else np.full(
                            voice_n,
                            self.cutoff_hz if self.cutoff_hz is not None else 12000.0,
                            dtype=np.float32,
                        )
                    )
                    v_cutoff_curve = np.clip(
                        base_c * np.power(2.0, mods["cutoff"].astype(np.float64) * 3.0),
                        25.0,
                        SAMPLE_RATE * 0.45,
                    ).astype(np.float32)
                v_amp_mod = mods.get("amp", mods.get("level"))
                v_pan_mod = mods.get("pan")

            voice = self._render_voice(
                base_semis=base_semis,
                note_n=note_n,
                voice_n=voice_n,
                start_idx=start_idx,
                rng=rng,
                pos_curve=v_pos_curve,
                grain_ms_curve=v_grain_ms_curve,
                density_curve=v_density_curve,
                spray_curve=v_spray_curve,
                spread_curve=(
                    spread_full[start_idx : start_idx + voice_n]
                    if spread_full is not None
                    else None
                ),
                pb_curve=pb_seg,
                cutoff_curve=v_cutoff_curve,
                cc74_curve=(
                    cc74_full[start_idx : start_idx + voice_n]
                    if cc74_full is not None
                    else None
                ),
                base_density=sync_density,
                base_grain_ms=sync_grain_ms,
            )

            vel_gain = float(np.clip(note.velocity, 1, 127)) / 127.0
            voice *= vel_gain
            if v_amp_mod is not None:
                voice *= np.clip(1.0 + v_amp_mod, 0.0, 2.5)[np.newaxis, :]
            voice = apply_note_expression_post(
                voice,
                timbre_curve=expr_timbre,
                pressure_curve=expr_pres,
                mod_x_offset=mod_x_off,
                mod_y_offset=mod_y_off,
                resample_pitch=False,
            )
            if cc11_full is not None:
                voice *= cc11_full[start_idx : start_idx + voice_n][np.newaxis, :]
            if v_pan_mod is not None:
                p_arr = np.clip(float(note.pan) + v_pan_mod, -1.0, 1.0)
                angle_arr = (p_arr + 1.0) * (np.pi / 4.0)
                voice[0] *= np.cos(angle_arr) * np.float32(math.sqrt(2.0))
                voice[1] *= np.sin(angle_arr) * np.float32(math.sqrt(2.0))
            elif abs(note.pan) > 1e-3:
                p_norm = float(np.clip(note.pan, -1.0, 1.0))
                angle = (p_norm + 1.0) * (np.pi / 4.0)
                voice[0] *= float(np.cos(angle)) * math.sqrt(2.0)
                voice[1] *= float(np.sin(angle)) * math.sqrt(2.0)

            out[:, start_idx : start_idx + voice_n] += voice

        if "gain" in auto:
            out = (out * auto["gain"][np.newaxis, :]).astype(np.float32)

        # 4x oversampled soft-knee ceiling for dense polyphonic grain clouds
        peak = float(np.max(np.abs(out))) if out.size else 0.0
        if peak > 0.8:
            out = oversampled_process(
                out, _soft_knee_ceiling, oversample=4, frames_first=True
            ).astype(np.float32)
            post_peak = float(np.max(np.abs(out)))
            if post_peak > 1.0:
                out *= np.float32(1.0 / post_peak)

        return AudioBuffer(out.astype(np.float32))

    def iter_assets(self) -> Iterator[AssetReference]:
        """Yield external filesystem audio source when this synth is file-backed."""
        src = getattr(self, "source", None)
        if isinstance(src, (str, Path)) and looks_like_filesystem_path(src):
            resolved = resolve_asset_path(
                src,
                asset_type="audio",
                source_surface="GranularSynth",
                must_exist=False,
            )
            yield AssetReference(
                original_path=str(src),
                asset_type="audio",
                source_surface="GranularSynth",
                resolved_path=resolved,
            )
