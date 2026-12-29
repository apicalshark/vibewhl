"""Clean-room Aquanode synthesizer suite (11 deterministic pure-Python/NumPy/SciPy instruments).

All instruments inherit from :class:`ExpressiveInstrumentMixin`, conform to
:class:`InstrumentProtocol`, and return canonical ``AudioBuffer`` instances of shape
``(2, N)``, dtype ``float32``, sample rate ``48000`` Hz with zero external plugin binaries
and zero Faust JIT overhead.
"""

from __future__ import annotations

import base64
import copy
import functools
import inspect
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import numpy as np

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.dsp import _rbj_lowpass_sos, adsr_envelope
from vibewhl.core.errors import ParameterValidationError
from vibewhl.core.timeline import CCEvent, NoteEvent, PitchBendEvent, Timeline
from vibewhl.instruments._tuning import resolve_note_hz
from vibewhl.instruments._wavetable_bank import WavetableBank
from vibewhl.instruments.aquanode_presets import (
    AlphaPreset,
    DX7Operator,
    DX7Patch,
    load_alpha_fxp,
    load_dx7_bank,
    load_vital_preset,
    vital_preset_to_synth_config,
)
from vibewhl.instruments.protocol import (
    ChannelMidiCache,
    ExpressiveInstrumentMixin,
    ParameterSpec,
    note_duration_seconds,
    note_gate_samples,
    resolve_render_timeline,
)

# ------------------------------------------------------------------ Shared DSP helpers


def _adsr(
    n_samples: int,
    gate_samples: int,
    attack_s: float,
    decay_s: float,
    sustain: float,
    release_s: float,
) -> np.ndarray:
    if n_samples <= 0:
        return np.zeros(0, dtype=np.float32)
    env = adsr_envelope(
        n_samples,
        max(1, int(gate_samples)),
        attack_s=max(0.001, float(attack_s)),
        decay_s=max(0.001, float(decay_s)),
        sustain=float(np.clip(sustain, 0.0, 1.0)),
        release_s=max(0.002, float(release_s)),
    )
    return env.astype(np.float32, copy=False)


def _chunked_stereo_rbj_lowpass(
    stereo: np.ndarray,
    *,
    cutoff_hz: float,
    resonance: float = 0.05,
    poles: int = 4,
    chunk_size: int = 32768,
) -> np.ndarray:
    """Apply 2- or 4-pole RBJ lowpass to ``(2, N)`` float32 stereo in chunks with float64 ``zi``."""
    arr = np.asarray(stereo, dtype=np.float32)
    n = arr.shape[1]
    if n < 8:
        return arr
    fc = float(np.clip(cutoff_hz, 35.0, SAMPLE_RATE * 0.44))
    if fc >= SAMPLE_RATE * 0.43 and resonance <= 0.05:
        return arr
    q = float(0.65 + 7.5 * (np.clip(resonance, 0.0, 0.95) ** 1.6))
    sos1 = _rbj_lowpass_sos(fc, q)
    if poles >= 4:
        sos2 = _rbj_lowpass_sos(fc, max(0.707, q * 0.65))
        sos = np.vstack([sos1, sos2])
    else:
        sos = sos1
    from scipy import signal

    zi = np.zeros((sos.shape[0], arr.shape[0], 2), dtype=np.float64)
    out = np.empty_like(arr, dtype=np.float32)
    step = max(256, int(chunk_size))
    for start in range(0, n, step):
        end = min(n, start + step)
        y_blk, zi = signal.sosfilt(
            sos, arr[:, start:end].astype(np.float64), axis=1, zi=zi
        )
        out[:, start:end] = y_blk.astype(np.float32)
    return out


def _apply_stereo_chorus(
    stereo: np.ndarray,
    *,
    rate_hz: float = 0.65,
    depth_ms: float = 4.5,
    mix: float = 0.3,
) -> np.ndarray:
    """Clean-room stereo BBD-style modulated delay chorus on ``(2, N)`` float32 audio."""
    arr = np.asarray(stereo, dtype=np.float32)
    wet_mix = float(np.clip(mix, 0.0, 1.0))
    n = arr.shape[1]
    if wet_mix <= 1e-4 or n < 16:
        return arr
    base_delay = 0.012 * float(SAMPLE_RATE)
    depth_samp = float(np.clip(depth_ms, 0.2, 20.0)) * 0.001 * float(SAMPLE_RATE)
    omega = 2.0 * math.pi * float(rate_hz) / float(SAMPLE_RATE)
    dry_gain = np.float32(1.0 - 0.5 * wet_mix)
    wet_gain = np.float32(wet_mix)
    max_idx = float(n - 1)
    out = np.empty((2, n), dtype=np.float32)
    chunk = 32768
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        idx = np.arange(start, end, dtype=np.float64)
        phase = omega * idx
        pos_l = np.clip(idx - (base_delay + depth_samp * np.sin(phase)), 0.0, max_idx)
        pos_r = np.clip(idx - (base_delay + depth_samp * np.cos(phase)), 0.0, max_idx)
        i0_l = pos_l.astype(np.intp)
        i1_l = np.minimum(i0_l + 1, n - 1)
        frac_l = (pos_l - i0_l).astype(np.float32)
        wet_l = arr[0, i0_l] + frac_l * (arr[0, i1_l] - arr[0, i0_l])
        i0_r = pos_r.astype(np.intp)
        i1_r = np.minimum(i0_r + 1, n - 1)
        frac_r = (pos_r - i0_r).astype(np.float32)
        wet_r = arr[1, i0_r] + frac_r * (arr[1, i1_r] - arr[1, i0_r])
        out[0, start:end] = dry_gain * arr[0, start:end] + wet_gain * wet_l
        out[1, start:end] = dry_gain * arr[1, start:end] + wet_gain * wet_r
    return out


def _sosfilt(sos: np.ndarray, x: np.ndarray, *, axis: int = 1) -> np.ndarray:
    """Apply scipy.signal.sosfilt lazily so module import does not pull in scipy."""
    arr = np.asarray(x)
    if arr.size == 0:
        return np.asarray(arr, dtype=np.float64).copy()
    if arr.ndim > 0:
        norm_axis = axis + arr.ndim if axis < 0 else axis
        if 0 <= norm_axis < arr.ndim and arr.shape[norm_axis] == 0:
            return np.asarray(arr, dtype=np.float64).copy()
    from scipy import signal

    return np.asarray(signal.sosfilt(sos, arr, axis=axis))


_DC_BLOCK_SOS_20HZ: np.ndarray | None = None


def _get_dc_block_sos_20hz() -> np.ndarray:
    global _DC_BLOCK_SOS_20HZ
    if _DC_BLOCK_SOS_20HZ is None:
        from scipy import signal

        _DC_BLOCK_SOS_20HZ = signal.butter(
            2, 20.0 / (0.5 * SAMPLE_RATE), btype="highpass", output="sos"
        )
    return _DC_BLOCK_SOS_20HZ


def _polyblep_2nd(t: np.ndarray, dt: np.ndarray | float) -> np.ndarray:
    """2nd-order polynomial band-limited step (PolyBLEP) residual."""
    dt_arr = np.maximum(np.asarray(dt, dtype=np.float64), 1e-9)
    blep = np.zeros_like(t, dtype=np.float64)
    is_scalar = dt_arr.ndim == 0
    m1 = t < dt_arr
    if np.any(m1):
        d = dt_arr if is_scalar else dt_arr[m1]
        x = t[m1] / d
        blep[m1] = x + x - x * x - 1.0
    m2 = t > (1.0 - dt_arr)
    if np.any(m2):
        d = dt_arr if is_scalar else dt_arr[m2]
        x = (t[m2] - 1.0) / d
        blep[m2] = x * x + x + x + 1.0
    return blep


def _apply_liquid_lowpass(
    stereo: np.ndarray,
    cutoff_hz: float,
    resonance: float,
    *,
    poles: int = 4,
    drive: float = 1.0,
) -> np.ndarray:
    """Apply a smooth 2-pole or 4-pole resonant lowpass filter with optional oversampled saturation."""
    n = stereo.shape[1]
    if n < 8:
        return stereo
    fc = float(np.clip(cutoff_hz, 35.0, SAMPLE_RATE * 0.44))
    if fc >= SAMPLE_RATE * 0.43 and resonance <= 0.05 and drive <= 1.01:
        return stereo
    q = float(0.65 + 7.5 * (np.clip(resonance, 0.0, 0.95) ** 1.6))
    sos = _rbj_lowpass_sos(fc, q)
    y = _sosfilt(sos, stereo.astype(np.float64), axis=1)
    if drive > 1.01:
        from vibewhl.core.dsp import oversampled_process

        drv = np.float32(drive)
        inv_t = np.float32(1.0 / math.tanh(float(drive)))
        y = oversampled_process(
            y.astype(np.float32),
            lambda s: (np.tanh(s * drv) * inv_t).astype(np.float32),
            oversample=4,
            sample_rate=SAMPLE_RATE,
            quality="MQ",
            frames_first=True,
            chunk_size=65536,
        ).astype(np.float64)
    if poles >= 4:
        sos2 = _rbj_lowpass_sos(fc, max(0.707, q * 0.65))
        y = _sosfilt(sos2, y, axis=1)
    return y.astype(np.float32)


def _soft_limit_stereo(stereo: np.ndarray, *, ceiling: float = 0.92) -> AudioBuffer:
    """Sanitize NaNs/Infs and transparently bound peaks within ``[-ceiling, +ceiling]``."""
    arr = np.nan_to_num(
        np.asarray(stereo, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0
    )
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=0)
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    ceil = float(ceiling)
    if peak > ceil and arr.shape[1] > 0:
        from scipy.ndimage import maximum_filter1d

        from vibewhl.core.dsp import asymmetric_smooth_axis1

        link_peak = np.maximum(np.abs(arr[0]), np.abs(arr[1])).astype(np.float64)
        la_samples = max(1, round(0.0015 * float(SAMPLE_RATE)))
        la_peak = maximum_filter1d(link_peak, size=la_samples, mode="nearest")
        a_att = math.exp(-1.0 / max(1.0, 0.0005 * float(SAMPLE_RATE)))
        a_rel = math.exp(-1.0 / max(1.0, 0.045 * float(SAMPLE_RATE)))
        env = asymmetric_smooth_axis1(la_peak[np.newaxis, :], a_att, a_rel)[0]
        # Ensure envelope covers instantaneous peaks so hard clip is rarely touched
        env = np.maximum(env, link_peak)
        gain = np.where(env > ceil, ceil / np.maximum(env, 1e-9), 1.0)
        arr = np.clip(arr.astype(np.float64) * gain[np.newaxis, :], -ceil, ceil).astype(
            np.float32
        )
    return AudioBuffer(arr.astype(np.float32, copy=False), sample_rate=SAMPLE_RATE)


def _pan_gains(pan: float) -> tuple[float, float]:
    angle = (float(np.clip(pan, -1.0, 1.0)) + 1.0) * 0.25 * math.pi
    return math.cos(angle), math.sin(angle)


def _osc_wave(phase_rad: np.ndarray, waveform: str) -> np.ndarray:
    """Evaluate a band-limited (2nd-order PolyBLEP) oscillator waveform from phase in radians."""
    wf = waveform.lower()
    if wf == "sine":
        return np.sin(phase_rad)
    frac = np.remainder(phase_rad / (2.0 * np.pi), 1.0)
    if wf in ("tri", "triangle"):
        return 1.0 - 4.0 * np.abs(frac - 0.5)
    if phase_rad.size > 1:
        dphi = np.diff(phase_rad, prepend=phase_rad[0] - (phase_rad[1] - phase_rad[0]))
        dt = np.clip(np.abs(dphi) / (2.0 * np.pi), 1e-6, 0.49)
    else:
        dt = np.full_like(frac, 1e-3, dtype=np.float64)
    if wf == "saw":
        return (2.0 * frac - 1.0) - _polyblep_2nd(frac, dt)
    if wf == "square":
        return (
            np.where(frac < 0.5, 1.0, -1.0)
            + _polyblep_2nd(frac, dt)
            - _polyblep_2nd(np.remainder(frac + 0.5, 1.0), dt)
        )
    return np.sin(phase_rad)


def _mix_voice(
    out: np.ndarray,
    voice: np.ndarray,
    start_idx: int,
    pan: float = 0.0,
) -> None:
    total = out.shape[1]
    if start_idx >= total or voice.size == 0:
        return
    if voice.ndim == 1:
        gl, gr = _pan_gains(pan)
        end_idx = min(total, start_idx + voice.shape[0])
        seg = voice[: end_idx - start_idx]
        out[0, start_idx:end_idx] += (seg * gl).astype(np.float32)
        out[1, start_idx:end_idx] += (seg * gr).astype(np.float32)
    else:
        end_idx = min(total, start_idx + voice.shape[1])
        seg = voice[:, : end_idx - start_idx]
        out[:, start_idx:end_idx] += seg.astype(np.float32)


_STUDIO_INSTRUMENT_CLASSES: dict[str, type[_AquanodeBaseSynth]] = {}

_STUDIO_SOURCE_PARAM_NAMES: frozenset[str] = frozenset(
    {"source", "sample", "samples", "layers", "wavetable_bank"}
)


def _to_json_safe_value(value: Any) -> Any:
    """Convert a Python/NumPy attribute into a JSON-safe preset payload value."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, DX7Patch):
        return {
            "__dx7_patch__": {
                "name": str(value.name),
                "algorithm": int(value.algorithm),
                "feedback": int(value.feedback),
                "operators": [asdict(op) for op in value.operators],
            }
        }
    if isinstance(value, np.ndarray):
        return {
            "__ndarray__": value.tolist(),
            "dtype": str(value.dtype),
        }
    if isinstance(value, (bytes, bytearray)):
        return {
            "__bytes_b64__": base64.b64encode(bytes(value)).decode("ascii"),
        }
    if isinstance(value, (list, tuple)):
        return [_to_json_safe_value(item) for item in value]
    if isinstance(value, Mapping):
        return {str(k): _to_json_safe_value(v) for k, v in value.items()}
    return None


_MAX_ADAPTIVE_MOD_WINDOWS: int = 48


def _select_adaptive_window_count(
    curves: Mapping[str, np.ndarray],
    total_samples: int,
) -> int:
    """Choose a deterministic, anti-aliased control-rate window count for studio modulation."""
    if total_samples < 512:
        return 2
    max_wins = min(_MAX_ADAPTIVE_MOD_WINDOWS, max(2, total_samples // 256))
    step = max(1, total_samples // 2048)
    max_crossings = 0
    for curve in curves.values():
        if curve.size < 2:
            continue
        sub = curve[::step]
        lo = float(np.min(sub))
        hi = float(np.max(sub))
        ptp = hi - lo
        if ptp <= 1e-6:
            continue
        mid_val = 0.5 * (lo + hi)
        crossings = int(np.count_nonzero(np.diff(sub >= mid_val)))
        max_crossings = max(max_crossings, crossings)

    # At least 8 windows for smooth ramps on >= 4096-sample clips, scaling with
    # half-cycle crossing density (odd count avoids phase-locking on periodic LFOs).
    base_wins = 8 if total_samples >= 4096 else 4
    desired = max(base_wins, max_crossings * 3 + 1)
    n_wins = min(max_wins, desired)
    if n_wins >= 4 and n_wins % 2 == 0 and n_wins < max_wins:
        n_wins += 1

    # Anti-aliasing safeguard: if midpoint sampling accidentally lands on flat
    # zero-crossings for any varying curve, bump window count by 1.
    for _ in range(3):
        edges = np.linspace(0, total_samples, n_wins + 1, dtype=np.int64)
        mids = np.minimum(total_samples - 1, (edges[:-1] + edges[1:]) // 2)
        aliased = False
        for curve in curves.values():
            ptp = float(np.max(curve) - np.min(curve))
            if ptp <= 1e-6:
                continue
            sampled = curve[mids]
            if float(np.max(sampled) - np.min(sampled)) < 0.1 * ptp:
                aliased = True
                break
        if not aliased:
            break
        n_wins = n_wins + 1 if n_wins < max_wins else max(2, n_wins - 1)

    return max(2, int(n_wins))


def _wrap_studio_render(
    raw_render: Callable[..., AudioBuffer],
) -> Callable[..., AudioBuffer]:
    """Wrap a studio instrument ``render()`` with shared expressive automation & pitch-bend handling.

    When ``pitch_bends`` and ``param_automation`` are absent/empty, calls ``raw_render``
    directly with zero overhead for bit-identical baseline output.
    """

    @functools.wraps(raw_render)
    def _wrapped(
        self: _AquanodeBaseSynth,
        notes: Sequence[NoteEvent],
        *args: Any,
        **kwargs: Any,
    ) -> AudioBuffer:
        pitch_bends = kwargs.get("pitch_bends")
        param_automation = kwargs.get("param_automation")
        has_pb = bool(pitch_bends) and self.render_capabilities().get(
            "pitch_bends", True
        )
        has_pa = bool(param_automation) and self.render_capabilities().get(
            "param_automation", True
        )
        if not has_pb and not has_pa:
            return raw_render(self, notes, *args, **kwargs)

        timeline = kwargs.get("timeline")
        duration_beats = kwargs.get("duration_beats")
        duration_seconds = kwargs.get("duration_seconds")
        tail_seconds = float(kwargs.get("tail_seconds", 0.0))
        cc_events = kwargs.get("cc_events")
        rel = getattr(self, "release_s", getattr(self, "_default_release_s", 0.35))
        tl, total_samples = resolve_render_timeline(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            release_seconds=float(rel),
            cc_events=cc_events,
        )

        # Strip param_automation & pitch_bends for raw_render calls to prevent double work
        inner_kwargs = dict(kwargs)
        inner_kwargs["param_automation"] = None
        inner_kwargs["pitch_bends"] = None

        curves: dict[str, np.ndarray] = (
            self._evaluate_param_automation(param_automation, tl, total_samples)
            if has_pa and total_samples > 0
            else {}
        )

        # Opt-in native modulation hook on _AquanodeBaseSynth subclasses
        if (
            type(self)._render_modulated is not _AquanodeBaseSynth._render_modulated
            and total_samples > 0
        ):
            mod_kwargs = {
                k: v
                for k, v in inner_kwargs.items()
                if k not in ("timeline", "pitch_bends", "param_automation")
            }
            native_buf = self._render_modulated(
                notes,
                curves=curves,
                pitch_bends=pitch_bends if has_pb else None,
                timeline=tl,
                total_samples=total_samples,
                **mod_kwargs,
            )
            if native_buf is not None:
                return native_buf

        if curves and total_samples > 0:
            gain_keys = {"output_gain", "gain"}
            if set(curves).issubset(gain_keys):
                buf = raw_render(self, notes, *args, **inner_kwargs)
                n_out = buf.num_samples
                if n_out > 0:
                    data = buf.data.astype(np.float32, copy=True)
                    for gk, g_curve in curves.items():
                        base_g = max(1e-6, float(getattr(self, gk, 1.0)))
                        c_seg = g_curve[:n_out]
                        if c_seg.size < n_out:
                            c_seg = np.pad(c_seg, (0, n_out - c_seg.size), mode="edge")
                        data *= (c_seg / np.float32(base_g))[np.newaxis, :]
                    buf = AudioBuffer(data, sample_rate=SAMPLE_RATE)
            else:
                # Thread-safe adaptive control-rate crossfaded snapshot rendering on
                # shallow copies so every synthesis parameter in parameter_specs() is
                # genuinely automated without rhythmic LFO aliasing.
                is_const = all(
                    float(np.max(c) - np.min(c)) <= 1e-6 for c in curves.values()
                )
                if is_const:
                    snap = copy.copy(self)
                    for pk, p_curve in curves.items():
                        if hasattr(snap, pk):
                            cur_val = getattr(snap, pk)
                            new_val = float(p_curve[0])
                            setattr(
                                snap,
                                pk,
                                round(new_val)
                                if isinstance(cur_val, int)
                                and not isinstance(cur_val, bool)
                                else new_val,
                            )
                    buf = raw_render(snap, notes, *args, **inner_kwargs)
                else:
                    n_wins = _select_adaptive_window_count(curves, total_samples)
                    edges = np.linspace(0, total_samples, n_wins + 1, dtype=np.int64)
                    acc: np.ndarray | None = None
                    weight_sum: np.ndarray | None = None
                    xfade = max(32, min(1024, total_samples // max(4, n_wins * 3)))
                    for w_idx in range(n_wins):
                        s0 = int(edges[w_idx])
                        s1 = int(edges[w_idx + 1])
                        mid = min(total_samples - 1, (s0 + s1) // 2)
                        snap = copy.copy(self)
                        for pk, p_curve in curves.items():
                            if hasattr(snap, pk):
                                cur_val = getattr(snap, pk)
                                new_val = float(p_curve[mid])
                                setattr(
                                    snap,
                                    pk,
                                    round(new_val)
                                    if isinstance(cur_val, int)
                                    and not isinstance(cur_val, bool)
                                    else new_val,
                                )
                        w_buf = raw_render(snap, notes, *args, **inner_kwargs)
                        n_w = w_buf.num_samples
                        if n_w == 0:
                            continue
                        if acc is None:
                            acc = np.zeros((2, n_w), dtype=np.float64)
                            weight_sum = np.zeros(n_w, dtype=np.float64)
                        w_mask = np.zeros(n_w, dtype=np.float64)
                        lo_s = min(s0, n_w)
                        hi_s = min(s1 if w_idx < n_wins - 1 else n_w, n_w)
                        if hi_s > lo_s:
                            w_mask[lo_s:hi_s] = 1.0
                        if w_idx > 0 and lo_s > 0:
                            r0 = max(0, lo_s - xfade)
                            r_len = lo_s - r0
                            if r_len > 0:
                                ramp = 0.5 - 0.5 * np.cos(
                                    np.linspace(0.0, np.pi, r_len, dtype=np.float64)
                                )
                                w_mask[r0:lo_s] = np.maximum(w_mask[r0:lo_s], ramp)
                        if w_idx < n_wins - 1 and hi_s < n_w:
                            r1 = min(n_w, hi_s + xfade)
                            r_len = r1 - hi_s
                            if r_len > 0:
                                ramp = 0.5 + 0.5 * np.cos(
                                    np.linspace(0.0, np.pi, r_len, dtype=np.float64)
                                )
                                w_mask[hi_s:r1] = np.maximum(w_mask[hi_s:r1], ramp)
                        acc += w_buf.data.astype(np.float64) * w_mask[np.newaxis, :]
                        assert weight_sum is not None
                        weight_sum += w_mask
                    if acc is None or weight_sum is None:
                        buf = AudioBuffer.silence(0)
                    else:
                        norm = np.where(weight_sum > 1e-9, weight_sum, 1.0)
                        blended = (acc / norm[np.newaxis, :]).astype(np.float32)
                        buf = AudioBuffer(blended, sample_rate=SAMPLE_RATE)
        else:
            buf = raw_render(self, notes, *args, **inner_kwargs)

        if has_pb and buf.num_samples > 0:
            pb_curve = self._build_pitch_bend_curve(pitch_bends, tl, buf.num_samples)
            if pb_curve.size > 0 and float(np.max(np.abs(pb_curve))) > 1e-4:
                bent = self._apply_pitch_bend_resample(
                    buf.data, pb_curve, buf.num_samples
                )
                buf = AudioBuffer(bent, sample_rate=SAMPLE_RATE)

        return buf

    cast(Any, _wrapped)._studio_render_wrapped = True
    return _wrapped


class _AquanodeBaseSynth(ExpressiveInstrumentMixin):
    """Base mixin providing canonical timeline/output handling, presets, and expression for studio synths."""

    _default_release_s: float = 0.35
    _source_ref: str | None = None
    _source_refs: list[str] | None = None
    _thread_safe: bool = True

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if not cls.__name__.startswith("_"):
            _STUDIO_INSTRUMENT_CLASSES[cls.__name__] = cls
        raw_render = cls.__dict__.get("render")
        if callable(raw_render) and not getattr(
            raw_render, "_studio_render_wrapped", False
        ):
            cast(Any, cls).render = _wrap_studio_render(raw_render)

    def _render_modulated(
        self,
        notes: Sequence[NoteEvent],
        *,
        curves: Mapping[str, np.ndarray],
        pitch_bends: Sequence[PitchBendEvent] | None,
        timeline: Timeline,
        total_samples: int,
        **kwargs: Any,
    ) -> AudioBuffer | None:
        """Opt-in hook for subclasses that natively consume per-sample modulation curves.

        Return an ``AudioBuffer`` to bypass multi-window snapshot rendering, or
        ``None`` to fall back to the shared adaptive control-rate wrapper.
        """
        return None

    def _preset_state(self) -> dict[str, Any]:
        """Extract JSON-safe constructor state for ``to_preset()``."""
        sig = inspect.signature(type(self).__init__)
        state: dict[str, Any] = {}
        source_ref = getattr(self, "_source_ref", None)
        source_refs = getattr(self, "_source_refs", None)
        for pname, param in sig.parameters.items():
            if pname == "self" or param.kind in (
                inspect.Parameter.VAR_POSITIONAL,
                inspect.Parameter.VAR_KEYWORD,
            ):
                continue
            if pname in _STUDIO_SOURCE_PARAM_NAMES:
                if pname in ("source", "sample") and source_ref is not None:
                    state[pname] = {"__audio_path__": str(source_ref)}
                elif pname in ("samples", "layers") and source_refs is not None:
                    state[pname] = {"__audio_paths__": [str(p) for p in source_refs]}
                continue
            if hasattr(self, pname):
                val = getattr(self, pname)
                encoded = _to_json_safe_value(val)
                if encoded is not None or val is None:
                    state[pname] = encoded
        return state

    def to_preset(
        self,
        *,
        name: str | None = None,
        tags: Sequence[str] | None = None,
    ) -> Any:
        """Serialize this studio instrument to a portable ``Preset(kind='studio_instrument')``."""
        from vibewhl.core.presets import Preset

        return Preset(
            kind="studio_instrument",
            name=name or type(self).__name__,
            tags=list(tags or ()),
            params={
                "engine_class": type(self).__name__,
                "engine_module": type(self).__module__,
                "state": self._preset_state(),
            },
        )

    @classmethod
    def _from_preset_state(
        cls,
        state: Mapping[str, Any],
        *,
        allow_external_paths: bool = False,
        allowed_root: str | Path | None = None,
    ) -> _AquanodeBaseSynth:
        """Instantiate ``cls`` from decoded preset state with strict path confinement."""
        from vibewhl.instruments._preset_validation import _validate_preset_source

        sig = inspect.signature(cls.__init__)
        valid_params = {
            pname
            for pname, p in sig.parameters.items()
            if pname != "self"
            and p.kind
            not in (
                inspect.Parameter.VAR_POSITIONAL,
                inspect.Parameter.VAR_KEYWORD,
            )
        }
        kwargs: dict[str, Any] = {}
        loaded_ref: str | None = None
        loaded_refs: list[str] | None = None
        for k, v in state.items():
            if k not in valid_params:
                continue
            if isinstance(v, Mapping):
                if "__dx7_patch__" in v:
                    pd = v["__dx7_patch__"]
                    ops = tuple(DX7Operator(**op) for op in pd["operators"])
                    kwargs[k] = DX7Patch(
                        name=str(pd.get("name", "INIT")),
                        algorithm=int(pd.get("algorithm", 1)),
                        feedback=int(pd.get("feedback", 0)),
                        operators=ops,
                    )
                    continue
                if "__ndarray__" in v:
                    kwargs[k] = np.asarray(
                        v["__ndarray__"],
                        dtype=np.dtype(str(v.get("dtype", "float32"))),
                    )
                    continue
                if "__bytes_b64__" in v:
                    kwargs[k] = base64.b64decode(str(v["__bytes_b64__"]))
                    continue
                if "__audio_path__" in v:
                    resolved, _is_bundled = _validate_preset_source(
                        str(v["__audio_path__"]),
                        kind="studio_instrument",
                        preset_name=cls.__name__,
                        field_name=f"state.{k}",
                        allow_external_paths=allow_external_paths,
                        allowed_root=allowed_root,
                    )
                    kwargs[k] = AudioBuffer.load_wav(resolved)
                    loaded_ref = str(resolved)
                    continue
                if "__audio_paths__" in v:
                    bufs: list[AudioBuffer] = []
                    refs: list[str] = []
                    for raw_p in v["__audio_paths__"]:
                        resolved, _is_bundled = _validate_preset_source(
                            str(raw_p),
                            kind="studio_instrument",
                            preset_name=cls.__name__,
                            field_name=f"state.{k}",
                            allow_external_paths=allow_external_paths,
                            allowed_root=allowed_root,
                        )
                        bufs.append(AudioBuffer.load_wav(resolved))
                        refs.append(str(resolved))
                    kwargs[k] = bufs
                    loaded_refs = refs
                    continue
            kwargs[k] = v
        inst = cls(**kwargs)
        if loaded_ref is not None:
            inst._source_ref = loaded_ref
        if loaded_refs is not None:
            inst._source_refs = loaded_refs
        return inst

    @classmethod
    def from_preset(
        cls,
        preset: Any,
        *,
        allow_external_paths: bool = False,
        allowed_root: str | Path | None = None,
    ) -> _AquanodeBaseSynth:
        """Reconstruct a studio instrument from a ``Preset(kind='studio_instrument')``."""
        if getattr(preset, "kind", None) != "studio_instrument":
            raise ParameterValidationError(
                f"Expected Preset(kind='studio_instrument'), got kind={getattr(preset, 'kind', None)!r}."
            )
        engine_class = str(preset.params.get("engine_class", "")).strip()
        target_cls: type[_AquanodeBaseSynth] | None = None
        if cls is not _AquanodeBaseSynth and not cls.__name__.startswith("_"):
            if engine_class and engine_class != cls.__name__:
                raise ParameterValidationError(
                    f"Preset engine_class '{engine_class}' does not match '{cls.__name__}'."
                )
            target_cls = cls
        else:
            target_cls = _STUDIO_INSTRUMENT_CLASSES.get(engine_class)
        if target_cls is None:
            raise ParameterValidationError(
                f"Unknown studio instrument class '{engine_class}' in preset."
            )
        state = preset.params.get("state", {})
        if not isinstance(state, Mapping):
            raise ParameterValidationError("Preset params['state'] must be a mapping.")
        return target_cls._from_preset_state(
            state,
            allow_external_paths=allow_external_paths,
            allowed_root=allowed_root,
        )

    def _prepare_buffer(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None,
        duration_beats: float | None,
        duration_seconds: float | None,
        tail_seconds: float,
        cc_events: Sequence[CCEvent] | None,
        release_seconds: float | None = None,
    ) -> tuple[Timeline, np.ndarray, int]:
        rel = self._default_release_s if release_seconds is None else release_seconds
        tl, total_samples = resolve_render_timeline(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            release_seconds=rel,
            cc_events=cc_events,
        )
        out = np.zeros((2, total_samples), dtype=np.float32)
        return tl, out, total_samples

    def _finalize(
        self,
        out: np.ndarray,
        cc_events: Sequence[CCEvent] | None,
        tl: Timeline,
        total_samples: int,
    ) -> AudioBuffer:
        if total_samples == 0:
            return AudioBuffer.silence(0)
        out = self._apply_expression_ccs(out, cc_events, tl, total_samples)
        if total_samples >= 16:
            from vibewhl.core.dsp import safe_sosfilt

            out = safe_sosfilt(
                _get_dc_block_sos_20hz(), out.astype(np.float64), axis=1
            ).astype(np.float32)
        if total_samples >= 32:
            fade_n = min(240, total_samples // 4)
            ramp = (
                0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade_n, dtype=np.float32)))
            ).astype(np.float32)
            out[:, -fade_n:] *= ramp[np.newaxis, :]
        return _soft_limit_stereo(out)


# ------------------------------------------------------------------ 1. DX7Synth

# All 32 Yamaha DX7 algorithms:
# (carriers_0based, {target_op: (source_ops...)}, feedback_op_0based)
# Operators are 0-based: 0=OP1 .. 5=OP6.
DX7_ALGORITHMS: dict[int, tuple[tuple[int, ...], dict[int, tuple[int, ...]], int]] = {
    1: ((0, 2), {0: (1,), 2: (3,), 3: (4,), 4: (5,)}, 5),
    2: ((0, 2), {0: (1,), 2: (3,), 3: (4,), 4: (5,)}, 1),
    3: ((0, 3), {0: (1,), 1: (2,), 3: (4,), 4: (5,)}, 5),
    4: ((0, 3), {0: (1,), 1: (2,), 3: (4,), 4: (5,)}, 3),
    5: ((0, 2, 4), {0: (1,), 2: (3,), 4: (5,)}, 5),
    6: ((0, 2, 4), {0: (1,), 2: (3,), 4: (5,)}, 4),
    7: ((0, 2), {0: (1,), 2: (3, 4), 4: (5,)}, 5),
    8: ((0, 2), {0: (1,), 2: (3, 4), 4: (5,)}, 3),
    9: ((0, 2), {0: (1,), 2: (3, 4), 4: (5,)}, 1),
    10: ((0, 3), {0: (1,), 1: (2,), 3: (4, 5)}, 2),
    11: ((0, 3), {0: (1,), 1: (2,), 3: (4, 5)}, 5),
    12: ((0, 2), {0: (1,), 2: (3, 4, 5)}, 1),
    13: ((0, 2), {0: (1,), 2: (3, 4, 5)}, 5),
    14: ((0, 2), {0: (1,), 2: (3,), 3: (4, 5)}, 5),
    15: ((0, 2), {0: (1,), 2: (3,), 3: (4, 5)}, 1),
    16: ((0,), {0: (1, 2, 4), 2: (3,), 4: (5,)}, 5),
    17: ((0,), {0: (1, 2, 4), 2: (3,), 4: (5,)}, 1),
    18: ((0,), {0: (1, 2, 3), 3: (4,), 4: (5,)}, 2),
    19: ((0, 3, 4), {0: (1,), 1: (2,), 3: (5,), 4: (5,)}, 5),
    20: ((0, 1, 3), {0: (2,), 1: (2,), 3: (4, 5)}, 2),
    21: ((0, 1, 3, 4), {0: (2,), 1: (2,), 3: (5,), 4: (5,)}, 2),
    22: ((0, 2, 3, 4), {0: (1,), 2: (5,), 3: (5,), 4: (5,)}, 5),
    23: ((0, 1, 3, 4), {1: (2,), 3: (5,), 4: (5,)}, 5),
    24: ((0, 1, 2, 3, 4), {2: (5,), 3: (5,), 4: (5,)}, 5),
    25: ((0, 1, 2, 3, 4), {3: (5,), 4: (5,)}, 5),
    26: ((0, 1, 3), {1: (2,), 3: (4, 5)}, 5),
    27: ((0, 1, 3), {1: (2,), 3: (4, 5)}, 2),
    28: ((0, 2, 5), {0: (1,), 2: (3,), 3: (4,)}, 4),
    29: ((0, 1, 2, 4), {2: (3,), 4: (5,)}, 5),
    30: ((0, 1, 2, 5), {2: (3,), 3: (4,)}, 4),
    31: ((0, 1, 2, 3, 4), {4: (5,)}, 5),
    32: ((0, 1, 2, 3, 4, 5), {}, 5),
}


def _make_dx7_factory_patches() -> dict[str, DX7Patch]:
    return {
        "aquatic_epiano": DX7Patch(
            name="AQUA EPIANO",
            algorithm=5,
            feedback=4,
            operators=(
                DX7Operator(
                    eg_rates=(96, 32, 22, 58),
                    eg_levels=(99, 86, 62, 0),
                    output_level=98,
                    freq_coarse=1,
                    key_vel_sens=3,
                ),
                DX7Operator(
                    eg_rates=(98, 48, 30, 62),
                    eg_levels=(99, 70, 25, 0),
                    output_level=78,
                    freq_coarse=14,
                    key_vel_sens=5,
                ),
                DX7Operator(
                    eg_rates=(94, 28, 20, 52),
                    eg_levels=(99, 82, 55, 0),
                    output_level=92,
                    freq_coarse=1,
                    detune=2,
                    key_vel_sens=3,
                ),
                DX7Operator(
                    eg_rates=(95, 55, 38, 65),
                    eg_levels=(99, 60, 18, 0),
                    output_level=72,
                    freq_coarse=2,
                    key_vel_sens=4,
                ),
                DX7Operator(
                    eg_rates=(88, 25, 18, 45),
                    eg_levels=(99, 78, 48, 0),
                    output_level=84,
                    freq_coarse=1,
                    detune=-2,
                    key_vel_sens=2,
                ),
                DX7Operator(
                    eg_rates=(92, 62, 44, 70),
                    eg_levels=(99, 55, 10, 0),
                    output_level=66,
                    freq_coarse=7,
                    key_vel_sens=5,
                ),
            ),
        ),
        "glass_marimba": DX7Patch(
            name="GLASS MRMB",
            algorithm=16,
            feedback=3,
            operators=(
                DX7Operator(
                    eg_rates=(99, 55, 42, 68),
                    eg_levels=(99, 65, 15, 0),
                    output_level=99,
                    freq_coarse=1,
                    key_vel_sens=4,
                ),
                DX7Operator(
                    eg_rates=(99, 72, 55, 78),
                    eg_levels=(99, 40, 0, 0),
                    output_level=74,
                    freq_coarse=4,
                    key_vel_sens=6,
                ),
                DX7Operator(
                    eg_rates=(99, 65, 48, 72),
                    eg_levels=(99, 50, 5, 0),
                    output_level=68,
                    freq_coarse=3,
                    freq_fine=12,
                    key_vel_sens=5,
                ),
                DX7Operator(
                    eg_rates=(99, 80, 60, 82),
                    eg_levels=(99, 30, 0, 0),
                    output_level=62,
                    freq_coarse=9,
                    key_vel_sens=6,
                ),
                DX7Operator(
                    eg_rates=(98, 58, 42, 70),
                    eg_levels=(99, 45, 0, 0),
                    output_level=58,
                    freq_coarse=2,
                    detune=3,
                    key_vel_sens=4,
                ),
                DX7Operator(
                    eg_rates=(99, 84, 65, 85),
                    eg_levels=(99, 25, 0, 0),
                    output_level=55,
                    freq_coarse=11,
                    key_vel_sens=5,
                ),
            ),
        ),
        "deep_sub_bass": DX7Patch(
            name="DEEP SUB",
            algorithm=1,
            feedback=5,
            operators=(
                DX7Operator(
                    eg_rates=(99, 45, 30, 66),
                    eg_levels=(99, 90, 78, 0),
                    output_level=99,
                    freq_coarse=1,
                    key_vel_sens=2,
                ),
                DX7Operator(
                    eg_rates=(99, 65, 45, 72),
                    eg_levels=(99, 58, 22, 0),
                    output_level=76,
                    freq_coarse=1,
                    key_vel_sens=5,
                ),
                DX7Operator(
                    eg_rates=(99, 42, 28, 64),
                    eg_levels=(99, 86, 70, 0),
                    output_level=84,
                    freq_coarse=0,
                    key_vel_sens=2,
                ),
                DX7Operator(
                    eg_rates=(99, 70, 52, 76),
                    eg_levels=(99, 45, 10, 0),
                    output_level=68,
                    freq_coarse=2,
                    key_vel_sens=4,
                ),
                DX7Operator(
                    eg_rates=(96, 62, 44, 72),
                    eg_levels=(99, 50, 12, 0),
                    output_level=60,
                    freq_coarse=3,
                    key_vel_sens=3,
                ),
                DX7Operator(
                    eg_rates=(98, 74, 58, 78),
                    eg_levels=(99, 40, 8, 0),
                    output_level=55,
                    freq_coarse=1,
                    key_vel_sens=4,
                ),
            ),
        ),
        "coral_pad": DX7Patch(
            name="CORAL PAD",
            algorithm=32,
            feedback=4,
            operators=(
                DX7Operator(
                    eg_rates=(32, 22, 18, 28),
                    eg_levels=(99, 90, 85, 0),
                    output_level=90,
                    freq_coarse=1,
                    detune=-3,
                    key_vel_sens=2,
                ),
                DX7Operator(
                    eg_rates=(28, 20, 16, 26),
                    eg_levels=(99, 88, 82, 0),
                    output_level=86,
                    freq_coarse=1,
                    detune=3,
                    key_vel_sens=2,
                ),
                DX7Operator(
                    eg_rates=(24, 18, 15, 24),
                    eg_levels=(99, 84, 78, 0),
                    output_level=78,
                    freq_coarse=2,
                    detune=-2,
                    key_vel_sens=3,
                ),
                DX7Operator(
                    eg_rates=(22, 18, 14, 24),
                    eg_levels=(99, 80, 74, 0),
                    output_level=74,
                    freq_coarse=3,
                    detune=2,
                    key_vel_sens=3,
                ),
                DX7Operator(
                    eg_rates=(20, 16, 14, 22),
                    eg_levels=(99, 76, 68, 0),
                    output_level=68,
                    freq_coarse=4,
                    freq_fine=2,
                    key_vel_sens=3,
                ),
                DX7Operator(
                    eg_rates=(18, 16, 12, 20),
                    eg_levels=(99, 72, 64, 0),
                    output_level=64,
                    freq_coarse=0,
                    detune=1,
                    key_vel_sens=2,
                ),
            ),
        ),
        "dub_chord_bell": DX7Patch(
            name="DUB BELL",
            algorithm=7,
            feedback=5,
            operators=(
                DX7Operator(
                    eg_rates=(98, 42, 30, 52),
                    eg_levels=(99, 80, 48, 0),
                    output_level=95,
                    freq_coarse=1,
                    key_vel_sens=3,
                ),
                DX7Operator(
                    eg_rates=(99, 64, 48, 66),
                    eg_levels=(99, 50, 12, 0),
                    output_level=82,
                    freq_coarse=3,
                    key_vel_sens=5,
                ),
                DX7Operator(
                    eg_rates=(95, 38, 26, 48),
                    eg_levels=(99, 76, 42, 0),
                    output_level=88,
                    freq_coarse=2,
                    detune=2,
                    key_vel_sens=3,
                ),
                DX7Operator(
                    eg_rates=(98, 60, 42, 64),
                    eg_levels=(99, 55, 16, 0),
                    output_level=74,
                    freq_coarse=5,
                    key_vel_sens=5,
                ),
                DX7Operator(
                    eg_rates=(96, 54, 36, 58),
                    eg_levels=(99, 60, 18, 0),
                    output_level=70,
                    freq_coarse=7,
                    key_vel_sens=4,
                ),
                DX7Operator(
                    eg_rates=(99, 70, 52, 70),
                    eg_levels=(99, 45, 10, 0),
                    output_level=66,
                    freq_coarse=1,
                    key_vel_sens=5,
                ),
            ),
        ),
        "abyssal_brass": DX7Patch(
            name="ABYSS BRASS",
            algorithm=22,
            feedback=6,
            operators=(
                DX7Operator(
                    eg_rates=(72, 38, 26, 52),
                    eg_levels=(99, 88, 76, 0),
                    output_level=94,
                    freq_coarse=1,
                    key_vel_sens=3,
                ),
                DX7Operator(
                    eg_rates=(68, 42, 30, 56),
                    eg_levels=(99, 80, 62, 0),
                    output_level=84,
                    freq_coarse=1,
                    detune=2,
                    key_vel_sens=5,
                ),
                DX7Operator(
                    eg_rates=(65, 36, 26, 50),
                    eg_levels=(99, 86, 72, 0),
                    output_level=86,
                    freq_coarse=1,
                    detune=-2,
                    key_vel_sens=3,
                ),
                DX7Operator(
                    eg_rates=(62, 34, 24, 48),
                    eg_levels=(99, 84, 70, 0),
                    output_level=82,
                    freq_coarse=2,
                    key_vel_sens=3,
                ),
                DX7Operator(
                    eg_rates=(60, 32, 22, 46),
                    eg_levels=(99, 82, 68, 0),
                    output_level=78,
                    freq_coarse=0,
                    key_vel_sens=2,
                ),
                DX7Operator(
                    eg_rates=(58, 45, 35, 58),
                    eg_levels=(99, 78, 58, 0),
                    output_level=82,
                    freq_coarse=1,
                    key_vel_sens=5,
                ),
            ),
        ),
    }


DX7_FACTORY_PATCHES: dict[str, DX7Patch] = _make_dx7_factory_patches()


def _dx7_rate_to_seconds(
    rate: int, *, min_s: float = 0.002, max_s: float = 3.5
) -> float:
    r = float(np.clip(rate, 0, 99)) / 99.0
    return float(min_s * ((max_s / min_s) ** (1.0 - r)))


def _dx7_level_to_gain(level: int) -> float:
    lv = float(np.clip(level, 0, 99))
    if lv <= 0.0:
        return 0.0
    # DX7 output level: roughly 0.75 dB per step below 99
    return float(10.0 ** ((lv - 99.0) * 0.032))


class DX7Synth(_AquanodeBaseSynth):
    """6-operator PM/FM synthesizer supporting all 32 Yamaha DX7 algorithms and ``.syx`` banks."""

    def __init__(
        self,
        patch: DX7Patch | str = "aquatic_epiano",
        *,
        algorithm: int | None = None,
        feedback: int | None = None,
        mod_depth: float = 1.0,
        brightness: float = 1.0,
        chorus_mix: float = 0.15,
        output_gain: float = 0.72,
    ) -> None:
        if isinstance(patch, str):
            key = patch.strip().lower()
            if key not in DX7_FACTORY_PATCHES:
                valid = ", ".join(sorted(DX7_FACTORY_PATCHES))
                raise ParameterValidationError(
                    f"Unknown DX7 factory patch '{patch}'. Available: {valid}"
                )
            resolved_patch = DX7_FACTORY_PATCHES[key]
        elif isinstance(patch, DX7Patch):
            resolved_patch = patch
        else:
            raise ParameterValidationError(
                f"DX7Synth patch must be DX7Patch or preset name str, got {type(patch).__name__}"
            )
        self.patch = resolved_patch
        self.algorithm = (
            int(algorithm) if algorithm is not None else int(resolved_patch.algorithm)
        )
        if not (1 <= self.algorithm <= 32):
            raise ParameterValidationError(
                f"DX7 algorithm must be in 1..32, got {self.algorithm}"
            )
        self.feedback = (
            int(np.clip(feedback, 0, 7))
            if feedback is not None
            else int(np.clip(resolved_patch.feedback, 0, 7))
        )
        self.mod_depth = float(np.clip(mod_depth, 0.0, 4.0))
        self.brightness = float(np.clip(brightness, 0.1, 3.0))
        self.chorus_mix = float(np.clip(chorus_mix, 0.0, 1.0))
        self.output_gain = float(np.clip(output_gain, 0.05, 2.0))

    @classmethod
    def from_syx(
        cls,
        path: str | Path,
        *,
        index: int = 0,
        **kwargs: Any,
    ) -> DX7Synth:
        """Load a patch by index from a DX7 ``.syx`` bank file."""
        patches = load_dx7_bank(path)
        if not (0 <= index < len(patches)):
            raise ParameterValidationError(
                f"DX7 patch index {index} out of range (bank has {len(patches)} patches)."
            )
        return cls(patches[index], **kwargs)

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "mod_depth": ParameterSpec(
                name="mod_depth", default=self.mod_depth, min_value=0.0, max_value=4.0
            ),
            "brightness": ParameterSpec(
                name="brightness", default=self.brightness, min_value=0.1, max_value=3.0
            ),
            "chorus_mix": ParameterSpec(
                name="chorus_mix", default=self.chorus_mix, min_value=0.0, max_value=1.0
            ),
            "output_gain": ParameterSpec(
                name="output_gain",
                default=self.output_gain,
                min_value=0.05,
                max_value=2.0,
            ),
        }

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
        tuning: Any | None = None,
        param_automation: Mapping[str, Any] | None = None,
    ) -> AudioBuffer:
        max_rel = max(
            _dx7_rate_to_seconds(op.eg_rates[3], min_s=0.015, max_s=2.2)
            for op in self.patch.operators
        )
        tl, out, total_samples = self._prepare_buffer(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            cc_events=cc_events,
            release_seconds=max_rel,
        )
        if total_samples == 0 or not notes:
            return self._finalize(out, cc_events, tl, total_samples)

        carriers, mod_map, fb_op = DX7_ALGORITHMS[self.algorithm]
        # Compute topological evaluation order (modulators before targets)
        eval_order: list[int] = []
        visited: set[int] = set()

        def _visit(op_idx: int) -> None:
            if op_idx in visited:
                return
            visited.add(op_idx)
            for src in mod_map.get(op_idx, ()):
                _visit(src)
            eval_order.append(op_idx)

        for c in carriers:
            _visit(c)
        for op_idx in range(6):
            _visit(op_idx)

        transpose_semi = int(self.patch.transpose) - 24
        fb_amount = (
            float(2.0 ** (self.feedback - 7)) * 2.2 if self.feedback > 0 else 0.0
        )

        cc_cache = (
            ChannelMidiCache(cc_events, None, tl, total_samples) if cc_events else None
        )
        for note in notes:
            start_idx, gate_samp = note_gate_samples(
                note,
                tl,
                min_samples=1,
                cc_cache=cc_cache,
                total_samples=total_samples,
            )
            if start_idx >= total_samples:
                continue
            rel_samp = round(max_rel * SAMPLE_RATE)
            voice_n = min(total_samples - start_idx, gate_samp + rel_samp)
            if voice_n <= 0:
                continue

            base_hz = resolve_note_hz(
                int(np.clip(note.pitch + transpose_semi, 0, 127)),
                note.fine_pitch_cents,
                tuning,
            )
            vel_norm = float(np.clip(note.velocity, 1, 127)) / 127.0
            max_op_hz = max(
                (
                    op.frequency_ratio
                    if op.osc_mode == 1
                    else base_hz * op.frequency_ratio
                )
                for op in self.patch.operators
            )
            if voice_n < 8:
                os_factor = 1
            elif base_hz >= 900.0 or max_op_hz >= 4500.0:
                os_factor = 4
            elif base_hz >= 380.0 or max_op_hz >= 2000.0:
                os_factor = 2
            else:
                os_factor = 1
            voice_os_n = voice_n * os_factor
            sr_os = float(SAMPLE_RATE * os_factor)
            nyq_os = 0.45 * sr_os
            t = np.arange(voice_os_n, dtype=np.float64) / sr_os
            gate_os = gate_samp * os_factor

            op_outputs: dict[int, np.ndarray] = {}
            op_freqs: dict[int, float] = {}
            for op_idx in eval_order:
                op = self.patch.operators[op_idx]
                if op.osc_mode == 1:
                    freq_hz = op.frequency_ratio
                else:
                    detune_mult = 2.0 ** (float(op.detune) * 1.5 / 1200.0)
                    freq_hz = base_hz * op.frequency_ratio * detune_mult
                op_freqs[op_idx] = freq_hz

                att_s = _dx7_rate_to_seconds(op.eg_rates[0], min_s=0.002, max_s=1.8)
                dec_s = _dx7_rate_to_seconds(op.eg_rates[1], min_s=0.015, max_s=2.4)
                sus = float(np.clip(op.eg_levels[2], 0, 99)) / 99.0
                rel_s = _dx7_rate_to_seconds(op.eg_rates[3], min_s=0.015, max_s=2.2)
                if os_factor == 1:
                    env = _adsr(voice_n, gate_samp, att_s, dec_s, sus, rel_s).astype(
                        np.float64
                    )
                else:
                    env = _adsr(
                        voice_os_n,
                        gate_os,
                        att_s * os_factor,
                        dec_s * os_factor,
                        sus,
                        rel_s * os_factor,
                    ).astype(np.float64)

                vel_curve = 1.0 - (float(op.key_vel_sens) / 7.0) * (1.0 - vel_norm)
                level = _dx7_level_to_gain(op.output_level) * vel_curve
                # Smoothly attenuate operators whose fundamental approaches oversampled Nyquist
                if freq_hz >= 0.48 * sr_os:
                    op_outputs[op_idx] = np.zeros(voice_os_n, dtype=np.float64)
                    continue

                phase = 2.0 * np.pi * freq_hz * t
                mod_sig = np.zeros(voice_os_n, dtype=np.float64)
                for src in mod_map.get(op_idx, ()):
                    src_out = op_outputs[src]
                    src_hz = op_freqs.get(src, base_hz)
                    # Carson bandwidth rolloff against oversampled Nyquist
                    peak_idx = float(np.max(np.abs(src_out))) if src_out.size else 0.0
                    bw = abs(freq_hz) + (peak_idx + 1.0) * abs(src_hz)
                    if bw > nyq_os and peak_idx > 1e-6 and src_hz > 1e-6:
                        avail = max(0.0, nyq_os - abs(freq_hz))
                        max_idx = max(0.0, avail / abs(src_hz) - 0.5)
                        roll = float(np.clip(max_idx / peak_idx, 0.0, 1.0))
                        mod_sig += src_out * roll
                    else:
                        mod_sig += src_out

                if op_idx == fb_op and fb_amount > 0.0:
                    fb_bw = abs(freq_hz) * (fb_amount + 2.0)
                    fb_eff = fb_amount
                    if fb_bw > nyq_os and freq_hz > 1e-6:
                        fb_eff *= float(
                            np.clip(
                                (nyq_os / abs(freq_hz) - 1.5) / max(fb_amount, 1e-6),
                                0.0,
                                1.0,
                            )
                        )
                    # 2-pass self-phase-modulation approximation (stable & fast)
                    pre = np.sin(phase + mod_sig)
                    sig = np.sin(phase + mod_sig + fb_eff * pre)
                else:
                    sig = np.sin(phase + mod_sig)

                if op_idx in carriers:
                    op_outputs[op_idx] = sig * env * level
                else:
                    op_outputs[op_idx] = (
                        sig * env * level * (3.8 * self.mod_depth * self.brightness)
                    )

            mix = np.zeros(voice_os_n, dtype=np.float64)
            for c in carriers:
                mix += op_outputs[c]
            mix /= max(1.0, math.sqrt(float(len(carriers))))
            mix *= self.output_gain * (0.45 + 0.55 * vel_norm) * 0.40
            if os_factor > 1:
                import soxr

                mix_f32 = soxr.resample(
                    mix.astype(np.float32),
                    sr_os,
                    float(SAMPLE_RATE),
                    quality="HQ",
                ).astype(np.float32, copy=False)
                if mix_f32.size < voice_n:
                    mix_f32 = np.pad(mix_f32, (0, voice_n - mix_f32.size))
                mix_f32 = mix_f32[:voice_n]
            else:
                mix_f32 = mix.astype(np.float32)
            _mix_voice(out, mix_f32, start_idx, pan=float(note.pan))

        if self.chorus_mix > 1e-4:
            out = _apply_stereo_chorus(
                out, rate_hz=0.55, depth_ms=3.8, mix=self.chorus_mix
            )
        return self._finalize(out, cc_events, tl, total_samples)


# ------------------------------------------------------------------ 2. AliasSynth


class AliasSynth(_AquanodeBaseSynth):
    """Deliberately non-anti-aliased Nyquist-folding synth with FM, wavefolder, and bitcrusher."""

    def __init__(
        self,
        *,
        fold_rate_hz: float = 9500.0,
        fm_ratio: float = 2.5,
        fm_index: float = 1.6,
        wavefold: float = 0.45,
        bit_depth: float = 10.0,
        attack_s: float = 0.008,
        decay_s: float = 0.28,
        sustain: float = 0.65,
        release_s: float = 0.25,
        output_gain: float = 0.68,
    ) -> None:
        self.fold_rate_hz = float(np.clip(fold_rate_hz, 400.0, SAMPLE_RATE))
        self.fm_ratio = float(np.clip(fm_ratio, 0.25, 16.0))
        self.fm_index = float(np.clip(fm_index, 0.0, 12.0))
        self.wavefold = float(np.clip(wavefold, 0.0, 1.0))
        self.bit_depth = float(np.clip(bit_depth, 2.0, 16.0))
        self.attack_s = float(np.clip(attack_s, 0.001, 5.0))
        self.decay_s = float(np.clip(decay_s, 0.005, 8.0))
        self.sustain = float(np.clip(sustain, 0.0, 1.0))
        self.release_s = float(np.clip(release_s, 0.005, 8.0))
        self.output_gain = float(np.clip(output_gain, 0.05, 2.0))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "fold_rate_hz": ParameterSpec(
                name="fold_rate_hz",
                default=self.fold_rate_hz,
                min_value=400.0,
                max_value=float(SAMPLE_RATE),
                unit="Hz",
            ),
            "fm_ratio": ParameterSpec(
                name="fm_ratio", default=self.fm_ratio, min_value=0.25, max_value=16.0
            ),
            "fm_index": ParameterSpec(
                name="fm_index", default=self.fm_index, min_value=0.0, max_value=12.0
            ),
            "wavefold": ParameterSpec(
                name="wavefold", default=self.wavefold, min_value=0.0, max_value=1.0
            ),
            "bit_depth": ParameterSpec(
                name="bit_depth",
                default=self.bit_depth,
                min_value=2.0,
                max_value=16.0,
                unit="bits",
            ),
            "output_gain": ParameterSpec(
                name="output_gain",
                default=self.output_gain,
                min_value=0.05,
                max_value=2.0,
            ),
        }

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
        tuning: Any | None = None,
        param_automation: Mapping[str, Any] | None = None,
    ) -> AudioBuffer:
        tl, out, total_samples = self._prepare_buffer(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            cc_events=cc_events,
            release_seconds=self.release_s,
        )
        if total_samples == 0 or not notes:
            return self._finalize(out, cc_events, tl, total_samples)

        step_samples = max(1, round(float(SAMPLE_RATE) / self.fold_rate_hz))
        levels = float(2.0 ** (self.bit_depth - 1.0))
        fold_drive = 1.0 + 4.5 * self.wavefold

        cc_cache = (
            ChannelMidiCache(cc_events, None, tl, total_samples) if cc_events else None
        )
        for note in notes:
            start_idx, gate_samp = note_gate_samples(
                note,
                tl,
                min_samples=1,
                cc_cache=cc_cache,
                total_samples=total_samples,
            )
            if start_idx >= total_samples:
                continue
            rel_samp = round(self.release_s * SAMPLE_RATE)
            voice_n = min(total_samples - start_idx, gate_samp + rel_samp)
            if voice_n <= 0:
                continue

            hz = resolve_note_hz(note.pitch, note.fine_pitch_cents, tuning)
            vel = float(np.clip(note.velocity, 1, 127)) / 127.0
            # Deliberate sample-and-hold time grid for authentic Nyquist folding
            n_idx = (np.arange(voice_n, dtype=np.int64) // step_samples) * step_samples
            t_q = n_idx.astype(np.float64) / float(SAMPLE_RATE)

            mod = np.sin(2.0 * np.pi * (hz * self.fm_ratio) * t_q) * self.fm_index
            raw_sig = np.sin(2.0 * np.pi * hz * t_q + mod)
            if self.wavefold > 1e-4:
                raw_sig = np.sin(raw_sig * fold_drive * (0.5 * np.pi))
            if self.bit_depth < 15.9:
                raw_sig = np.round(raw_sig * levels) / levels

            env = _adsr(
                voice_n,
                gate_samp,
                self.attack_s,
                self.decay_s,
                self.sustain,
                self.release_s,
            )
            voice = (
                raw_sig.astype(np.float32)
                * env
                * np.float32(self.output_gain * (0.35 + 0.65 * vel) * 0.48)
            )
            _mix_voice(out, voice, start_idx, pan=float(note.pan))

        return self._finalize(out, cc_events, tl, total_samples)


# ------------------------------------------------------------------ 3. AlphaBetaSynth


class AlphaBetaSynth(_AquanodeBaseSynth):
    """Smooth liquid-filter VA synth inspired by AlphaBeta / LinPlug Alpha 3 with ``.fxp`` support."""

    def __init__(
        self,
        *,
        osc1_wave: str = "saw",
        osc2_wave: str = "square",
        osc_mix: float = 0.5,
        detune_cents: float = 10.0,
        cutoff_hz: float = 2800.0,
        resonance: float = 0.35,
        character: str = "classic",
        chorus_mix: float = 0.3,
        attack_s: float = 0.015,
        decay_s: float = 0.35,
        sustain: float = 0.72,
        release_s: float = 0.35,
        output_gain: float = 0.7,
        preset: AlphaPreset | None = None,
    ) -> None:
        char = character.strip().lower()
        if char not in ("classic", "native"):
            raise ParameterValidationError(
                f"AlphaBetaSynth character must be 'classic' or 'native', got {character!r}"
            )
        self.osc1_wave = osc1_wave.strip().lower()
        self.osc2_wave = osc2_wave.strip().lower()
        self.character = char
        mp = preset.mapped_params if preset is not None else {}
        self.osc_mix = float(np.clip(mp.get("osc_mix", osc_mix), 0.0, 1.0))
        self.detune_cents = float(
            np.clip(mp.get("detune_cents", detune_cents), 0.0, 100.0)
        )
        self.cutoff_hz = float(np.clip(mp.get("cutoff_hz", cutoff_hz), 60.0, 18000.0))
        self.resonance = float(np.clip(mp.get("resonance", resonance), 0.0, 0.92))
        self.chorus_mix = float(np.clip(mp.get("chorus_mix", chorus_mix), 0.0, 1.0))
        self.attack_s = float(np.clip(mp.get("attack_s", attack_s), 0.001, 5.0))
        self.decay_s = float(np.clip(mp.get("decay_s", decay_s), 0.005, 8.0))
        self.sustain = float(np.clip(mp.get("sustain", sustain), 0.0, 1.0))
        self.release_s = float(np.clip(mp.get("release_s", release_s), 0.005, 8.0))
        self.output_gain = float(np.clip(output_gain, 0.05, 2.0))
        self.preset = preset

    @classmethod
    def from_fxp(cls, path: str | Path, **kwargs: Any) -> AlphaBetaSynth:
        """Instantiate an ``AlphaBetaSynth`` from a LinPlug Alpha 3 ``.fxp`` preset file."""
        return cls(preset=load_alpha_fxp(path), **kwargs)

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "cutoff_hz": ParameterSpec(
                name="cutoff_hz",
                default=self.cutoff_hz,
                min_value=60.0,
                max_value=18000.0,
                unit="Hz",
            ),
            "resonance": ParameterSpec(
                name="resonance", default=self.resonance, min_value=0.0, max_value=0.92
            ),
            "detune_cents": ParameterSpec(
                name="detune_cents",
                default=self.detune_cents,
                min_value=0.0,
                max_value=100.0,
                unit="cents",
            ),
            "osc_mix": ParameterSpec(
                name="osc_mix", default=self.osc_mix, min_value=0.0, max_value=1.0
            ),
            "chorus_mix": ParameterSpec(
                name="chorus_mix", default=self.chorus_mix, min_value=0.0, max_value=1.0
            ),
            "output_gain": ParameterSpec(
                name="output_gain",
                default=self.output_gain,
                min_value=0.05,
                max_value=2.0,
            ),
        }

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
        tuning: Any | None = None,
        param_automation: Mapping[str, Any] | None = None,
    ) -> AudioBuffer:
        tl, out, total_samples = self._prepare_buffer(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            cc_events=cc_events,
            release_seconds=self.release_s,
        )
        if total_samples == 0 or not notes:
            return self._finalize(out, cc_events, tl, total_samples)

        detune_ratio = 2.0 ** (self.detune_cents / 1200.0)
        cc_cache = (
            ChannelMidiCache(cc_events, None, tl, total_samples) if cc_events else None
        )
        for note in notes:
            start_idx, gate_samp = note_gate_samples(
                note,
                tl,
                min_samples=1,
                cc_cache=cc_cache,
                total_samples=total_samples,
            )
            if start_idx >= total_samples:
                continue
            rel_samp = round(self.release_s * SAMPLE_RATE)
            voice_n = min(total_samples - start_idx, gate_samp + rel_samp)
            if voice_n <= 0:
                continue

            hz = resolve_note_hz(note.pitch, note.fine_pitch_cents, tuning)
            vel = float(np.clip(note.velocity, 1, 127)) / 127.0
            t = np.arange(voice_n, dtype=np.float64) / float(SAMPLE_RATE)
            o1 = _osc_wave(2.0 * np.pi * hz * t, self.osc1_wave)
            o2 = _osc_wave(2.0 * np.pi * (hz * detune_ratio) * t + 0.35, self.osc2_wave)
            raw = (1.0 - self.osc_mix) * o1 + self.osc_mix * o2
            env = _adsr(
                voice_n,
                gate_samp,
                self.attack_s,
                self.decay_s,
                self.sustain,
                self.release_s,
            )
            voice = (
                raw.astype(np.float32)
                * env
                * np.float32(self.output_gain * (0.35 + 0.65 * vel) * 0.54)
            )
            _mix_voice(out, voice, start_idx, pan=float(note.pan))

        poles = 4 if self.character == "classic" else 2
        drive = 1.45 if self.character == "classic" else 1.0
        out = _apply_liquid_lowpass(
            out, self.cutoff_hz, self.resonance, poles=poles, drive=drive
        )
        if self.chorus_mix > 1e-4:
            out = _apply_stereo_chorus(
                out, rate_hz=0.72, depth_ms=5.2, mix=self.chorus_mix
            )
        return self._finalize(out, cc_events, tl, total_samples)


# ------------------------------------------------------------------ 4. CombWeaveSynth


class CombWeaveSynth(_AquanodeBaseSynth):
    """Dual-bank experimental additive synth (up to 128 sine partials, equidistant/exponential/harmonic)."""

    def __init__(
        self,
        *,
        num_partials: int = 32,
        spacing: str = "harmonic",
        spread: float = 1.0,
        rolloff: float = 1.15,
        note_lock: bool = True,
        mirror: bool = True,
        bank_detune_cents: float = 7.5,
        attack_s: float = 0.04,
        decay_s: float = 0.45,
        sustain: float = 0.72,
        release_s: float = 0.55,
        output_gain: float = 0.72,
    ) -> None:
        sp = spacing.strip().lower()
        if sp not in ("equidistant", "exponential", "harmonic"):
            raise ParameterValidationError(
                f"CombWeaveSynth spacing must be 'equidistant', 'exponential', or 'harmonic', got {spacing!r}"
            )
        self.num_partials = int(np.clip(num_partials, 1, 128))
        self.spacing = sp
        self.spread = float(np.clip(spread, 0.1, 4.0))
        self.rolloff = float(np.clip(rolloff, 0.2, 4.0))
        self.note_lock = bool(note_lock)
        self.mirror = bool(mirror)
        self.bank_detune_cents = float(np.clip(bank_detune_cents, 0.0, 50.0))
        self.attack_s = float(np.clip(attack_s, 0.001, 5.0))
        self.decay_s = float(np.clip(decay_s, 0.005, 8.0))
        self.sustain = float(np.clip(sustain, 0.0, 1.0))
        self.release_s = float(np.clip(release_s, 0.005, 8.0))
        self.output_gain = float(np.clip(output_gain, 0.05, 2.0))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "num_partials": ParameterSpec(
                name="num_partials",
                default=float(self.num_partials),
                min_value=1.0,
                max_value=128.0,
                step=1.0,
            ),
            "spread": ParameterSpec(
                name="spread", default=self.spread, min_value=0.1, max_value=4.0
            ),
            "rolloff": ParameterSpec(
                name="rolloff", default=self.rolloff, min_value=0.2, max_value=4.0
            ),
            "bank_detune_cents": ParameterSpec(
                name="bank_detune_cents",
                default=self.bank_detune_cents,
                min_value=0.0,
                max_value=50.0,
                unit="cents",
            ),
            "output_gain": ParameterSpec(
                name="output_gain",
                default=self.output_gain,
                min_value=0.05,
                max_value=2.0,
            ),
        }

    def _partial_freqs_and_amps(self, base_hz: float) -> tuple[np.ndarray, np.ndarray]:
        k = np.arange(1, self.num_partials + 1, dtype=np.float64)
        if self.spacing == "harmonic":
            freqs = base_hz * (1.0 + (k - 1.0) * self.spread)
        elif self.spacing == "equidistant":
            step_hz = (base_hz if self.note_lock else 110.0) * 0.5 * self.spread
            freqs = base_hz + (k - 1.0) * step_hz
        else:  # exponential
            ratio = 1.0 + 0.12 * self.spread
            freqs = base_hz * (ratio ** (k - 1.0))
        amps = 1.0 / (k**self.rolloff)
        if self.mirror:
            # Bidirectional mirror adds subtle sub-mirror partials folded around base_hz
            mirror_freqs = np.maximum(28.0, 2.0 * base_hz - freqs * 0.5)
            freqs = np.concatenate([freqs, mirror_freqs[: min(16, self.num_partials)]])
            amps = np.concatenate([amps, amps[: min(16, self.num_partials)] * 0.35])
        valid = freqs < (SAMPLE_RATE * 0.44)
        freqs = freqs[valid]
        amps = amps[valid]
        if amps.size > 0:
            amps = amps / float(np.sum(amps))
        return freqs, amps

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
        tuning: Any | None = None,
        param_automation: Mapping[str, Any] | None = None,
    ) -> AudioBuffer:
        tl, out, total_samples = self._prepare_buffer(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            cc_events=cc_events,
            release_seconds=self.release_s,
        )
        if total_samples == 0 or not notes:
            return self._finalize(out, cc_events, tl, total_samples)

        detune_up = 2.0 ** (self.bank_detune_cents / 1200.0)
        detune_dn = 2.0 ** (-self.bank_detune_cents / 1200.0)

        cc_cache = (
            ChannelMidiCache(cc_events, None, tl, total_samples) if cc_events else None
        )
        for note in notes:
            start_idx, gate_samp = note_gate_samples(
                note,
                tl,
                min_samples=1,
                cc_cache=cc_cache,
                total_samples=total_samples,
            )
            if start_idx >= total_samples:
                continue
            rel_samp = round(self.release_s * SAMPLE_RATE)
            voice_n = min(total_samples - start_idx, gate_samp + rel_samp)
            if voice_n <= 0:
                continue

            hz = resolve_note_hz(note.pitch, note.fine_pitch_cents, tuning)
            vel = float(np.clip(note.velocity, 1, 127)) / 127.0
            freqs, amps = self._partial_freqs_and_amps(hz)
            if freqs.size == 0:
                continue
            from vibewhl.core.dsp import synth_stereo_detuned_bank

            bank = synth_stereo_detuned_bank(
                voice_n,
                freqs * detune_dn,
                freqs * detune_up,
                amps,
                np.zeros(freqs.size, dtype=np.float64),
                np.full(freqs.size, 0.4, dtype=np.float64),
            )
            env = _adsr(
                voice_n,
                gate_samp,
                self.attack_s,
                self.decay_s,
                self.sustain,
                self.release_s,
            )
            scale = np.float32(self.output_gain * (0.4 + 0.6 * vel) * 0.68)
            stereo_v = (bank * (env * scale)[np.newaxis, :]).astype(
                np.float32, copy=False
            )
            _mix_voice(out, stereo_v, start_idx)

        return self._finalize(out, cc_events, tl, total_samples)


# ------------------------------------------------------------------ 5. DropletsSynth


class DropletsSynth(_AquanodeBaseSynth):
    """Physical water-droplet / Minnaert bubble acoustics synthesizer."""

    def __init__(
        self,
        *,
        mode: str = "droplet",
        droplet_size: float = 0.45,
        splash_density: float = 0.55,
        key_track: bool = True,
        chirp_amount: float = 0.55,
        seed: int = 42,
        output_gain: float = 0.78,
    ) -> None:
        m = mode.strip().lower()
        if m not in ("droplet", "stream", "river"):
            raise ParameterValidationError(
                f"DropletsSynth mode must be 'droplet', 'stream', or 'river', got {mode!r}"
            )
        self.mode = m
        self.droplet_size = float(np.clip(droplet_size, 0.05, 1.0))
        self.splash_density = float(np.clip(splash_density, 0.0, 1.0))
        self.key_track = bool(key_track)
        self.chirp_amount = float(np.clip(chirp_amount, 0.0, 2.0))
        self.seed = int(seed)
        self.output_gain = float(np.clip(output_gain, 0.05, 2.0))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "droplet_size": ParameterSpec(
                name="droplet_size",
                default=self.droplet_size,
                min_value=0.05,
                max_value=1.0,
            ),
            "splash_density": ParameterSpec(
                name="splash_density",
                default=self.splash_density,
                min_value=0.0,
                max_value=1.0,
            ),
            "chirp_amount": ParameterSpec(
                name="chirp_amount",
                default=self.chirp_amount,
                min_value=0.0,
                max_value=2.0,
            ),
            "output_gain": ParameterSpec(
                name="output_gain",
                default=self.output_gain,
                min_value=0.05,
                max_value=2.0,
            ),
        }

    def _render_bubble(
        self,
        f0_hz: float,
        amp: float,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Synthesize a single Minnaert rising-chirp damped sine bubble."""
        dur_s = float(np.clip(0.035 + 0.14 * self.droplet_size, 0.02, 0.25))
        n = max(64, round(dur_s * SAMPLE_RATE))
        t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
        # Minnaert bubble rises in frequency as it nears the water surface
        xi = float(rng.uniform(0.18, 0.42)) * (0.5 + self.chirp_amount)
        inst_phase = 2.0 * np.pi * f0_hz * (t + 0.5 * xi * (t**2) / max(0.02, dur_s))
        tau = max(0.004, dur_s * 0.24)
        env = np.exp(-t / tau) * (1.0 - np.exp(-t / 0.0012))
        return (np.sin(inst_phase) * env * amp).astype(np.float32)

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
        tuning: Any | None = None,
        param_automation: Mapping[str, Any] | None = None,
    ) -> AudioBuffer:
        tl, out, total_samples = self._prepare_buffer(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            cc_events=cc_events,
            release_seconds=0.35,
        )
        if total_samples == 0:
            return self._finalize(out, cc_events, tl, total_samples)

        rng = np.random.default_rng(self.seed)

        cc_cache = (
            ChannelMidiCache(cc_events, None, tl, total_samples) if cc_events else None
        )
        for note in notes:
            start_idx = max(0, tl.beats_to_samples(note.start_beat))
            if start_idx >= total_samples:
                continue
            vel = float(np.clip(note.velocity, 1, 127)) / 127.0
            if self.key_track:
                f0 = resolve_note_hz(note.pitch, note.fine_pitch_cents, tuning)
            else:
                # Minnaert resonance inversely proportional to bubble radius
                f0 = float(300.0 + 1800.0 * (1.0 - self.droplet_size))

            main_bubble = self._render_bubble(
                f0, self.output_gain * (0.45 + 0.55 * vel), rng
            )
            _mix_voice(out, main_bubble, start_idx, pan=float(note.pan))

            # Secondary splash / stream / river micro-bubbles
            span_s = note_duration_seconds(
                note,
                tl,
                min_seconds=0.08,
                cc_cache=cc_cache,
                total_samples=total_samples,
            )
            base_count = {"droplet": 3, "stream": 14, "river": 28}[self.mode]
            n_splashes = max(1, round(base_count * (0.25 + self.splash_density)))
            for _ in range(n_splashes):
                off = start_idx + int(
                    rng.integers(0, max(1, int(span_s * SAMPLE_RATE)))
                )
                if off >= total_samples:
                    continue
                sub_f0 = float(np.clip(f0 * rng.uniform(0.75, 2.3), 180.0, 6500.0))
                sub_amp = self.output_gain * vel * float(rng.uniform(0.15, 0.45))
                sub_pan = float(np.clip(note.pan + rng.uniform(-0.7, 0.7), -1.0, 1.0))
                _mix_voice(
                    out, self._render_bubble(sub_f0, sub_amp, rng), off, pan=sub_pan
                )

        # Gentle stream/river water-bed texture noise in stream/river modes
        if self.mode in ("stream", "river") and total_samples > 64:
            bed_level = 0.04 if self.mode == "stream" else 0.085
            noise = rng.standard_normal((2, total_samples)).astype(np.float64)
            sos = _rbj_lowpass_sos(2400.0 if self.mode == "stream" else 1600.0, 0.85)
            bed = _sosfilt(sos, noise, axis=1).astype(np.float32)
            out += bed * np.float32(bed_level * self.output_gain)

        return self._finalize(out, cc_events, tl, total_samples)


# ------------------------------------------------------------------ 6. FM12Synth


class FM12Synth(_AquanodeBaseSynth):
    """12-operator PM/FM synthesizer with configurable modulation matrix, waveforms, and stereo chorus."""

    def __init__(
        self,
        *,
        topology: str = "parallel_pairs",
        mod_matrix: np.ndarray | Sequence[Sequence[float]] | None = None,
        waveform: str = "sine",
        fm_index: float = 1.4,
        ratios: Sequence[float] | None = None,
        chorus_mix: float = 0.25,
        attack_s: float = 0.015,
        decay_s: float = 0.4,
        sustain: float = 0.68,
        release_s: float = 0.42,
        output_gain: float = 0.72,
    ) -> None:
        topo = topology.strip().lower()
        if topo not in (
            "parallel_pairs",
            "cascade",
            "oceanic_cluster",
            "metallic_bell",
        ):
            raise ParameterValidationError(
                f"FM12Synth topology must be 'parallel_pairs', 'cascade', 'oceanic_cluster', or 'metallic_bell', got {topology!r}"
            )
        self.topology = topo
        self.waveform = waveform.strip().lower()
        self.fm_index = float(np.clip(fm_index, 0.0, 8.0))
        self.chorus_mix = float(np.clip(chorus_mix, 0.0, 1.0))
        self.attack_s = float(np.clip(attack_s, 0.001, 5.0))
        self.decay_s = float(np.clip(decay_s, 0.005, 8.0))
        self.sustain = float(np.clip(sustain, 0.0, 1.0))
        self.release_s = float(np.clip(release_s, 0.005, 8.0))
        self.output_gain = float(np.clip(output_gain, 0.05, 2.0))

        default_ratios = (
            1.0,
            2.0,
            1.003,
            3.0,
            0.5,
            4.0,
            1.5,
            5.0,
            2.005,
            7.0,
            3.01,
            9.0,
        )
        if ratios is not None:
            r_list = [float(x) for x in ratios]
            if len(r_list) != 12:
                raise ParameterValidationError(
                    f"FM12Synth ratios must have length 12, got {len(r_list)}"
                )
            self.ratios = tuple(r_list)
        else:
            self.ratios = default_ratios

        if mod_matrix is not None:
            mat = np.asarray(mod_matrix, dtype=np.float64)
            if mat.shape != (12, 12):
                raise ParameterValidationError(
                    f"FM12Synth mod_matrix must have shape (12, 12), got {mat.shape}"
                )
            self.mod_matrix = mat
        else:
            self.mod_matrix = self._build_topology_matrix(topo)

    @staticmethod
    def _build_topology_matrix(topo: str) -> np.ndarray:
        mat = np.zeros((12, 12), dtype=np.float64)
        if topo == "parallel_pairs":
            for c in range(0, 12, 2):
                mat[c, c + 1] = 1.0
        elif topo == "cascade":
            for i in range(11):
                mat[i, i + 1] = 0.65
        elif topo == "oceanic_cluster":
            for c in (0, 2, 4, 6):
                mat[c, c + 1] = 0.85
                mat[c, 8 + (c // 2)] = 0.45
        else:  # metallic_bell
            for c in (0, 3, 6, 9):
                mat[c, c + 1] = 1.1
                mat[c, c + 2] = 0.7
        return mat

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "fm_index": ParameterSpec(
                name="fm_index", default=self.fm_index, min_value=0.0, max_value=8.0
            ),
            "chorus_mix": ParameterSpec(
                name="chorus_mix", default=self.chorus_mix, min_value=0.0, max_value=1.0
            ),
            "output_gain": ParameterSpec(
                name="output_gain",
                default=self.output_gain,
                min_value=0.05,
                max_value=2.0,
            ),
        }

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
        tuning: Any | None = None,
        param_automation: Mapping[str, Any] | None = None,
    ) -> AudioBuffer:
        tl, out, total_samples = self._prepare_buffer(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            cc_events=cc_events,
            release_seconds=self.release_s,
        )
        if total_samples == 0 or not notes:
            return self._finalize(out, cc_events, tl, total_samples)

        carriers = [i for i in range(12) if not np.any(self.mod_matrix[:, i] > 0)]
        if not carriers:
            carriers = [0, 2, 4, 6]
        carrier_set = set(carriers)

        # Precompute active operators reachable from carriers via non-zero modulation edges
        active_ops_set: set[int] = set(carriers)
        for op in range(12):
            if op in active_ops_set:
                for src in range(op + 1, 12):
                    if abs(float(self.mod_matrix[op, src])) > 1e-6:
                        active_ops_set.add(src)
        # Iterate once more in case of multi-hop chains (op -> mid -> src)
        changed = True
        while changed:
            changed = False
            for op in list(active_ops_set):
                for src in range(op + 1, 12):
                    if (
                        src not in active_ops_set
                        and abs(float(self.mod_matrix[op, src])) > 1e-6
                    ):
                        active_ops_set.add(src)
                        changed = True
        active_ops = sorted(active_ops_set, reverse=True)
        op_sources: dict[int, list[tuple[int, float]]] = {
            op: [
                (src, float(self.mod_matrix[op, src]))
                for src in range(op + 1, 12)
                if abs(float(self.mod_matrix[op, src])) > 1e-6
            ]
            for op in active_ops
        }
        is_sine = self.waveform.lower() == "sine"
        carrier_norm = np.float32(1.0 / max(1.0, math.sqrt(float(len(carriers)))))

        cc_cache = (
            ChannelMidiCache(cc_events, None, tl, total_samples) if cc_events else None
        )
        nyq = 0.45 * float(SAMPLE_RATE)
        max_ratio = float(np.max(self.ratios))
        # Bus-level 4x stereo accumulation avoids per-voice soxr setup/teardown overhead
        out_os: np.ndarray | None = None
        for note in notes:
            start_idx, gate_samp = note_gate_samples(
                note,
                tl,
                min_samples=1,
                cc_cache=cc_cache,
                total_samples=total_samples,
            )
            if start_idx >= total_samples:
                continue
            rel_samp = round(self.release_s * SAMPLE_RATE)
            voice_n = min(total_samples - start_idx, gate_samp + rel_samp)
            if voice_n <= 0:
                continue

            hz = resolve_note_hz(note.pitch, note.fine_pitch_cents, tuning)
            vel = float(np.clip(note.velocity, 1, 127)) / 127.0
            env_c = _adsr(
                voice_n,
                gate_samp,
                self.attack_s,
                self.decay_s,
                self.sustain,
                self.release_s,
            ).astype(np.float32, copy=False)
            env_m = _adsr(
                voice_n,
                gate_samp,
                self.attack_s * 0.6,
                self.decay_s * 0.7,
                self.sustain * 0.55,
                self.release_s * 0.7,
            ).astype(np.float32, copy=False)

            use_os = voice_n >= 16 and (
                hz * max_ratio > 0.10 * float(SAMPLE_RATE) or self.fm_index > 0.4
            )
            os_factor = 4 if use_os else 1
            n_os = voice_n * os_factor
            sr_os = float(SAMPLE_RATE * os_factor)
            t_os = np.arange(n_os, dtype=np.float32) * np.float32(1.0 / sr_os)
            if os_factor > 1:
                env_c_os = np.repeat(env_c, os_factor)
                env_m_os = np.repeat(env_m, os_factor)
            else:
                env_c_os = env_c
                env_m_os = env_m

            op_sigs: dict[int, np.ndarray] = {}
            for op in active_ops:
                op_hz = hz * float(self.ratios[op])
                if op_hz >= nyq:
                    continue
                srcs = op_sources[op]
                phase = t_os * np.float32(2.0 * math.pi * op_hz)
                if srcs:
                    mod = np.zeros(n_os, dtype=np.float32)
                    max_mod_hz = 0.0
                    for src, w in srcs:
                        src_sig = op_sigs.get(src)
                        if src_sig is not None:
                            mod += np.float32(w) * src_sig
                            max_mod_hz = max(max_mod_hz, hz * float(self.ratios[src]))
                    eff_idx = float(self.fm_index)
                    if eff_idx > 1e-6 and max_mod_hz > 1e-6:
                        bw = op_hz + (eff_idx + 1.0) * max_mod_hz
                        if bw > nyq:
                            avail = max(0.0, nyq - op_hz)
                            eff_idx = min(eff_idx, max(0.0, avail / max_mod_hz - 0.5))
                    if eff_idx > 1e-6:
                        phase += np.float32(eff_idx) * mod
                if is_sine:
                    sig = np.sin(phase, out=phase)
                else:
                    sig = _osc_wave(phase, self.waveform).astype(np.float32, copy=False)
                sig *= env_c_os if op in carrier_set else env_m_os
                op_sigs[op] = sig

            mix_os = np.zeros(n_os, dtype=np.float32)
            for c_op in carriers:
                c_sig = op_sigs.get(c_op)
                if c_sig is not None:
                    mix_os += c_sig
            scale = np.float32(
                float(carrier_norm) * self.output_gain * (0.4 + 0.6 * vel) * 0.26
            )
            mix_os *= scale
            if os_factor > 1:
                if out_os is None:
                    out_os = np.zeros((2, total_samples * 4), dtype=np.float32)
                gl, gr = _pan_gains(float(note.pan))
                s0_os = start_idx * 4
                e0_os = min(out_os.shape[1], s0_os + n_os)
                seg_os = mix_os[: e0_os - s0_os]
                out_os[0, s0_os:e0_os] += seg_os * np.float32(gl)
                out_os[1, s0_os:e0_os] += seg_os * np.float32(gr)
            else:
                _mix_voice(out, mix_os, start_idx, pan=float(note.pan))

        if out_os is not None:
            import soxr

            down = soxr.resample(
                np.ascontiguousarray(out_os.T, dtype=np.float32),
                float(SAMPLE_RATE * 4),
                float(SAMPLE_RATE),
                quality="MQ",
            )
            m_dn = min(total_samples, down.shape[0])
            out[:, :m_dn] += down[:m_dn].T

        if self.chorus_mix > 1e-4:
            out = _apply_stereo_chorus(
                out, rate_hz=0.6, depth_ms=4.2, mix=self.chorus_mix
            )
        return self._finalize(out, cc_events, tl, total_samples)


# ------------------------------------------------------------------ 7. PhizmOscSynth

PHIZM_ARCHETYPES: tuple[str, ...] = (
    "aquatic_glass",
    "coral_bell",
    "abyssal_choir",
    "kelp_reed",
    "tide_brass",
    "bioluminescent",
    "sonar_pulse",
    "drift_pad",
    "plankton_pluck",
    "thermocline",
    "crystalline",
    "sub_current",
)


def _generate_phizm_frames(
    archetype: str, *, n_frames: int = 8, frame_size: int = 512
) -> np.ndarray:
    """Deterministically generate a 2D ``(n_frames, frame_size)`` transwave table for an archetype."""
    idx = PHIZM_ARCHETYPES.index(archetype)
    rng = np.random.default_rng(7001 + idx * 131)
    x = np.linspace(0.0, 2.0 * np.pi, frame_size, endpoint=False)
    frames = np.zeros((n_frames, frame_size), dtype=np.float32)
    harmonics = np.arange(1, 20, dtype=np.float64)
    base_weights = rng.uniform(0.15, 1.0, size=harmonics.size) / (
        harmonics ** (0.8 + 0.12 * (idx % 4))
    )
    target_weights = rng.uniform(0.1, 1.0, size=harmonics.size) / (
        harmonics ** (0.55 + 0.15 * ((idx + 2) % 4))
    )
    phases = rng.uniform(0.0, 2.0 * np.pi, size=harmonics.size)
    for fi in range(n_frames):
        alpha = float(fi) / float(max(1, n_frames - 1))
        w = (1.0 - alpha) * base_weights + alpha * target_weights
        sig = np.zeros(frame_size, dtype=np.float64)
        for h, amp, ph in zip(harmonics, w, phases, strict=True):
            sig += amp * np.sin(h * x + ph * (1.0 + 0.25 * alpha))
        peak = float(np.max(np.abs(sig)))
        if peak > 1e-8:
            sig /= peak
        frames[fi] = sig.astype(np.float32)
    return frames


class PhizmOscSynth(_AquanodeBaseSynth):
    """Dual-oscillator transwave wavetable synth with 12 seeded archetypes and ``.vital`` import."""

    def __init__(
        self,
        *,
        archetype: str = "aquatic_glass",
        archetype_b: str | None = None,
        osc_mix: float = 0.45,
        detune_cents: float = 8.0,
        pos_start: float = 0.05,
        pos_end: float = 0.85,
        pos_env_s: float = 0.65,
        cutoff_hz: float = 5200.0,
        resonance: float = 0.25,
        chorus_mix: float = 0.28,
        attack_s: float = 0.02,
        decay_s: float = 0.4,
        sustain: float = 0.72,
        release_s: float = 0.45,
        output_gain: float = 0.72,
        wavetable_bank: WavetableBank | np.ndarray | None = None,
    ) -> None:
        arch = archetype.strip().lower()
        if arch not in PHIZM_ARCHETYPES:
            valid = ", ".join(PHIZM_ARCHETYPES)
            raise ParameterValidationError(
                f"Unknown PhizmOscSynth archetype '{archetype}'. Available: {valid}"
            )
        arch_b = archetype_b.strip().lower() if archetype_b is not None else arch
        if arch_b not in PHIZM_ARCHETYPES:
            valid = ", ".join(PHIZM_ARCHETYPES)
            raise ParameterValidationError(
                f"Unknown PhizmOscSynth archetype_b '{archetype_b}'. Available: {valid}"
            )
        self.archetype = arch
        self.archetype_b = arch_b
        self.osc_mix = float(np.clip(osc_mix, 0.0, 1.0))
        self.detune_cents = float(np.clip(detune_cents, 0.0, 100.0))
        self.pos_start = float(np.clip(pos_start, 0.0, 1.0))
        self.pos_end = float(np.clip(pos_end, 0.0, 1.0))
        self.pos_env_s = float(np.clip(pos_env_s, 0.02, 8.0))
        self.cutoff_hz = float(np.clip(cutoff_hz, 80.0, 18000.0))
        self.resonance = float(np.clip(resonance, 0.0, 0.92))
        self.chorus_mix = float(np.clip(chorus_mix, 0.0, 1.0))
        self.attack_s = float(np.clip(attack_s, 0.001, 5.0))
        self.decay_s = float(np.clip(decay_s, 0.005, 8.0))
        self.sustain = float(np.clip(sustain, 0.0, 1.0))
        self.release_s = float(np.clip(release_s, 0.005, 8.0))
        self.output_gain = float(np.clip(output_gain, 0.05, 2.0))

        from vibewhl.instruments.wavetable import build_bandlimited_mipmaps

        if isinstance(wavetable_bank, WavetableBank) and wavetable_bank.frames:
            # Extract finest mipmap from each WavetableBank frame
            self._frames_a = np.stack(
                [f[-1] for f in wavetable_bank.frames], axis=0
            ).astype(np.float32)
            self._mipmaps_a: tuple[tuple[np.ndarray, ...], ...] = tuple(
                wavetable_bank.frames
            )
        elif isinstance(wavetable_bank, np.ndarray) and wavetable_bank.size >= 4:
            arr = np.asarray(wavetable_bank, dtype=np.float32)
            self._frames_a = arr if arr.ndim == 2 else arr.reshape(1, -1)
            self._mipmaps_a = tuple(
                build_bandlimited_mipmaps(row) for row in self._frames_a
            )
        else:
            self._frames_a = _generate_phizm_frames(arch)
            self._mipmaps_a = tuple(
                build_bandlimited_mipmaps(row) for row in self._frames_a
            )
        self._frames_b = _generate_phizm_frames(arch_b)
        self._mipmaps_b: tuple[tuple[np.ndarray, ...], ...] = tuple(
            build_bandlimited_mipmaps(row) for row in self._frames_b
        )

    @classmethod
    def from_vital(cls, path: str | Path, **kwargs: Any) -> PhizmOscSynth:
        """Instantiate a ``PhizmOscSynth`` directly from a ``.vital`` preset file."""
        preset = load_vital_preset(path)
        cfg = vital_preset_to_synth_config(preset)
        banks = cfg["wavetable_banks"]
        init_kwargs: dict[str, Any] = {
            "attack_s": cfg["attack_s"],
            "decay_s": cfg["decay_s"],
            "sustain": cfg["sustain"],
            "release_s": cfg["release_s"],
            "cutoff_hz": cfg["cutoff_hz"],
            "resonance": cfg["resonance"],
            "chorus_mix": cfg["chorus_mix"],
            "wavetable_bank": banks[0] if banks else None,
        }
        init_kwargs.update(kwargs)
        return cls(**init_kwargs)

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "osc_mix": ParameterSpec(
                name="osc_mix", default=self.osc_mix, min_value=0.0, max_value=1.0
            ),
            "pos_start": ParameterSpec(
                name="pos_start", default=self.pos_start, min_value=0.0, max_value=1.0
            ),
            "pos_end": ParameterSpec(
                name="pos_end", default=self.pos_end, min_value=0.0, max_value=1.0
            ),
            "cutoff_hz": ParameterSpec(
                name="cutoff_hz",
                default=self.cutoff_hz,
                min_value=80.0,
                max_value=18000.0,
                unit="Hz",
            ),
            "resonance": ParameterSpec(
                name="resonance", default=self.resonance, min_value=0.0, max_value=0.92
            ),
            "chorus_mix": ParameterSpec(
                name="chorus_mix", default=self.chorus_mix, min_value=0.0, max_value=1.0
            ),
            "output_gain": ParameterSpec(
                name="output_gain",
                default=self.output_gain,
                min_value=0.05,
                max_value=2.0,
            ),
        }

    @staticmethod
    def _eval_transwave(
        frames: np.ndarray, phase_01: np.ndarray, pos_01: np.ndarray
    ) -> np.ndarray:
        n_frames, f_len = frames.shape
        sample_pos = np.remainder(phase_01, 1.0) * float(f_len)
        i0 = np.floor(sample_pos).astype(np.int64) % f_len
        i1 = (i0 + 1) % f_len
        frac = (sample_pos - np.floor(sample_pos)).astype(np.float64)

        if n_frames == 1:
            row = frames[0]
            return (1.0 - frac) * row[i0] + frac * row[i1]

        f_pos = np.clip(pos_01, 0.0, 1.0) * float(n_frames - 1)
        f0 = np.floor(f_pos).astype(np.int64)
        f1 = np.minimum(n_frames - 1, f0 + 1)
        f_frac = f_pos - f0
        v0 = (1.0 - frac) * frames[f0, i0] + frac * frames[f0, i1]
        v1 = (1.0 - frac) * frames[f1, i0] + frac * frames[f1, i1]
        return (1.0 - f_frac) * v0 + f_frac * v1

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
        tuning: Any | None = None,
        param_automation: Mapping[str, Any] | None = None,
    ) -> AudioBuffer:
        tl, out, total_samples = self._prepare_buffer(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            cc_events=cc_events,
            release_seconds=self.release_s,
        )
        if total_samples == 0 or not notes:
            return self._finalize(out, cc_events, tl, total_samples)

        from vibewhl.instruments.wavetable import _select_mipmap

        detune_ratio = 2.0 ** (self.detune_cents / 1200.0)
        cc_cache = (
            ChannelMidiCache(cc_events, None, tl, total_samples) if cc_events else None
        )
        for note in notes:
            start_idx, gate_samp = note_gate_samples(
                note,
                tl,
                min_samples=1,
                cc_cache=cc_cache,
                total_samples=total_samples,
            )
            if start_idx >= total_samples:
                continue
            rel_samp = round(self.release_s * SAMPLE_RATE)
            voice_n = min(total_samples - start_idx, gate_samp + rel_samp)
            if voice_n <= 0:
                continue

            hz = resolve_note_hz(note.pitch, note.fine_pitch_cents, tuning)
            vel = float(np.clip(note.velocity, 1, 127)) / 127.0
            t = np.arange(voice_n, dtype=np.float64) / float(SAMPLE_RATE)
            pos_curve = self.pos_start + (self.pos_end - self.pos_start) * np.clip(
                t / self.pos_env_s, 0.0, 1.0
            )
            frames_a = np.stack(
                [_select_mipmap(m, hz) for m in self._mipmaps_a], axis=0
            )
            frames_b = np.stack(
                [_select_mipmap(m, hz * detune_ratio) for m in self._mipmaps_b], axis=0
            )
            s_a = self._eval_transwave(frames_a, hz * t, pos_curve)
            s_b = self._eval_transwave(
                frames_b, hz * detune_ratio * t + 0.17, 1.0 - pos_curve
            )
            mix = (1.0 - self.osc_mix) * s_a + self.osc_mix * s_b
            env = _adsr(
                voice_n,
                gate_samp,
                self.attack_s,
                self.decay_s,
                self.sustain,
                self.release_s,
            )
            voice = (
                mix.astype(np.float32)
                * env
                * np.float32(self.output_gain * (0.35 + 0.65 * vel))
            )
            _mix_voice(out, voice, start_idx, pan=float(note.pan))

        out = _apply_liquid_lowpass(out, self.cutoff_hz, self.resonance, poles=2)
        if self.chorus_mix > 1e-4:
            out = _apply_stereo_chorus(
                out, rate_hz=0.58, depth_ms=4.5, mix=self.chorus_mix
            )
        return self._finalize(out, cc_events, tl, total_samples)


# ------------------------------------------------------------------ 8. SampleFieldSynth


def _build_procedural_sample_pool(seed: int) -> list[np.ndarray]:
    """Build a deterministic 6-sample procedural fallback pool (mono float32 arrays at 48 kHz)."""
    rng = np.random.default_rng(seed + 101)
    pool: list[np.ndarray] = []
    n = int(0.32 * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
    # 1. Glass chime, 2. Woody pluck, 3. Airy swell, 4. Bell ping, 5. Watery resonant click, 6. Harmonic hum
    recipes = [
        np.sin(2.0 * np.pi * 523.25 * t) * np.exp(-t * 9.0)
        + 0.4 * np.sin(2.0 * np.pi * 1318.5 * t) * np.exp(-t * 14.0),
        np.sin(2.0 * np.pi * 220.0 * (t + 0.04 * np.exp(-t * 25.0)))
        * np.exp(-t * 12.0),
        (np.sin(2.0 * np.pi * 329.63 * t) + 0.5 * np.sin(2.0 * np.pi * 493.88 * t))
        * np.sin(np.pi * t / 0.32),
        np.sin(
            2.0 * np.pi * 880.0 * t
            + 0.9 * np.sin(2.0 * np.pi * 2420.0 * t) * np.exp(-t * 18.0)
        )
        * np.exp(-t * 7.5),
        (rng.standard_normal(n) * 0.25 + np.sin(2.0 * np.pi * 640.0 * t))
        * np.exp(-t * 24.0),
        (np.sin(2.0 * np.pi * 261.63 * t) + 0.35 * np.sin(2.0 * np.pi * 392.0 * t))
        * np.exp(-t * 5.0),
    ]
    for arr in recipes:
        peak = float(np.max(np.abs(arr)))
        if peak > 1e-8:
            arr = arr / peak
        pool.append(arr.astype(np.float32))
    return pool


class SampleFieldSynth(_AquanodeBaseSynth):
    """Polyphonic generative sample-pool synth with randomized pan/rate/level and per-voice echo."""

    def __init__(
        self,
        *,
        samples: Sequence[AudioBuffer | np.ndarray] | None = None,
        chain_count: int = 3,
        pan_spread: float = 0.75,
        rate_jitter: float = 0.15,
        level_jitter: float = 0.3,
        echo_ms: float = 180.0,
        echo_feedback: float = 0.38,
        echo_mix: float = 0.32,
        seed: int = 42,
        output_gain: float = 0.75,
    ) -> None:
        self.chain_count = int(np.clip(chain_count, 1, 12))
        self.pan_spread = float(np.clip(pan_spread, 0.0, 1.0))
        self.rate_jitter = float(np.clip(rate_jitter, 0.0, 0.5))
        self.level_jitter = float(np.clip(level_jitter, 0.0, 0.8))
        self.echo_ms = float(np.clip(echo_ms, 15.0, 1200.0))
        self.echo_feedback = float(np.clip(echo_feedback, 0.0, 0.85))
        self.echo_mix = float(np.clip(echo_mix, 0.0, 1.0))
        self.seed = int(seed)
        self.output_gain = float(np.clip(output_gain, 0.05, 2.0))

        pool: list[np.ndarray] = []
        if samples:
            for item in samples:
                if isinstance(item, AudioBuffer):
                    mono = np.mean(item.data, axis=0, dtype=np.float32)
                else:
                    arr = np.asarray(item, dtype=np.float32)
                    mono = (
                        np.mean(arr, axis=0, dtype=np.float32)
                        if arr.ndim == 2
                        else arr.reshape(-1)
                    )
                if mono.size >= 8:
                    pool.append(mono.astype(np.float32))
        self._pool = pool if pool else _build_procedural_sample_pool(self.seed)

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "pan_spread": ParameterSpec(
                name="pan_spread", default=self.pan_spread, min_value=0.0, max_value=1.0
            ),
            "rate_jitter": ParameterSpec(
                name="rate_jitter",
                default=self.rate_jitter,
                min_value=0.0,
                max_value=0.5,
            ),
            "level_jitter": ParameterSpec(
                name="level_jitter",
                default=self.level_jitter,
                min_value=0.0,
                max_value=0.8,
            ),
            "echo_ms": ParameterSpec(
                name="echo_ms",
                default=self.echo_ms,
                min_value=15.0,
                max_value=1200.0,
                unit="ms",
            ),
            "echo_feedback": ParameterSpec(
                name="echo_feedback",
                default=self.echo_feedback,
                min_value=0.0,
                max_value=0.85,
            ),
            "echo_mix": ParameterSpec(
                name="echo_mix", default=self.echo_mix, min_value=0.0, max_value=1.0
            ),
            "output_gain": ParameterSpec(
                name="output_gain",
                default=self.output_gain,
                min_value=0.05,
                max_value=2.0,
            ),
        }

    @staticmethod
    def _resample_rate(mono: np.ndarray, rate: float) -> np.ndarray:
        from vibewhl.core.dsp import resample_mono_bandlimited

        return resample_mono_bandlimited(
            mono, max(0.15, float(rate)), sample_rate=SAMPLE_RATE, quality="HQ"
        )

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
        tuning: Any | None = None,
        param_automation: Mapping[str, Any] | None = None,
    ) -> AudioBuffer:
        from vibewhl.core.dsp import apply_onset_micro_ramp, apply_tail_fade_out

        echo_tail = (self.echo_ms * 0.001) * 3.0 if self.echo_mix > 0.0 else 0.0
        tl, out, total_samples = self._prepare_buffer(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            cc_events=cc_events,
            release_seconds=0.4 + echo_tail,
        )
        if total_samples == 0 or not notes:
            return self._finalize(out, cc_events, tl, total_samples)

        rng = np.random.default_rng(self.seed)
        delay_samp = max(1, round(self.echo_ms * 0.001 * SAMPLE_RATE))

        for note in notes:
            start_idx = tl.beats_to_samples(note.start_beat)
            if start_idx >= total_samples:
                continue
            vel = float(np.clip(note.velocity, 1, 127)) / 127.0
            hz = resolve_note_hz(note.pitch, note.fine_pitch_cents, tuning)
            base_rate = hz / 261.625565
            cursor = start_idx
            for _ in range(self.chain_count):
                if cursor >= total_samples:
                    break
                buf = self._pool[int(rng.integers(0, len(self._pool)))]
                rate = base_rate * float(
                    rng.uniform(1.0 - self.rate_jitter, 1.0 + self.rate_jitter)
                )
                grain = self._resample_rate(buf, rate)
                grain = apply_onset_micro_ramp(
                    grain, ramp_ms=1.0, sample_rate=SAMPLE_RATE
                )
                grain = apply_tail_fade_out(grain, fade_ms=3.0, sample_rate=SAMPLE_RATE)
                lvl = (
                    self.output_gain
                    * (0.4 + 0.6 * vel)
                    * 0.48
                    * float(rng.uniform(1.0 - self.level_jitter, 1.0))
                )
                pan = float(
                    np.clip(
                        note.pan + rng.uniform(-self.pan_spread, self.pan_spread),
                        -1.0,
                        1.0,
                    )
                )
                _mix_voice(out, grain * np.float32(lvl), cursor, pan=pan)

                # Per-voice stereo echo taps
                if self.echo_mix > 1e-4:
                    tap_gain = lvl * self.echo_mix
                    tap_pan = -pan * 0.85
                    for tap in range(1, 4):
                        tap_idx = cursor + tap * delay_samp
                        if tap_idx >= total_samples or tap_gain < 0.01:
                            break
                        _mix_voice(
                            out, grain * np.float32(tap_gain), tap_idx, pan=tap_pan
                        )
                        tap_gain *= self.echo_feedback
                        tap_pan = -tap_pan

                cursor += max(256, int(grain.size * 0.65))

        return self._finalize(out, cc_events, tl, total_samples)


# ------------------------------------------------------------------ 9. SoundscapeEcologySynth


class SoundscapeEcologySynth(_AquanodeBaseSynth):
    """Procedural Biophony (crickets/frogs/birds), Geophony (rain/wind), and Anthrophony (drones) synth."""

    def __init__(
        self,
        *,
        biophony: float = 0.65,
        geophony: float = 0.75,
        anthrophony: float = 0.25,
        weather: float = 0.45,
        climate: float = 0.5,
        stereo_width: float = 0.85,
        seed: int = 42,
        output_gain: float = 0.75,
    ) -> None:
        self.biophony = float(np.clip(biophony, 0.0, 1.0))
        self.geophony = float(np.clip(geophony, 0.0, 1.0))
        self.anthrophony = float(np.clip(anthrophony, 0.0, 1.0))
        self.weather = float(np.clip(weather, 0.0, 1.0))
        self.climate = float(np.clip(climate, 0.0, 1.0))
        self.stereo_width = float(np.clip(stereo_width, 0.0, 1.0))
        self.seed = int(seed)
        self.output_gain = float(np.clip(output_gain, 0.05, 2.0))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "biophony": ParameterSpec(
                name="biophony", default=self.biophony, min_value=0.0, max_value=1.0
            ),
            "geophony": ParameterSpec(
                name="geophony", default=self.geophony, min_value=0.0, max_value=1.0
            ),
            "anthrophony": ParameterSpec(
                name="anthrophony",
                default=self.anthrophony,
                min_value=0.0,
                max_value=1.0,
            ),
            "weather": ParameterSpec(
                name="weather", default=self.weather, min_value=0.0, max_value=1.0
            ),
            "climate": ParameterSpec(
                name="climate", default=self.climate, min_value=0.0, max_value=1.0
            ),
            "stereo_width": ParameterSpec(
                name="stereo_width",
                default=self.stereo_width,
                min_value=0.0,
                max_value=1.0,
            ),
            "output_gain": ParameterSpec(
                name="output_gain",
                default=self.output_gain,
                min_value=0.05,
                max_value=2.0,
            ),
        }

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
        tuning: Any | None = None,
        param_automation: Mapping[str, Any] | None = None,
    ) -> AudioBuffer:
        tl, out, total_samples = self._prepare_buffer(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            cc_events=cc_events,
            release_seconds=0.4,
        )
        if total_samples == 0:
            return self._finalize(out, cc_events, tl, total_samples)

        rng = np.random.default_rng(self.seed)
        t = np.arange(total_samples, dtype=np.float64) / float(SAMPLE_RATE)
        dur_s = float(total_samples) / float(SAMPLE_RATE)
        root_hz = (
            resolve_note_hz(notes[0].pitch, notes[0].fine_pitch_cents, tuning)
            if notes
            else 110.0
        )

        # 1. Geophony: wind gusts + rain texture
        if self.geophony > 1e-4:
            noise = rng.standard_normal((2, total_samples))
            wind_fc = float(280.0 + 1600.0 * self.weather)
            wind = _sosfilt(_rbj_lowpass_sos(wind_fc, 1.4), noise, axis=1)
            gust = 0.55 + 0.45 * np.sin(2.0 * np.pi * (0.22 + 0.35 * self.weather) * t)
            out += (wind * gust[np.newaxis, :] * (0.22 * self.geophony)).astype(
                np.float32
            )

        # 2. Biophony: crickets, frogs, and bird chirps
        if self.biophony > 1e-4:
            # Crickets: high-frequency AM pulse train (warmer climate -> faster chirp)
            cricket_hz = 4200.0 + 1200.0 * self.climate
            chirp_rate = 3.5 + 4.5 * self.climate
            cricket_gate = np.maximum(0.0, np.sin(2.0 * np.pi * chirp_rate * t)) ** 4
            cricket = (
                np.sin(2.0 * np.pi * cricket_hz * t)
                * cricket_gate
                * (0.14 * self.biophony)
            )
            _mix_voice(
                out, cricket.astype(np.float32), 0, pan=-0.55 * self.stereo_width
            )

            # Bird / frog vocalizations scattered deterministically
            n_calls = max(2, round(dur_s * (2.5 + 4.0 * self.biophony)))
            for _ in range(n_calls):
                pos = int(rng.integers(0, max(1, total_samples - 2048)))
                call_n = min(
                    total_samples - pos, int(rng.uniform(0.08, 0.24) * SAMPLE_RATE)
                )
                if call_n < 64:
                    continue
                ct = np.arange(call_n, dtype=np.float64) / float(SAMPLE_RATE)
                if rng.random() < 0.55:
                    # Bird chirp: descending/arched FM whistle
                    f_start = float(rng.uniform(1800.0, 3800.0))
                    f_end = f_start * float(rng.uniform(0.65, 1.35))
                    freq = np.linspace(f_start, f_end, call_n)
                    ph = np.cumsum(2.0 * np.pi * freq / float(SAMPLE_RATE))
                    call = np.sin(ph) * np.sin(
                        np.pi * ct / (call_n / float(SAMPLE_RATE))
                    )
                else:
                    # Frog croak: low resonant FM pulse
                    f_frog = float(rng.uniform(140.0, 340.0))
                    call = np.sin(
                        2.0 * np.pi * f_frog * ct
                        + 2.2 * np.sin(2.0 * np.pi * 28.0 * ct)
                    )
                    call *= np.sin(np.pi * ct / (call_n / float(SAMPLE_RATE)))
                pan = float(rng.uniform(-self.stereo_width, self.stereo_width))
                _mix_voice(
                    out, (call * 0.24 * self.biophony).astype(np.float32), pos, pan=pan
                )

        # 3. Anthrophony: subtle metallic drone / machinery hum tuned to root_hz
        if self.anthrophony > 1e-4:
            drone_f = max(45.0, min(220.0, root_hz * 0.5))
            drone = (
                0.55 * np.sin(2.0 * np.pi * drone_f * t)
                + 0.3 * np.sin(2.0 * np.pi * (drone_f * 2.01) * t)
                + 0.15 * np.sin(2.0 * np.pi * (drone_f * 3.97) * t)
            )
            lfo = 0.75 + 0.25 * np.sin(2.0 * np.pi * 0.17 * t)
            _mix_voice(
                out,
                (drone * lfo * (0.28 * self.anthrophony)).astype(np.float32),
                0,
                pan=0.2 * self.stereo_width,
            )

        # Smooth fade-in/out to avoid clicks
        fade_n = min(total_samples // 8, int(0.025 * SAMPLE_RATE))
        if fade_n > 1:
            ramp = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
            out[:, :fade_n] *= ramp[np.newaxis, :]
            out[:, -fade_n:] *= ramp[::-1][np.newaxis, :]

        out *= np.float32(self.output_gain)
        return self._finalize(out, cc_events, tl, total_samples)


# ------------------------------------------------------------------ 10. TidebreezeSynth

TIDEBREEZE_WAVES: tuple[str, ...] = (
    "airy_voice",
    "flute",
    "strings",
    "bell",
    "organ",
    "surf",
    "whale_song",
    "aquatic_pad",
)


def _render_tidebreeze_layer(
    wave_name: str,
    hz: float,
    t: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate a single spectral-recipe ROMpler layer."""
    n = t.size
    if wave_name == "airy_voice":
        # Vowel-formant harmonic stack + airy breath
        sig = (
            1.0 * np.sin(2.0 * np.pi * hz * t)
            + 0.55 * np.sin(2.0 * np.pi * 2.0 * hz * t)
            + 0.38 * np.sin(2.0 * np.pi * 3.0 * hz * t)
            + 0.22 * np.sin(2.0 * np.pi * 5.0 * hz * t)
        )
        breath = rng.standard_normal(n) * 0.08
        return sig * 0.45 + breath
    if wave_name == "flute":
        vib = 1.0 + 0.004 * np.sin(2.0 * np.pi * 5.2 * t)
        ph = np.cumsum(2.0 * np.pi * hz * vib / float(SAMPLE_RATE))
        return (
            0.78 * np.sin(ph) + 0.22 * np.sin(2.0 * ph) + rng.standard_normal(n) * 0.04
        )
    if wave_name == "strings":
        sig = np.zeros(n, dtype=np.float64)
        for det in (-0.006, 0.0, 0.006):
            f = hz * (1.0 + det)
            for h in range(1, 8):
                sig += (1.0 / h) * np.sin(2.0 * np.pi * f * h * t + h * 0.3)
        return sig * 0.22
    if wave_name == "bell":
        ratios = (1.0, 2.0, 2.756, 4.07, 5.404)
        decays = (1.8, 2.6, 3.8, 5.5, 7.2)
        sig = np.zeros(n, dtype=np.float64)
        for r, d in zip(ratios, decays, strict=True):
            sig += (1.0 / r) * np.sin(2.0 * np.pi * hz * r * t) * np.exp(-t * d)
        return sig * 0.6
    if wave_name == "organ":
        drawbars = (
            (0.5, 0.5),
            (1.0, 1.0),
            (1.5, 0.45),
            (2.0, 0.7),
            (3.0, 0.35),
            (4.0, 0.3),
        )
        sig = np.zeros(n, dtype=np.float64)
        for r, a in drawbars:
            sig += a * np.sin(2.0 * np.pi * hz * r * t)
        return sig * 0.32
    if wave_name == "surf":
        noise = rng.standard_normal(n)
        swell = 0.5 + 0.5 * np.sin(2.0 * np.pi * 0.25 * t)
        tone = 0.35 * np.sin(2.0 * np.pi * hz * t)
        return (noise * 0.35 * swell) + tone
    if wave_name == "whale_song":
        glide = hz * (
            1.0
            + 0.14 * np.sin(2.0 * np.pi * 0.65 * t)
            - 0.08 * np.clip(t / 1.5, 0.0, 1.0)
        )
        ph = np.cumsum(2.0 * np.pi * glide / float(SAMPLE_RATE))
        return 0.72 * np.sin(ph) + 0.28 * np.sin(2.0 * ph + 0.4)
    # aquatic_pad
    sig = np.zeros(n, dtype=np.float64)
    for h_mult, amp in ((1.0, 0.7), (1.5, 0.35), (2.0, 0.42), (3.0, 0.22), (4.0, 0.14)):
        mod = 0.003 * np.sin(2.0 * np.pi * (0.3 * h_mult) * t)
        sig += amp * np.sin(2.0 * np.pi * hz * h_mult * (1.0 + mod) * t)
    return sig * 0.52


class TidebreezeSynth(_AquanodeBaseSynth):
    """Dual-layer spectral-recipe ROMpler synth with 8 built-in waves, filter, and stereo chorus."""

    def __init__(
        self,
        *,
        layer_a: str = "aquatic_pad",
        layer_b: str = "airy_voice",
        layer_mix: float = 0.45,
        cutoff_hz: float = 6500.0,
        resonance: float = 0.22,
        chorus_mix: float = 0.32,
        attack_s: float = 0.04,
        decay_s: float = 0.45,
        sustain: float = 0.75,
        release_s: float = 0.55,
        seed: int = 42,
        output_gain: float = 0.74,
    ) -> None:
        la = layer_a.strip().lower()
        lb = layer_b.strip().lower()
        for label, val in (("layer_a", la), ("layer_b", lb)):
            if val not in TIDEBREEZE_WAVES:
                valid = ", ".join(TIDEBREEZE_WAVES)
                raise ParameterValidationError(
                    f"Unknown TidebreezeSynth {label} '{val}'. Available: {valid}"
                )
        self.layer_a = la
        self.layer_b = lb
        self.layer_mix = float(np.clip(layer_mix, 0.0, 1.0))
        self.cutoff_hz = float(np.clip(cutoff_hz, 80.0, 18000.0))
        self.resonance = float(np.clip(resonance, 0.0, 0.92))
        self.chorus_mix = float(np.clip(chorus_mix, 0.0, 1.0))
        self.attack_s = float(np.clip(attack_s, 0.001, 5.0))
        self.decay_s = float(np.clip(decay_s, 0.005, 8.0))
        self.sustain = float(np.clip(sustain, 0.0, 1.0))
        self.release_s = float(np.clip(release_s, 0.005, 8.0))
        self.seed = int(seed)
        self.output_gain = float(np.clip(output_gain, 0.05, 2.0))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "layer_mix": ParameterSpec(
                name="layer_mix", default=self.layer_mix, min_value=0.0, max_value=1.0
            ),
            "cutoff_hz": ParameterSpec(
                name="cutoff_hz",
                default=self.cutoff_hz,
                min_value=80.0,
                max_value=18000.0,
                unit="Hz",
            ),
            "resonance": ParameterSpec(
                name="resonance", default=self.resonance, min_value=0.0, max_value=0.92
            ),
            "chorus_mix": ParameterSpec(
                name="chorus_mix", default=self.chorus_mix, min_value=0.0, max_value=1.0
            ),
            "output_gain": ParameterSpec(
                name="output_gain",
                default=self.output_gain,
                min_value=0.05,
                max_value=2.0,
            ),
        }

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
        tuning: Any | None = None,
        param_automation: Mapping[str, Any] | None = None,
    ) -> AudioBuffer:
        tl, out, total_samples = self._prepare_buffer(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            cc_events=cc_events,
            release_seconds=self.release_s,
        )
        if total_samples == 0 or not notes:
            return self._finalize(out, cc_events, tl, total_samples)

        rng = np.random.default_rng(self.seed)
        cc_cache = (
            ChannelMidiCache(cc_events, None, tl, total_samples) if cc_events else None
        )
        for note in notes:
            start_idx, gate_samp = note_gate_samples(
                note,
                tl,
                min_samples=1,
                cc_cache=cc_cache,
                total_samples=total_samples,
            )
            if start_idx >= total_samples:
                continue
            rel_samp = round(self.release_s * SAMPLE_RATE)
            voice_n = min(total_samples - start_idx, gate_samp + rel_samp)
            if voice_n <= 0:
                continue

            hz = resolve_note_hz(note.pitch, note.fine_pitch_cents, tuning)
            vel = float(np.clip(note.velocity, 1, 127)) / 127.0
            t = np.arange(voice_n, dtype=np.float64) / float(SAMPLE_RATE)
            sig_a = _render_tidebreeze_layer(self.layer_a, hz, t, rng)
            sig_b = _render_tidebreeze_layer(self.layer_b, hz, t, rng)
            mix = (1.0 - self.layer_mix) * sig_a + self.layer_mix * sig_b
            env = _adsr(
                voice_n,
                gate_samp,
                self.attack_s,
                self.decay_s,
                self.sustain,
                self.release_s,
            )
            voice = (
                mix.astype(np.float32)
                * env
                * np.float32(self.output_gain * (0.35 + 0.65 * vel))
            )
            _mix_voice(out, voice, start_idx, pan=float(note.pan))

        out = _apply_liquid_lowpass(out, self.cutoff_hz, self.resonance, poles=2)
        if self.chorus_mix > 1e-4:
            out = _apply_stereo_chorus(
                out, rate_hz=0.52, depth_ms=5.0, mix=self.chorus_mix
            )
        return self._finalize(out, cc_events, tl, total_samples)


# ------------------------------------------------------------------ 11. TablaSynth

TABLA_BOLS: tuple[str, ...] = ("ghe", "na", "ta", "tin", "taka", "dha", "dhin")


class TablaSynth(_AquanodeBaseSynth):
    """Physically modelled dual-drum (bayan + dayan) tabla synthesizer with bol articulations."""

    def __init__(
        self,
        *,
        dayan_pitch_hz: float = 293.66,  # D4
        bayan_pitch_hz: float = 98.0,  # G2
        default_bol: str = "dha",
        pitch_slide: float = 0.55,
        sympathetic_ring: float = 0.45,
        seed: int = 42,
        output_gain: float = 0.82,
    ) -> None:
        bol = default_bol.strip().lower()
        if bol not in TABLA_BOLS:
            valid = ", ".join(TABLA_BOLS)
            raise ParameterValidationError(
                f"Unknown TablaSynth bol '{default_bol}'. Available: {valid}"
            )
        self.dayan_pitch_hz = float(np.clip(dayan_pitch_hz, 140.0, 650.0))
        self.bayan_pitch_hz = float(np.clip(bayan_pitch_hz, 55.0, 220.0))
        self.default_bol = bol
        self.pitch_slide = float(np.clip(pitch_slide, 0.0, 1.0))
        self.sympathetic_ring = float(np.clip(sympathetic_ring, 0.0, 1.0))
        self.seed = int(seed)
        self.output_gain = float(np.clip(output_gain, 0.05, 2.0))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "dayan_pitch_hz": ParameterSpec(
                name="dayan_pitch_hz",
                default=self.dayan_pitch_hz,
                min_value=140.0,
                max_value=650.0,
                unit="Hz",
            ),
            "bayan_pitch_hz": ParameterSpec(
                name="bayan_pitch_hz",
                default=self.bayan_pitch_hz,
                min_value=55.0,
                max_value=220.0,
                unit="Hz",
            ),
            "pitch_slide": ParameterSpec(
                name="pitch_slide",
                default=self.pitch_slide,
                min_value=0.0,
                max_value=1.0,
            ),
            "sympathetic_ring": ParameterSpec(
                name="sympathetic_ring",
                default=self.sympathetic_ring,
                min_value=0.0,
                max_value=1.0,
            ),
            "output_gain": ParameterSpec(
                name="output_gain",
                default=self.output_gain,
                min_value=0.05,
                max_value=2.0,
            ),
        }

    def _bol_for_pitch(self, midi_pitch: int) -> str:
        # Map standard MIDI notes around C3 (48..54) or pitch-class cycling to all 7 bols
        idx = (int(midi_pitch) - 48) % len(TABLA_BOLS)
        return TABLA_BOLS[idx]

    def _synth_bayan(
        self, t: np.ndarray, vel: float, *, damped: bool = False
    ) -> np.ndarray:
        """Synthesize bass bayan drum with velocity-responsive palm pitch slide."""
        slide_depth = self.pitch_slide * (0.25 + 0.55 * vel)
        freq = self.bayan_pitch_hz * (
            1.0
            + 0.35 * np.exp(-t * 32.0)
            + slide_depth * np.sin(np.pi * np.clip(t / 0.28, 0.0, 1.0))
        )
        ph = np.cumsum(2.0 * np.pi * freq / float(SAMPLE_RATE))
        decay = 16.0 if damped else 4.2
        body = np.sin(ph) * np.exp(-t * decay) + 0.28 * np.sin(2.0 * ph) * np.exp(
            -t * (decay * 1.8)
        )
        return body

    def _synth_dayan(
        self,
        t: np.ndarray,
        vel: float,
        rng: np.random.Generator,
        *,
        ring_mode: str = "na",
    ) -> np.ndarray:
        """Synthesize treble dayan drum with syahi harmonic membrane modes."""
        f0 = self.dayan_pitch_hz
        # Loaded circular membrane (syahi) creates near-harmonic overtones (1, 2, 3, 4)
        if ring_mode == "taka":
            decay = 28.0
            modes = ((1.0, 0.4), (2.12, 0.55), (3.35, 0.45), (4.8, 0.35))
        elif ring_mode == "tin":
            decay = 4.0
            modes = ((1.0, 0.9), (1.99, 0.48), (2.98, 0.24), (3.97, 0.12))
        elif ring_mode == "ta":
            decay = 8.5
            modes = ((1.0, 0.65), (2.0, 0.72), (3.01, 0.42), (4.03, 0.25))
        else:  # "na"
            decay = 5.5
            modes = ((1.0, 0.8), (2.0, 0.68), (3.0, 0.35), (4.01, 0.18))

        sig = np.zeros(t.size, dtype=np.float64)
        for idx, (ratio, amp) in enumerate(modes):
            sig += (
                amp
                * np.sin(2.0 * np.pi * f0 * ratio * t)
                * np.exp(-t * decay * (1.0 + 0.4 * idx))
            )
        # Crisp finger-slap transient
        slap = rng.standard_normal(t.size) * np.exp(-t * 140.0) * (0.28 + 0.25 * vel)
        # Sympathetic ring
        if self.sympathetic_ring > 1e-4:
            sym = (
                np.sin(2.0 * np.pi * f0 * 2.0 * t + 0.5)
                * np.exp(-t * 2.6)
                * (0.16 * self.sympathetic_ring)
            )
            sig += sym
        return sig + slap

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
        tuning: Any | None = None,
        param_automation: Mapping[str, Any] | None = None,
    ) -> AudioBuffer:
        tl, out, total_samples = self._prepare_buffer(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            cc_events=cc_events,
            release_seconds=0.75,
        )
        if total_samples == 0 or not notes:
            return self._finalize(out, cc_events, tl, total_samples)

        rng = np.random.default_rng(self.seed)
        hit_n = round(0.72 * SAMPLE_RATE)
        tuning_ratio = (
            resolve_note_hz(69, tuning=tuning) / 440.0 if tuning is not None else 1.0
        )
        orig_dayan = self.dayan_pitch_hz
        orig_bayan = self.bayan_pitch_hz
        if tuning_ratio != 1.0:
            self.dayan_pitch_hz = orig_dayan * tuning_ratio
            self.bayan_pitch_hz = orig_bayan * tuning_ratio
        try:
            for note in notes:
                start_idx = tl.beats_to_samples(note.start_beat)
                if start_idx >= total_samples:
                    continue
                voice_n = min(total_samples - start_idx, hit_n)
                if voice_n <= 0:
                    continue
                vel = float(np.clip(note.velocity, 1, 127)) / 127.0
                t = np.arange(voice_n, dtype=np.float64) / float(SAMPLE_RATE)
                bol = (
                    self._bol_for_pitch(note.pitch)
                    if len(notes) > 1 or note.pitch != 60
                    else self.default_bol
                )

                bayan = np.zeros(voice_n, dtype=np.float64)
                dayan = np.zeros(voice_n, dtype=np.float64)
                if bol == "ghe":
                    bayan = self._synth_bayan(t, vel, damped=False)
                elif bol == "na":
                    dayan = self._synth_dayan(t, vel, rng, ring_mode="na")
                elif bol == "ta":
                    dayan = self._synth_dayan(t, vel, rng, ring_mode="ta")
                elif bol == "tin":
                    dayan = self._synth_dayan(t, vel, rng, ring_mode="tin")
                elif bol == "taka":
                    dayan = self._synth_dayan(t, vel, rng, ring_mode="taka")
                    bayan = self._synth_bayan(t, vel, damped=True) * 0.45
                elif bol == "dha":
                    bayan = self._synth_bayan(t, vel, damped=False)
                    dayan = self._synth_dayan(t, vel, rng, ring_mode="na")
                else:  # dhin
                    bayan = self._synth_bayan(t, vel, damped=False)
                    dayan = self._synth_dayan(t, vel, rng, ring_mode="tin")

                # Natural stereo placement: bayan slightly left, dayan slightly right
                gain = self.output_gain * (0.35 + 0.65 * vel) * 0.16
                stereo_v = np.zeros((2, voice_n), dtype=np.float32)
                stereo_v[0] = ((bayan * 0.78 + dayan * 0.45) * gain).astype(np.float32)
                stereo_v[1] = ((bayan * 0.45 + dayan * 0.78) * gain).astype(np.float32)
                _mix_voice(out, stereo_v, start_idx)
        finally:
            self.dayan_pitch_hz = orig_dayan
            self.bayan_pitch_hz = orig_bayan

        return self._finalize(out, cc_events, tl, total_samples)


__all__ = [
    "DX7_ALGORITHMS",
    "DX7_FACTORY_PATCHES",
    "PHIZM_ARCHETYPES",
    "TABLA_BOLS",
    "TIDEBREEZE_WAVES",
    "AliasSynth",
    "AlphaBetaSynth",
    "CombWeaveSynth",
    "DX7Synth",
    "DropletsSynth",
    "FM12Synth",
    "PhizmOscSynth",
    "SampleFieldSynth",
    "SoundscapeEcologySynth",
    "TablaSynth",
    "TidebreezeSynth",
]
