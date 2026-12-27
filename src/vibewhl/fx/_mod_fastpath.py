"""Per-sample vectorized and DF-I biquad modulation fast paths for FXChain."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer

if TYPE_CHECKING:
    from vibewhl.core.timeline import Timeline
    from vibewhl.fx._stage import FXStage


def _smooth_enabled_mask(on_mask: np.ndarray, ramp_samples: int = 32) -> np.ndarray:
    """Convert a boolean enable curve into a click-free [0, 1] float32 blend mask."""
    mask = on_mask.astype(np.float32)
    n = mask.size
    r = min(max(0, int(ramp_samples)), n // 2)
    if r <= 1 or n < 4 or bool(np.all(on_mask)) or not bool(np.any(on_mask)):
        return mask
    transitions = np.flatnonzero(on_mask[1:] != on_mask[:-1]) + 1
    out = mask.copy()
    for t in transitions:
        start = max(0, int(t) - r // 2)
        end = min(n, start + r)
        span = end - start
        if span <= 1:
            continue
        out[start:end] = np.linspace(
            0.0 if on_mask[t] else 1.0,
            1.0 if on_mask[t] else 0.0,
            span,
            dtype=np.float32,
        )
    return out


def _apply_stage_mix_curve(
    dry: AudioBuffer,
    wet: AudioBuffer,
    mix_curve: np.ndarray,
    *,
    stage: FXStage | None = None,
) -> AudioBuffer:
    from vibewhl.fx._stage import align_dry_for_stage

    dry_src = align_dry_for_stage(stage, dry)
    length = max(dry_src.num_samples, wet.num_samples)
    dry_aligned = dry_src.pad_or_trim(length)
    wet_aligned = wet.pad_or_trim(length)
    m = np.asarray(mix_curve, dtype=np.float32).reshape(-1)
    m = np.pad(m, (0, length - m.size), mode="edge") if m.size < length else m[:length]
    m = np.clip(m, 0.0, 1.0)[np.newaxis, :]
    out = (
        dry_aligned.data.astype(np.float32) * (1.0 - m)
        + wet_aligned.data.astype(np.float32) * m
    )
    return AudioBuffer(out.astype(np.float32))


def try_modulate_stage_fastpath(
    stage: FXStage,
    current: AudioBuffer,
    varying: dict[str, np.ndarray],
    const_overrides: dict[str, float],
    n: int,
    *,
    timeline: Timeline | None = None,
    sidechain_trigger: AudioBuffer | None = None,
) -> AudioBuffer | None:
    """Apply per-sample gain or DF-I biquad modulation when supported.

    Returns the processed wet ``AudioBuffer`` if handled, or ``None`` to fall
    back to sub-block stepping.
    """
    stage_kind = stage.method_name or stage.name
    if stage_kind == "gain" and set(varying) <= {"gain_db"}:
        gain_db_arr = np.asarray(varying["gain_db"], dtype=np.float64)
        lin = np.power(10.0, gain_db_arr / 20.0).astype(np.float32)
        out_gain = current.data.astype(np.float32, copy=False) * lin[np.newaxis, :]
        return AudioBuffer(out_gain)

    if getattr(stage.processor, "_is_audio_effect_rack", False):
        rack_curves: dict[str, np.ndarray] = {}
        for k, v in varying.items():
            rack_curves[k] = np.asarray(v, dtype=np.float64)
        for k, val in const_overrides.items():
            if k not in rack_curves:
                rack_curves[k] = np.full(n, float(val), dtype=np.float64)
        return stage.processor.process(
            current,
            param_curves=rack_curves,
            timeline=timeline,
            sidechain_trigger=sidechain_trigger,
        )

    if stage_kind == "binaural_pan" and set(varying) <= {
        "azimuth_deg",
        "elevation_deg",
        "distance_m",
    }:
        from vibewhl.fx.spatial import _binaural_pan_modulated

        az_arr = (
            np.asarray(varying["azimuth_deg"], dtype=np.float64)
            if "azimuth_deg" in varying
            else np.full(
                n,
                float(
                    const_overrides.get(
                        "azimuth_deg", stage.params.get("azimuth_deg", 0.0)
                    )
                ),
                dtype=np.float64,
            )
        )
        el_arr = (
            np.asarray(varying["elevation_deg"], dtype=np.float64)
            if "elevation_deg" in varying
            else np.full(
                n,
                float(
                    const_overrides.get(
                        "elevation_deg", stage.params.get("elevation_deg", 0.0)
                    )
                ),
                dtype=np.float64,
            )
        )
        dist_arr = (
            np.asarray(varying["distance_m"], dtype=np.float64)
            if "distance_m" in varying
            else np.full(
                n,
                float(
                    const_overrides.get(
                        "distance_m", stage.params.get("distance_m", 1.0)
                    )
                ),
                dtype=np.float64,
            )
        )
        return _binaural_pan_modulated(
            current,
            azimuth_curve=az_arr,
            elevation_curve=el_arr,
            distance_curve=dist_arr,
            head_radius_m=float(stage.params.get("head_radius_m", 0.0875)),
            mono_below_hz=float(stage.params.get("mono_below_hz", 120.0)),
            mix=float(const_overrides.get("mix", stage.params.get("mix", 1.0))),
        )

    if stage_kind not in (
        "lowpass",
        "highpass",
        "peak_eq",
        "low_shelf",
        "high_shelf",
        "resonant_filter",
    ):
        return None

    from vibewhl.core._biquad import (
        rbj_high_shelf_coeffs,
        rbj_low_shelf_coeffs,
        rbj_peaking_coeffs,
        rbj_section_coeffs_var_q,
    )
    from vibewhl.core.dsp import timevarying_biquad_run

    def _curve_for(p_name: str, default_val: float) -> np.ndarray:
        if p_name in varying:
            return np.asarray(varying[p_name], dtype=np.float64)
        val = float(const_overrides.get(p_name, default_val))
        return np.full(n, val, dtype=np.float64)

    if stage_kind in ("lowpass", "highpass") and set(varying) <= {"cutoff_hz"}:
        fc_arr = _curve_for("cutoff_hz", stage.get_param("cutoff_hz"))
        kind_id = 3 if stage_kind == "lowpass" else 4
        b0, b1, b2, a1, a2 = rbj_section_coeffs_var_q(
            fc_arr, kind_id, np.full(n, 0.70710678, dtype=np.float64)
        )
        y = timevarying_biquad_run(
            current.data.astype(np.float64),
            (
                b0[np.newaxis, :],
                b1[np.newaxis, :],
                b2[np.newaxis, :],
                a1[np.newaxis, :],
                a2[np.newaxis, :],
            ),
        )
        return AudioBuffer(y.astype(np.float32))

    if stage_kind in ("peak_eq", "low_shelf", "high_shelf") and set(varying) <= {
        "cutoff_hz",
        "gain_db",
        "q",
    }:
        fc_arr = _curve_for("cutoff_hz", stage.get_param("cutoff_hz"))
        gain_arr = _curve_for("gain_db", stage.get_param("gain_db"))
        q_arr = _curve_for("q", stage.get_param("q"))
        if stage_kind == "peak_eq":
            b0, b1, b2, a1, a2 = rbj_peaking_coeffs(fc_arr, gain_arr, q_arr)
        elif stage_kind == "low_shelf":
            b0, b1, b2, a1, a2 = rbj_low_shelf_coeffs(fc_arr, gain_arr, q_arr)
        else:
            b0, b1, b2, a1, a2 = rbj_high_shelf_coeffs(fc_arr, gain_arr, q_arr)
        y = timevarying_biquad_run(
            current.data.astype(np.float64),
            (
                b0[np.newaxis, :],
                b1[np.newaxis, :],
                b2[np.newaxis, :],
                a1[np.newaxis, :],
                a2[np.newaxis, :],
            ),
        )
        return AudioBuffer(y.astype(np.float32))

    if stage_kind == "resonant_filter" and set(varying) <= {
        "cutoff_hz",
        "q",
        "resonance",
        "drive",
        "mix",
    }:
        fc_arr = _curve_for("cutoff_hz", stage.get_param("cutoff_hz"))
        if "q" in varying:
            q_arr = np.asarray(varying["q"], dtype=np.float64)
        elif "resonance" in varying:
            res = np.clip(np.asarray(varying["resonance"], dtype=np.float64), 0.0, 0.99)
            q_arr = 0.70710678 / np.maximum(0.05, 1.0 - res)
        else:
            q_val = float(const_overrides.get("q", stage.params.get("q", 0.70710678)))
            q_arr = np.full(n, q_val, dtype=np.float64)
        mode_str = str(stage.params.get("mode", "lowpass")).strip().lower()
        kind_map = {
            "lowpass": 0,
            "lp": 0,
            "highpass": 1,
            "hp": 1,
            "bandpass": 2,
            "bp": 2,
            "notch": 5,
        }
        kind_id = kind_map.get(mode_str, 0)
        slope_val = int(stage.params.get("slope", 12))
        nsec = 2 if slope_val >= 24 else 1
        b0, b1, b2, a1, a2 = rbj_section_coeffs_var_q(fc_arr, kind_id, q_arr)
        y = timevarying_biquad_run(
            current.data.astype(np.float64),
            (
                np.repeat(b0[np.newaxis, :], nsec, axis=0),
                np.repeat(b1[np.newaxis, :], nsec, axis=0),
                np.repeat(b2[np.newaxis, :], nsec, axis=0),
                np.repeat(a1[np.newaxis, :], nsec, axis=0),
                np.repeat(a2[np.newaxis, :], nsec, axis=0),
            ),
        )
        drive_val = float(const_overrides.get("drive", stage.params.get("drive", 0.0)))
        if "drive" in varying:
            drv = np.maximum(0.0, np.asarray(varying["drive"], dtype=np.float64))
            gain_d = 1.0 + drv * 3.0
            y = np.tanh(y * gain_d[np.newaxis, :]) / np.maximum(
                np.tanh(gain_d[np.newaxis, :]), 1e-6
            )
        elif drive_val > 0.0:
            gain_d_val = 1.0 + drive_val * 3.0
            y = np.tanh(y * gain_d_val) / max(float(np.tanh(gain_d_val)), 1e-6)
        if "mix" in varying:
            m_arr = np.clip(np.asarray(varying["mix"], dtype=np.float64), 0.0, 1.0)[
                np.newaxis, :
            ]
            y = (1.0 - m_arr) * current.data.astype(np.float64) + m_arr * y
        else:
            m_val = float(
                np.clip(
                    const_overrides.get("mix", stage.params.get("mix", 1.0)),
                    0.0,
                    1.0,
                )
            )
            if m_val < 1.0:
                y = (1.0 - m_val) * current.data.astype(np.float64) + m_val * y
        return AudioBuffer(y.astype(np.float32))

    return None


def clamp_stage_param_value(stage: FXStage, raw_param: str, val: float) -> float | int:
    """Clamp a modulated parameter value to ``FXStageDescriptor.param_ranges``."""
    from vibewhl.fx._descriptors import FX_STAGE_REGISTRY

    p_key = stage.param_name(str(raw_param))
    desc = FX_STAGE_REGISTRY.get(stage.method_name or stage.name)
    clamped = float(val)
    if desc is not None:
        bounds = desc.param_ranges.get(p_key) or desc.param_ranges.get(str(raw_param))
        if bounds is not None:
            lo, hi = bounds
            if lo is not None and clamped < float(lo):
                clamped = float(lo)
            if hi is not None and clamped > float(hi):
                clamped = float(hi)
    cur = stage.params.get(p_key)
    if (
        isinstance(cur, int)
        and not isinstance(cur, bool)
        and not (str(raw_param) == "sample_rate" and p_key == "sample_rate_div")
    ):
        rounded = round(clamped)
        if desc is not None:
            bounds = desc.param_ranges.get(p_key) or desc.param_ranges.get(
                str(raw_param)
            )
            if bounds is not None:
                lo, hi = bounds
                if lo is not None and rounded < float(lo):
                    rounded = int(np.ceil(float(lo)))
                if hi is not None and rounded > float(hi):
                    rounded = int(np.floor(float(hi)))
        return int(rounded)
    return clamped


def modulate_stage_ola(
    stage: FXStage,
    current: AudioBuffer,
    varying: dict[str, np.ndarray],
    const_overrides: dict[str, float],
    n: int,
    process_stage_fn: Any,
    sidechain_trigger: AudioBuffer | None = None,
    timeline: Timeline | None = None,
) -> AudioBuffer:
    """Overlap-add sub-block fallback for stateless modulated callable stages."""
    ola_hop = min(1024, max(64, n // 4 if n >= 256 else 64))
    block = 2 * ola_hop
    pad_in = np.zeros((2, ola_hop + n + ola_hop), dtype=np.float32)
    pad_in[:, ola_hop : ola_hop + n] = current.data
    pad_trig: np.ndarray | None = None
    if sidechain_trigger is not None:
        trig_data = sidechain_trigger.pad_or_trim(n).data
        pad_trig = np.zeros((2, ola_hop + n + ola_hop), dtype=np.float32)
        pad_trig[:, ola_hop : ola_hop + n] = trig_data
    out_pad = np.zeros_like(pad_in)
    win_acc = np.zeros(pad_in.shape[1], dtype=np.float32)
    k = np.arange(block, dtype=np.float32)
    win = 0.5 - 0.5 * np.cos(2.0 * np.pi * k / float(block))
    center = 0
    temp_stage = None
    warned_fallbacks: set[tuple[str, tuple[str, ...]]] = set()
    while center - ola_hop < n:
        p0 = center
        seg = pad_in[:, p0 : p0 + block]
        if seg.shape[1] < block:
            seg = np.pad(seg, ((0, 0), (0, block - seg.shape[1])))
        block_trig: AudioBuffer | None = None
        if pad_trig is not None:
            t_seg = pad_trig[:, p0 : p0 + block]
            if t_seg.shape[1] < block:
                t_seg = np.pad(t_seg, ((0, 0), (0, block - t_seg.shape[1])))
            block_trig = AudioBuffer(t_seg.copy())
        sample_idx = min(n - 1, max(0, center))
        overrides = {p: float(v[sample_idx]) for p, v in varying.items()}
        block_overrides: dict[str, Any] = {
            _rk: clamp_stage_param_value(stage, str(_rk), float(_val))
            for _rk, _val in {**const_overrides, **overrides}.items()
        }
        try:
            if temp_stage is None:
                temp_stage = stage.fresh_stage(block_overrides)
                temp_stage.enabled = True
                temp_stage.mix = 1.0
            else:
                for _rk, _val in block_overrides.items():
                    temp_stage.set_param(str(_rk), _val)
            wet_buf = process_stage_fn(
                temp_stage,
                AudioBuffer(seg.copy()),
                timeline=timeline,
                sidechain_trigger=block_trig,
            )
            wet_arr = wet_buf.pad_or_trim(block).data.astype(np.float32)
        except (KeyError, ValueError, TypeError, RuntimeError) as exc:
            _warn_modulation_fallback(
                stage.name, block_overrides.keys(), exc, warned_fallbacks
            )
            wet_arr = (
                stage.process_wet(AudioBuffer(seg.copy()))
                .pad_or_trim(block)
                .data.astype(np.float32)
            )
        valid_end = min(pad_in.shape[1], p0 + block)
        if valid_end > p0:
            ln = valid_end - p0
            out_pad[:, p0:valid_end] += wet_arr[:, :ln] * win[:ln][np.newaxis, :]
            win_acc[p0:valid_end] += win[:ln]
        center += ola_hop
    denom = np.maximum(win_acc[ola_hop : ola_hop + n], 1e-6)
    result = out_pad[:, ola_hop : ola_hop + n] / denom[np.newaxis, :]
    return AudioBuffer(result.astype(np.float32))


def _validate_chain_streaming(
    chain: Any, *, allow_stateful_callables: bool = False
) -> None:
    """Raise ``NotImplementedError`` if any active or modulated stage is unsafe for streaming."""
    if allow_stateful_callables:
        return
    from vibewhl.fx._stage import FXStage

    mod_enabled_indices: set[int] = set()
    mod_mix_indices: set[int] = set()
    for entry in chain._param_modulations:
        stage_ref = entry["stage"]
        if isinstance(stage_ref, FXStage):
            try:
                m_idx = chain._resolve_stage_index(stage_ref)
            except IndexError:
                continue
            m_stage = stage_ref
        else:
            m_idx = int(stage_ref)
            if not (0 <= m_idx < len(chain._stages)):
                continue
            m_stage = chain._stages[m_idx]
        pname = m_stage.param_name(entry["param"])
        if pname == "enabled":
            mod_enabled_indices.add(m_idx)
        elif m_stage._is_stage_mix_param(pname):
            mod_mix_indices.add(m_idx)
    incompatible: list[str] = []
    for idx, stage in enumerate(chain._stages):
        if not stage.enabled and idx not in mod_enabled_indices:
            continue
        if stage.mix <= 0.0 and idx not in mod_mix_indices:
            continue
        ok, label = chain._is_stage_stream_safe(stage)
        if not ok:
            incompatible.append(label)
    if incompatible:
        joined = ", ".join(incompatible)
        raise NotImplementedError(
            f"FXChain streaming mode (reset=False / process_file) does not support "
            f"stateful non-Pedalboard stage(s): {joined}. Use Pedalboard plugin stages, "
            f"certified memoryless stages, or pass allow_stateful_callables=True to opt out."
        )


def _stream_process_file(
    chain: Any,
    input_path: Any,
    output_path: Any,
    *,
    chunk_frames: int = SAMPLE_RATE,
    tail_seconds: float = 0.0,
    output_format: str | None = None,
    quality: str | float | None = None,
    bit_depth: int | str | None = None,
    dither: Any = "auto",
    dither_seed: int | None = 0,
    clip_guard: Any = "warn",
    allow_stateful_callables: bool = False,
) -> Any:
    """Stream an audio file through ``chain`` in bounded memory."""
    from pathlib import Path

    from vibewhl.core.stream import AudioStreamReader, AudioStreamWriter
    from vibewhl.fx.validation import validate_non_negative

    if (
        isinstance(chunk_frames, bool)
        or not isinstance(chunk_frames, int)
        or chunk_frames <= 0
    ):
        raise ValueError(
            f"chunk_frames must be a positive integer, got {chunk_frames!r}"
        )
    tail_sec = validate_non_negative("tail_seconds", tail_seconds)

    chain.validate_streaming(allow_stateful_callables=allow_stateful_callables)
    chain.reset()

    out = Path(output_path)
    sample_offset = 0
    total_input_samples = 0
    written_samples = 0
    tail_samples = round(tail_sec * SAMPLE_RATE)
    with (
        AudioStreamReader(input_path, target_sample_rate=SAMPLE_RATE) as reader,
        AudioStreamWriter(
            out,
            sample_rate=SAMPLE_RATE,
            format=output_format,
            quality=quality,
            bit_depth=bit_depth,
            dither=dither,
            dither_seed=dither_seed,
            clip_guard=clip_guard,
        ) as writer,
    ):
        for chunk in reader.iter_chunks(chunk_frames):
            out_chunk = chain.process(
                chunk,
                reset=False,
                allow_stateful_callables=allow_stateful_callables,
                sample_offset=sample_offset,
            )
            if out_chunk.num_samples > 0:
                writer.write(out_chunk)
                written_samples += out_chunk.num_samples
            sample_offset += chunk.num_samples
            total_input_samples += chunk.num_samples

        remaining_tail = tail_samples
        while remaining_tail > 0:
            n = min(chunk_frames, remaining_tail)
            out_chunk = chain.process(
                AudioBuffer.silence(n),
                reset=False,
                allow_stateful_callables=allow_stateful_callables,
                sample_offset=sample_offset,
            )
            if out_chunk.num_samples > 0:
                writer.write(out_chunk)
                written_samples += out_chunk.num_samples
            sample_offset += n
            remaining_tail -= n

        expected_total = total_input_samples + tail_samples
        flush_iters = 0
        while written_samples < expected_total and flush_iters < 16:
            missing = expected_total - written_samples
            flush_n = min(chunk_frames, max(missing, 1024))
            flushed = chain.process(
                AudioBuffer.silence(flush_n),
                reset=False,
                allow_stateful_callables=allow_stateful_callables,
                sample_offset=sample_offset,
            )
            sample_offset += flush_n
            flush_iters += 1
            if flushed.num_samples == 0:
                break
            take = min(flushed.num_samples, expected_total - written_samples)
            if take > 0:
                writer.write(
                    flushed.pad_or_trim(take) if take < flushed.num_samples else flushed
                )
                written_samples += take

    return out


def _warn_modulation_fallback(
    stage_name: str,
    param_names: Any,
    exc: Exception,
    warned: set[tuple[str, tuple[str, ...]]] | None = None,
) -> None:
    """Emit a deduplicated UserWarning when modulation falls back to unmodulated audio."""
    import warnings

    keys = tuple(sorted(str(p) for p in param_names))
    sig = (str(stage_name), keys)
    if warned is not None:
        if sig in warned:
            return
        warned.add(sig)
    joined = ", ".join(keys) or "(unknown)"
    warnings.warn(
        f"Modulation fallback on FX stage '{stage_name}' (param(s): {joined}): {exc}",
        UserWarning,
        stacklevel=3,
    )


def _pb_stage_tail(stage: FXStage, *, reset: bool) -> tuple[int, bool]:
    """Return ``(tail_samples, apply_fade)`` for a Pedalboard Delay/Reverb stage."""
    if not reset:
        return 0, False
    p_tail = bool(stage.params.get("preserve_tail", False))
    t_sec = stage.params.get("tail_sec", None)
    if not p_tail and t_sec is None:
        return 0, False
    from pedalboard import Delay as _PBDelay
    from pedalboard import Reverb as _PBReverb

    from vibewhl.core.dsp import (
        MAX_AUTO_TAIL_SEC,
        estimate_delay_tail_sec,
        validate_tail_sec,
    )

    proc = stage.processor
    if isinstance(proc, _PBDelay):
        nat_sec = estimate_delay_tail_sec(
            float(getattr(proc, "delay_seconds", 0.25)),
            float(getattr(proc, "feedback", 0.25)),
            max_sec=MAX_AUTO_TAIL_SEC,
        )
    elif isinstance(proc, _PBReverb):
        room = float(getattr(proc, "room_size", 0.5))
        nat_sec = min(MAX_AUTO_TAIL_SEC, 0.5 + 8.0 * max(0.0, room))
    else:
        return 0, False
    val_sec = validate_tail_sec(t_sec)
    if val_sec is not None:
        samps = round(val_sec * SAMPLE_RATE)
        return samps, samps > 0
    samps = round(nat_sec * SAMPLE_RATE)
    return samps, samps > 0


def clamp_param_curve(
    arr: np.ndarray,
    desc: Any,
    param: str,
    raw_param: Any,
    *,
    was_f32: bool = False,
) -> np.ndarray:
    """Clamp a modulated float64 parameter curve to descriptor ``param_ranges``."""
    if desc is None:
        return arr
    bounds = desc.param_ranges.get(param) or desc.param_ranges.get(str(raw_param))
    if bounds is None:
        return arr
    lo, hi = bounds
    if was_f32:
        arr = arr.copy()
        if lo is not None:
            lo_f = float(lo)
            tol_lo = max(1e-6, abs(lo_f) * 1e-5)
            arr = np.where(np.abs(arr - lo_f) <= tol_lo, lo_f, arr)
        if hi is not None:
            hi_f = float(hi)
            tol_hi = max(1e-6, abs(hi_f) * 1e-5)
            arr = np.where(np.abs(arr - hi_f) <= tol_hi, hi_f, arr)
    if lo is not None:
        arr = np.maximum(arr, float(lo))
    if hi is not None:
        arr = np.minimum(arr, float(hi))
    return arr


def _is_stage_stream_safe(stage: FXStage) -> tuple[bool, str]:
    """Return ``(is_safe, label)`` for streaming / ``reset=False`` execution."""
    from pedalboard import PitchShift

    from vibewhl.fx._descriptors import FX_STAGE_REGISTRY

    if isinstance(stage.processor, PitchShift):
        return False, f"{stage.name} (Pedalboard PitchShift is not stream-safe)"
    if stage.is_plugin or stage.stream_safe:
        return True, ""
    key = stage.method_name or stage.name
    desc = FX_STAGE_REGISTRY.get(key)
    if desc is not None and desc.stream_safe:
        if key == "stereo_width" and stage.params.get("mono_below_hz") is not None:
            return (
                False,
                f"{stage.name} (mono_below_hz uses a stateful crossover filter)",
            )
        return True, ""
    return False, stage.name
