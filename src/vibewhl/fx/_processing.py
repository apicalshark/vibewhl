"""Audio processing, parameter modulation, and streaming methods for FXChain."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from pedalboard import Pedalboard, Reverb

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.fx._descriptors import FX_STAGE_REGISTRY
from vibewhl.fx._pedalboard import run_pedalboard
from vibewhl.fx._stage import FXStage
from vibewhl.fx._stage_meta import _PLUGIN_ATTR_MAP, ParallelFX
from vibewhl.fx.validation import validate_non_negative

if TYPE_CHECKING:
    from vibewhl.core.timeline import Timeline
    from vibewhl.fx._chain_typing import _FXChainMixinHost
    from vibewhl.fx.chain import FXChain
else:
    _FXChainMixinHost = object


class _FXChainProcessingMixin(_FXChainMixinHost):
    """Mixin implementing FXChain audio processing, modulation, and streaming."""

    @staticmethod
    def _apply_stage_mix(
        stage: FXStage, dry: AudioBuffer, wet: AudioBuffer
    ) -> AudioBuffer:
        if stage.mix >= 1.0:
            return wet
        m = float(np.clip(stage.mix, 0.0, 1.0))
        dry_src = (
            stage.processor.align_dry(dry)
            if hasattr(stage.processor, "align_dry")
            and callable(stage.processor.align_dry)
            else dry
        )
        length = max(dry_src.num_samples, wet.num_samples)
        dry_aligned = dry_src.pad_or_trim(length)
        wet_aligned = wet.pad_or_trim(length)
        out = (
            dry_aligned.data.astype(np.float32) * (1.0 - m)
            + wet_aligned.data.astype(np.float32) * m
        )
        return AudioBuffer(out.astype(np.float32))

    def _process_stage(
        self,
        stage: FXStage,
        current: AudioBuffer,
        *,
        sidechain_trigger: AudioBuffer | None = None,
        reset: bool = True,
    ) -> AudioBuffer:
        if not stage.enabled or stage.mix <= 0.0 or current.num_samples == 0:
            return current
        desc = FX_STAGE_REGISTRY.get(stage.method_name or stage.name)
        if (
            sidechain_trigger is not None
            and desc is not None
            and desc.supports_sidechain_context
            and desc.sidechain_param is not None
            and stage.params.get(desc.sidechain_param) is None
        ):
            bound_params = dict(stage.params)
            bound_params[desc.sidechain_param] = sidechain_trigger
            processor, is_plugin = desc.build_processor(bound_params)
            temp = FXStage(
                processor=processor,
                is_plugin=is_plugin,
                name=stage.name,
                enabled=True,
                mix=1.0,
                method_name=stage.method_name,
                params=bound_params,
            )
            wet = temp.process_wet(current, reset=reset)
            return self._apply_stage_mix(stage, current, wet)
        return stage.process(current, reset=reset)

    @staticmethod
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
            if on_mask[t]:
                out[start:end] = np.linspace(0.0, 1.0, span, dtype=np.float32)
            else:
                out[start:end] = np.linspace(1.0, 0.0, span, dtype=np.float32)
        return out

    @staticmethod
    def _apply_stage_mix_curve(
        dry: AudioBuffer,
        wet: AudioBuffer,
        mix_curve: np.ndarray,
        *,
        stage: FXStage | None = None,
    ) -> AudioBuffer:
        dry_src = (
            stage.processor.align_dry(dry)
            if stage is not None
            and hasattr(stage.processor, "align_dry")
            and callable(stage.processor.align_dry)
            else dry
        )
        length = max(dry_src.num_samples, wet.num_samples)
        dry_aligned = dry_src.pad_or_trim(length)
        wet_aligned = wet.pad_or_trim(length)
        m = np.asarray(mix_curve, dtype=np.float32).reshape(-1)
        if m.size < length:
            m = np.pad(m, (0, length - m.size), mode="edge")
        else:
            m = m[:length]
        m = np.clip(m, 0.0, 1.0)[np.newaxis, :]
        out = (
            dry_aligned.data.astype(np.float32) * (1.0 - m)
            + wet_aligned.data.astype(np.float32) * m
        )
        return AudioBuffer(out.astype(np.float32))

    def _process_stage_wet(
        self,
        stage: FXStage,
        current: AudioBuffer,
        *,
        sidechain_trigger: AudioBuffer | None = None,
        reset: bool = True,
    ) -> AudioBuffer:
        if current.num_samples == 0:
            return current
        desc = FX_STAGE_REGISTRY.get(stage.method_name or stage.name)
        if (
            sidechain_trigger is not None
            and desc is not None
            and desc.supports_sidechain_context
            and desc.sidechain_param is not None
            and stage.params.get(desc.sidechain_param) is None
        ):
            bound_params = dict(stage.params)
            bound_params[desc.sidechain_param] = sidechain_trigger
            processor, is_plugin = desc.build_processor(bound_params)
            temp = FXStage(
                processor=processor,
                is_plugin=is_plugin,
                name=stage.name,
                enabled=True,
                mix=1.0,
                method_name=stage.method_name,
                params=bound_params,
            )
            return temp.process_wet(current, reset=reset)
        return stage.process_wet(current, reset=reset)

    def _process_stage_modulated(
        self,
        stage: FXStage,
        current: AudioBuffer,
        curves: dict[str, np.ndarray],
        *,
        sidechain_trigger: AudioBuffer | None = None,
    ) -> AudioBuffer:
        n = current.num_samples
        if n == 0:
            return current

        stage_mix_curve: np.ndarray | None = None
        enabled_curve: np.ndarray | None = None
        parallel_weight_curves: dict[int, np.ndarray] = {}
        const_overrides: dict[str, float] = {}
        varying: dict[str, np.ndarray] = {}

        for raw_param, raw_curve in curves.items():
            param = stage.param_name(raw_param)
            arr = np.asarray(raw_curve, dtype=np.float32).reshape(-1)
            if arr.size == 0:
                continue
            if arr.size < n:
                arr = np.pad(arr, (0, n - arr.size), mode="edge")
            else:
                arr = arr[:n]
            if param == "enabled":
                enabled_curve = arr
                continue
            if stage._is_stage_mix_param(param):
                stage_mix_curve = arr
                continue
            w_idx = stage._parse_parallel_weight_index(param)
            if w_idx is not None:
                parallel_weight_curves[w_idx] = arr
                continue
            if float(np.ptp(arr)) < 1e-9:
                const_overrides[param] = float(arr[0])
            else:
                varying[param] = arr

        has_meta_mod = stage_mix_curve is not None or enabled_curve is not None
        if not stage.enabled and enabled_curve is None:
            return AudioBuffer(current.data.copy())
        if stage.mix <= 0.0 and stage_mix_curve is None:
            return AudioBuffer(current.data.copy())

        eff_mix: np.ndarray | None = None
        if has_meta_mod:
            mix_arr = (
                np.clip(stage_mix_curve, 0.0, 1.0).astype(np.float32)
                if stage_mix_curve is not None
                else np.full(n, float(np.clip(stage.mix, 0.0, 1.0)), dtype=np.float32)
            )
            if enabled_curve is not None:
                en_mask = self._smooth_enabled_mask(enabled_curve >= 0.5)
                eff_mix = mix_arr * en_mask
            else:
                eff_mix = mix_arr
            if float(np.max(eff_mix)) <= 0.0:
                return AudioBuffer(current.data.copy())

        def _finalize(wet_buf: AudioBuffer) -> AudioBuffer:
            if eff_mix is not None:
                return self._apply_stage_mix_curve(
                    current, wet_buf, eff_mix, stage=stage
                )
            return self._apply_stage_mix(stage, current, wet_buf)

        if parallel_weight_curves and isinstance(stage.processor, ParallelFX):
            wet = stage.processor.process(current, weight_curves=parallel_weight_curves)
            return _finalize(wet)

        if const_overrides and stage.params:
            # If all modulation is constant, render exactly like a static stage.
            if all(
                abs(const_overrides[p] - stage.get_param(p)) < 1e-7
                for p in const_overrides
            ):
                const_overrides = {}
            elif not varying:
                try:
                    temp = stage.fresh_stage(const_overrides)
                    temp.enabled = True
                    temp.mix = 1.0
                    wet = self._process_stage_wet(
                        temp, current, sidechain_trigger=sidechain_trigger
                    )
                    return _finalize(wet)
                except (KeyError, ValueError, TypeError, RuntimeError):
                    pass
        if not varying:
            if eff_mix is not None:
                wet = self._process_stage_wet(
                    stage, current, sidechain_trigger=sidechain_trigger
                )
                return _finalize(wet)
            return self._process_stage(
                stage, current, sidechain_trigger=sidechain_trigger
            )

        # Pedalboard Delay is stateful. Rebuilding a processor for overlapping
        # modulation blocks resets its delay line and drops all feedback repeats.
        # Evaluate the delay recurrence continuously across the full buffer for
        # varying delay_seconds, feedback, mix, simultaneous curves, and constant overrides.
        if stage.name == "delay" and set(varying) <= {
            "delay_seconds",
            "feedback",
            "mix",
        }:
            if "feedback" in varying:
                feedback = np.clip(varying["feedback"], 0.0, 0.999).astype(
                    np.float32, copy=False
                )
            else:
                fb_val = float(
                    np.clip(
                        const_overrides.get("feedback", stage.get_param("feedback")),
                        0.0,
                        0.999,
                    )
                )
                feedback = np.full(n, fb_val, dtype=np.float32)
            if "mix" in varying:
                internal_mix = np.clip(varying["mix"], 0.0, 1.0)[np.newaxis, :]
            else:
                internal_mix = float(
                    np.clip(
                        const_overrides.get("mix", stage.get_param("mix")), 0.0, 1.0
                    )
                )

            if "delay_seconds" not in varying:
                eff_delay_sec = float(
                    const_overrides.get(
                        "delay_seconds", stage.get_param("delay_seconds")
                    )
                )
                delay_samples = round(eff_delay_sec * SAMPLE_RATE)
                if delay_samples <= 0:
                    return AudioBuffer(current.data.copy())
                delayed = np.zeros_like(current.data, dtype=np.float32)
                for start in range(delay_samples, n, delay_samples):
                    indices = np.arange(start, min(start + delay_samples, n))
                    previous = indices - delay_samples
                    delayed[:, indices] = (
                        current.data[:, previous]
                        + delayed[:, previous] * feedback[previous][np.newaxis, :]
                    )
            else:
                # Continuous time-varying delay line with linear interpolation so
                # delay history persists across arbitrary delay lengths and curves.
                # Adaptive block stepping processes floor(min_delay) - 1 samples at a
                # time with vectorized NumPy indexing, falling back to single-sample
                # evaluation whenever delay drops below 2 samples.
                in_data = current.data.astype(np.float32, copy=False)
                delayed = np.zeros((2, n), dtype=np.float32)
                delay_samps = np.maximum(
                    0.0, varying["delay_seconds"].astype(np.float64)
                ) * float(SAMPLE_RATE)
                pos = 0
                max_block = 8192
                while pos < n:
                    d0 = float(delay_samps[pos])
                    if d0 < 2.0:
                        if d0 <= 0.0:
                            delayed[0, pos] = in_data[0, pos]
                            delayed[1, pos] = in_data[1, pos]
                            pos += 1
                            continue
                        src = pos - d0
                        if src < 0.0:
                            pos += 1
                            continue
                        k0 = int(src)
                        frac = src - k0
                        if k0 >= pos:
                            delayed[0, pos] = in_data[0, pos]
                            delayed[1, pos] = in_data[1, pos]
                            pos += 1
                            continue
                        fb0 = float(feedback[k0])
                        v0_l = float(in_data[0, k0]) + float(delayed[0, k0]) * fb0
                        v0_r = float(in_data[1, k0]) + float(delayed[1, k0]) * fb0
                        if frac <= 0.0 or k0 + 1 >= pos:
                            delayed[0, pos] = v0_l
                            delayed[1, pos] = v0_r
                        else:
                            k1 = k0 + 1
                            fb1 = float(feedback[k1])
                            v1_l = float(in_data[0, k1]) + float(delayed[0, k1]) * fb1
                            v1_r = float(in_data[1, k1]) + float(delayed[1, k1]) * fb1
                            w0 = 1.0 - frac
                            delayed[0, pos] = w0 * v0_l + frac * v1_l
                            delayed[1, pos] = w0 * v0_r + frac * v1_r
                        pos += 1
                        continue

                    cand_step = min(n - pos, max_block, int(np.floor(d0)) - 1)
                    sub_d = delay_samps[pos : pos + cand_step]
                    min_d = float(np.min(sub_d))
                    if min_d < 2.0:
                        cand_step = int(np.argmax(sub_d < 2.0))
                        sub_d = delay_samps[pos : pos + cand_step]
                        min_d = float(np.min(sub_d))
                    step = min(cand_step, int(np.floor(min_d)) - 1)

                    idx = np.arange(pos, pos + step, dtype=np.int64)
                    src_arr = idx.astype(np.float64) - delay_samps[pos : pos + step]
                    valid = src_arr >= 0.0
                    if np.any(valid):
                        v_idx = idx[valid]
                        v_src = src_arr[valid]
                        k0_arr = np.floor(v_src).astype(np.int64)
                        frac_arr = v_src - k0_arr
                        k1_arr = k0_arr + 1
                        fb0_arr = feedback[k0_arr].astype(np.float64)[np.newaxis, :]
                        fb1_arr = feedback[k1_arr].astype(np.float64)[np.newaxis, :]
                        v0_arr = (
                            in_data[:, k0_arr].astype(np.float64)
                            + delayed[:, k0_arr].astype(np.float64) * fb0_arr
                        )
                        v1_arr = (
                            in_data[:, k1_arr].astype(np.float64)
                            + delayed[:, k1_arr].astype(np.float64) * fb1_arr
                        )
                        w1_arr = frac_arr[np.newaxis, :]
                        delayed[:, v_idx] = (
                            (1.0 - w1_arr) * v0_arr + w1_arr * v1_arr
                        ).astype(np.float32)
                    pos += step
            plugin_out = (
                current.data.astype(np.float32) * (1.0 - internal_mix)
                + delayed.astype(np.float32) * internal_mix
            )
            return _finalize(AudioBuffer(plugin_out))

        # Per-sample vectorized fast path for gain modulation
        stage_kind = stage.method_name or stage.name
        if stage_kind == "gain" and set(varying) <= {"gain_db"}:
            gain_db_arr = np.asarray(varying["gain_db"], dtype=np.float64)
            lin = np.power(10.0, gain_db_arr / 20.0).astype(np.float32)
            out_gain = current.data.astype(np.float32, copy=False) * lin[np.newaxis, :]
            return _finalize(AudioBuffer(out_gain))

        # Per-sample DF-I biquad fast paths for filters and parametric EQ
        if stage_kind in (
            "lowpass",
            "highpass",
            "peak_eq",
            "low_shelf",
            "high_shelf",
            "resonant_filter",
        ):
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
                return _finalize(AudioBuffer(y.astype(np.float32)))

            if stage_kind in ("peak_eq", "low_shelf", "high_shelf") and set(
                varying
            ) <= {"cutoff_hz", "gain_db", "q"}:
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
                return _finalize(AudioBuffer(y.astype(np.float32)))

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
                    res = np.clip(
                        np.asarray(varying["resonance"], dtype=np.float64), 0.0, 0.99
                    )
                    q_arr = 0.70710678 / np.maximum(0.05, 1.0 - res)
                else:
                    q_val = float(
                        const_overrides.get(
                            "q",
                            stage.params.get("q", 0.70710678),
                        )
                    )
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
                drive_val = float(
                    const_overrides.get("drive", stage.params.get("drive", 0.0))
                )
                if "drive" in varying:
                    drv = np.maximum(
                        0.0, np.asarray(varying["drive"], dtype=np.float64)
                    )
                    gain_d = 1.0 + drv * 3.0
                    y = np.tanh(y * gain_d[np.newaxis, :]) / np.maximum(
                        np.tanh(gain_d[np.newaxis, :]), 1e-6
                    )
                elif drive_val > 0.0:
                    gain_d_val = 1.0 + drive_val * 3.0
                    y = np.tanh(y * gain_d_val) / max(float(np.tanh(gain_d_val)), 1e-6)
                if "mix" in varying:
                    m_arr = np.clip(
                        np.asarray(varying["mix"], dtype=np.float64), 0.0, 1.0
                    )[np.newaxis, :]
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
                return _finalize(AudioBuffer(y.astype(np.float32)))

        hop = 64 if n >= 256 else 32
        if n <= 64:
            overrides = {p: float(v[0]) for p, v in varying.items()}
            overrides = {**const_overrides, **overrides}
            try:
                temp = stage.fresh_stage(overrides)
                temp.enabled = True
                temp.mix = 1.0  # original stage mix is applied once by _finalize
                wet = self._process_stage(
                    temp, current, sidechain_trigger=sidechain_trigger
                )
                return _finalize(wet)
            except (KeyError, ValueError, TypeError, RuntimeError):
                return self._process_stage(
                    stage, current, sidechain_trigger=sidechain_trigger
                )

        if stage.is_plugin:
            # Contiguous chunked streaming preserves Pedalboard internal DSP state
            # (reverb tails, chorus LFOs, filter histories) via reset=False.
            out = np.empty((2, n), dtype=np.float32)
            temp_stage: FXStage | None = None
            board: Pedalboard | None = None
            try:
                for start in range(0, n, hop):
                    end = min(n, start + hop)
                    mid = min(n - 1, start + (end - start) // 2)
                    overrides = {p: float(v[mid]) for p, v in varying.items()}
                    block_overrides = {**const_overrides, **overrides}
                    if temp_stage is None:
                        temp_stage = stage.fresh_stage(block_overrides)
                        temp_stage.enabled = True
                        temp_stage.mix = 1.0  # original stage mix applied once, below
                        board = Pedalboard([temp_stage.processor])
                        board.reset()
                    else:
                        assert board is not None
                        for _rk, _val in block_overrides.items():
                            _key = temp_stage.param_name(str(_rk))
                            _resolved = temp_stage._resolve_value(
                                str(_rk), _key, float(_val)
                            )
                            _attr = _key
                            if not hasattr(temp_stage.processor, _attr):
                                mapped = _PLUGIN_ATTR_MAP.get(_key)
                                if mapped is not None and hasattr(
                                    temp_stage.processor, mapped
                                ):
                                    _attr = mapped
                            try:
                                setattr(temp_stage.processor, _attr, _resolved)
                                temp_stage.params[_key] = _resolved
                                temp_stage.plugin_config[_attr] = _resolved
                            except (
                                AttributeError,
                                RuntimeError,
                                TypeError,
                                ValueError,
                            ):
                                temp_stage.set_param(str(_rk), float(_val))
                                board[0] = temp_stage.processor
                    assert board is not None
                    chunk = current.data[:, start:end]
                    out[:, start:end] = run_pedalboard(
                        board, chunk, SAMPLE_RATE, reset=False
                    )
                return _finalize(AudioBuffer(out))
            except (KeyError, ValueError, TypeError, RuntimeError):
                return self._process_stage(stage, current)

        block = 2 * hop
        pad_in = np.zeros((2, hop + n + hop), dtype=np.float32)
        pad_in[:, hop : hop + n] = current.data
        out_pad = np.zeros_like(pad_in)
        win_acc = np.zeros(pad_in.shape[1], dtype=np.float32)
        k = np.arange(block, dtype=np.float32)
        win = 0.5 - 0.5 * np.cos(2.0 * np.pi * k / float(block))
        center = 0
        temp_stage = None
        while center - hop < n:
            p0 = center  # padded start corresponding to original center-hop
            seg = pad_in[:, p0 : p0 + block]
            if seg.shape[1] < block:
                seg = np.pad(seg, ((0, 0), (0, block - seg.shape[1])))
            sample_idx = min(n - 1, max(0, center))
            overrides = {p: float(v[sample_idx]) for p, v in varying.items()}
            try:
                block_overrides = {**const_overrides, **overrides}
                if temp_stage is None:
                    temp_stage = stage.fresh_stage(block_overrides)
                    temp_stage.enabled = True
                    temp_stage.mix = 1.0  # original stage mix applied once, below
                else:
                    for _rk, _val in block_overrides.items():
                        temp_stage.set_param(str(_rk), float(_val))
                wet_buf = self._process_stage(
                    temp_stage,
                    AudioBuffer(seg.copy()),
                    sidechain_trigger=sidechain_trigger,
                )
                wet_arr = wet_buf.data.astype(np.float32)
            except (KeyError, ValueError, TypeError, RuntimeError):
                wet_arr = (
                    stage.process_wet(AudioBuffer(seg.copy()))
                    .pad_or_trim(block)
                    .data.astype(np.float32)
                )
            w = win
            valid_end = min(pad_in.shape[1], p0 + block)
            if valid_end > p0:
                ln = valid_end - p0
                out_pad[:, p0:valid_end] += wet_arr[:, :ln] * w[:ln][np.newaxis, :]
                win_acc[p0:valid_end] += w[:ln]
            center += hop
        denom = np.maximum(win_acc[hop : hop + n], 1e-6)
        result = out_pad[:, hop : hop + n] / denom[np.newaxis, :]
        return _finalize(AudioBuffer(result.astype(np.float32)))

    def _compile_param_curves(
        self,
        param_curves: dict[Any, dict[str, Any]] | None,
        timeline: Timeline | None,
        num_samples: int | None = None,
    ) -> dict[int, dict[str, np.ndarray | float]]:
        compiled: dict[int, dict[str, np.ndarray | float]] = {}
        if param_curves:
            for stage_key, pmap in param_curves.items():
                if not pmap:
                    continue
                idx = self._resolve_stage_index(stage_key)
                slot = compiled.setdefault(idx, {})
                for key, val in pmap.items():
                    if isinstance(val, np.ndarray):
                        slot[key] = val
                    elif isinstance(val, (int, float, np.floating)):
                        slot[key] = np.full(1, float(val), dtype=np.float32)
                    else:
                        slot[key] = np.asarray(val, dtype=np.float32).reshape(-1)
        if self._param_modulations:
            from vibewhl.core.modulation import evaluate_modulator
            from vibewhl.core.timeline import Timeline as _TL

            for entry in self._param_modulations:
                tl = timeline or entry.get("timeline") or _TL(bpm=120.0)
                stage_ref = entry["stage"]
                if isinstance(stage_ref, FXStage):
                    try:
                        idx = self._resolve_stage_index(stage_ref)
                    except IndexError:
                        continue
                    stage = stage_ref
                else:
                    idx = int(stage_ref)
                    if not (0 <= idx < len(self._stages)):
                        continue
                    stage = self._stages[idx]
                if not stage.enabled and stage.param_name(entry["param"]) != "enabled":
                    continue
                source = entry["source"]
                trigger = entry.get("trigger")
                # Determine N from explicit render length, entry override, or source span.
                n = int(num_samples or 0)
                if not n:
                    n = int(entry.get("num_samples") or 0)
                if not n:
                    if hasattr(source, "points"):
                        n = max(
                            1,
                            int(
                                tl.beats_to_samples(
                                    max((p.beat for p in source.points), default=1.0)
                                )
                            ),
                        )
                    else:
                        n = max(1, int(tl.bars_to_samples(1.0)))
                raw = evaluate_modulator(
                    source, tl, n, trigger=trigger, target=entry["param"]
                )
                curve = raw.astype(np.float64)
                mode = entry.get("mode", "add")
                base = entry.get("base")
                if base is None:
                    try:
                        base = stage.get_param(entry["param"])
                    except KeyError:
                        base = 0.0
                depth = float(entry.get("depth", 1.0))
                if mode == "replace":
                    vals = (
                        float(base) + depth * curve
                        if entry.get("base") is not None
                        else depth * curve
                    )
                elif mode == "multiply":
                    vals = float(base) * (1.0 + depth * curve)
                else:
                    vals = float(base) + depth * curve
                if entry.get("min_value") is not None:
                    vals = np.maximum(vals, float(entry["min_value"]))
                if entry.get("max_value") is not None:
                    vals = np.minimum(vals, float(entry["max_value"]))
                compiled.setdefault(idx, {})[entry["param"]] = vals.astype(np.float32)
        return compiled

    def reset(self) -> FXChain:
        """Clear internal DSP state on all Pedalboard plugin stages."""
        for stage in self._stages:
            stage.reset()
        return self  # type: ignore[return-value]

    @staticmethod
    def _is_stage_stream_safe(stage: FXStage) -> tuple[bool, str]:
        """Return ``(is_safe, label)`` for streaming / ``reset=False`` execution."""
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

    def validate_streaming(self, *, allow_stateful_callables: bool = False) -> None:
        """Raise ``NotImplementedError`` if any active stage is unsafe for chunked streaming."""
        if allow_stateful_callables:
            return
        incompatible: list[str] = []
        for stage in self._stages:
            if not stage.enabled or stage.mix <= 0.0:
                continue
            ok, label = self._is_stage_stream_safe(stage)
            if not ok:
                incompatible.append(label)
        if incompatible:
            joined = ", ".join(incompatible)
            raise NotImplementedError(
                f"FXChain streaming mode (reset=False / process_file) does not support "
                f"stateful non-Pedalboard stage(s): {joined}. Use Pedalboard plugin stages, "
                f"certified memoryless stages, or pass allow_stateful_callables=True to opt out."
            )

    def process(
        self,
        buf: AudioBuffer,
        *,
        param_curves: dict[Any, dict[str, Any]] | None = None,
        timeline: Timeline | None = None,
        sidechain_trigger: AudioBuffer | None = None,
        reset: bool = True,
        allow_stateful_callables: bool = False,
    ) -> AudioBuffer:
        """Process ``buf`` through all active stages in order.

        ``mix=0.0`` or ``enabled=False`` stages are skipped bit-identically.
        Optional ``param_curves`` maps stage index/name -> parameter -> array for
        block overlap-add parameter modulation. Pass ``reset=False`` to preserve
        Pedalboard plugin DSP state across consecutive chunks.
        """
        if not reset:
            self.validate_streaming(allow_stateful_callables=allow_stateful_callables)
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        if not self._stages:
            return AudioBuffer(buf.data.copy())

        compiled = self._compile_param_curves(param_curves, timeline, buf.num_samples)
        current = AudioBuffer(buf.data.copy())
        pb_batch: list[Any] = []

        def _flush_pb() -> None:
            nonlocal current, pb_batch
            if pb_batch:
                out = run_pedalboard(pb_batch, current.data, SAMPLE_RATE, reset=reset)
                current = AudioBuffer(out).pad_or_trim(current.num_samples)
                pb_batch = []

        for idx, stage in enumerate(self._stages):
            stage_curves = compiled.get(idx)
            has_enabled_mod = bool(
                stage_curves
                and any(stage.param_name(k) == "enabled" for k in stage_curves)
            )
            has_mix_mod = bool(
                stage_curves
                and any(
                    stage._is_stage_mix_param(stage.param_name(k)) for k in stage_curves
                )
            )
            if not stage.enabled and not has_enabled_mod:
                continue
            if stage_curves:
                if stage.mix <= 0.0 and not has_mix_mod:
                    continue
                _flush_pb()
                current = self._process_stage_modulated(
                    stage,
                    current,
                    stage_curves,  # type: ignore[arg-type]
                    sidechain_trigger=sidechain_trigger,
                )
                continue
            if stage.mix <= 0.0:
                continue
            if (
                stage.is_plugin
                and isinstance(stage.processor, Reverb)
                and stage.params.get("mix") is not None
                and float(stage.params["mix"]) <= 0.0
            ):
                continue
            if stage.is_plugin and stage.mix >= 1.0:
                pb_batch.append(stage.processor)
            else:
                _flush_pb()
                current = self._process_stage(
                    stage, current, sidechain_trigger=sidechain_trigger, reset=reset
                )

        _flush_pb()
        return current

    def process_file(
        self,
        input_path: str | Path,
        output_path: str | Path,
        *,
        chunk_frames: int = SAMPLE_RATE,
        tail_seconds: float = 0.0,
        output_format: str | None = None,
        quality: str | float | None = None,
        bit_depth: int | str | None = None,
        dither: Any = "auto",
        dither_seed: int | None = 0,
        clip_guard: Literal["warn", "raise", "none"] = "warn",
        allow_stateful_callables: bool = False,
    ) -> Path:
        """Stream an audio file through this chain in bounded memory.

        Reads ``input_path`` in chunks of ``chunk_frames`` samples (resampling to
        48 kHz on the fly), preserves Pedalboard DSP state across chunks with
        ``reset=False`` after the first chunk, optionally flushes trailing
        reverb/delay tails with ``tail_seconds`` of silence, and writes the
        result to ``output_path``.
        """
        if (
            isinstance(chunk_frames, bool)
            or not isinstance(chunk_frames, int)
            or chunk_frames <= 0
        ):
            raise ValueError(
                f"chunk_frames must be a positive integer, got {chunk_frames!r}"
            )
        tail_sec = validate_non_negative("tail_seconds", tail_seconds)

        self.validate_streaming(allow_stateful_callables=allow_stateful_callables)
        self.reset()

        from vibewhl.core.stream import AudioStreamReader, AudioStreamWriter

        out = Path(output_path)
        first_chunk = True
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
                writer.write(
                    self.process(
                        chunk,
                        reset=first_chunk,
                        allow_stateful_callables=allow_stateful_callables,
                    )
                )
                first_chunk = False

            remaining_tail = round(tail_sec * SAMPLE_RATE)
            while remaining_tail > 0:
                n = min(chunk_frames, remaining_tail)
                writer.write(
                    self.process(
                        AudioBuffer.silence(n),
                        reset=first_chunk,
                        allow_stateful_callables=allow_stateful_callables,
                    )
                )
                first_chunk = False
                remaining_tail -= n

        return out

    def __call__(self, buf: AudioBuffer, **kwargs: Any) -> AudioBuffer:
        return self.process(buf, **kwargs)
