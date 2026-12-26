"""Audio processing, parameter modulation, and streaming methods for FXChain."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from pedalboard import Pedalboard, PitchShift, Reverb

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.fx._descriptors import FX_STAGE_REGISTRY
from vibewhl.fx._pedalboard import run_pedalboard
from vibewhl.fx._stage import FXStage, align_dry_for_stage
from vibewhl.fx._stage_meta import _PLUGIN_ATTR_MAP, ParallelFX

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
        dry_src = align_dry_for_stage(stage, dry)
        length = max(dry_src.num_samples, wet.num_samples)
        dry_aligned = dry_src.pad_or_trim(length)
        wet_aligned = wet.pad_or_trim(length)
        out = (
            dry_aligned.data.astype(np.float32) * (1.0 - m)
            + wet_aligned.data.astype(np.float32) * m
        )
        return AudioBuffer(out.astype(np.float32))

    @staticmethod
    def _build_context_stage(
        stage: FXStage,
        *,
        timeline: Timeline | None,
        sidechain_trigger: AudioBuffer | None,
    ) -> tuple[FXStage, AudioBuffer | None]:
        """Return ``(effective_stage, process_kwarg_sidechain)`` with tempo/sidechain bound."""
        desc = FX_STAGE_REGISTRY.get(stage.method_name or stage.name)
        if desc is None:
            return stage, None

        bound_params: dict[str, Any] | None = None
        process_sc: AudioBuffer | None = None

        # 1. Timeline BPM binding (unless explicitly overridden by caller)
        if (
            timeline is not None
            and desc.supports_tempo_context
            and desc.tempo_param is not None
            and desc.tempo_param not in getattr(stage, "explicit_params", ())
        ):
            t_param = desc.tempo_param
            cur_bpm = stage.params.get(t_param)
            default_bpm = desc.defaults.get(t_param)
            # Also respect explicit overrides passed via core fluent methods
            if (
                cur_bpm is None
                or default_bpm is None
                or abs(float(cur_bpm) - float(default_bpm)) <= 1e-6
            ):
                target_bpm = float(timeline.bpm)
                bpm_bounds = desc.param_ranges.get(t_param)
                if bpm_bounds is not None:
                    lo, hi = bpm_bounds
                    if lo is not None and target_bpm < float(lo):
                        target_bpm = float(lo)
                    if hi is not None and target_bpm > float(hi):
                        target_bpm = float(hi)
                if cur_bpm is None or abs(float(cur_bpm) - target_bpm) > 1e-6:
                    bound_params = dict(stage.params)
                    bound_params[t_param] = target_bpm

        # 2. Sidechain trigger binding (init_param vs process_kwarg)
        if (
            sidechain_trigger is not None
            and desc.supports_sidechain_context
            and desc.sidechain_param is not None
        ):
            if desc.sidechain_delivery == "process_kwarg":
                process_sc = sidechain_trigger
                # For Pump3FX, automatically switch source="audio" when sidechain is routed
                # unless the caller explicitly chose another source mode.
                if (
                    desc.name == "Pump3FX"
                    and "source" not in stage.explicit_params
                    and stage.params.get("source") != "audio"
                ):
                    if bound_params is None:
                        bound_params = dict(stage.params)
                    bound_params["source"] = "audio"
            elif stage.params.get(desc.sidechain_param) is None:
                if bound_params is None:
                    bound_params = dict(stage.params)
                bound_params[desc.sidechain_param] = sidechain_trigger

        if bound_params is None:
            return stage, process_sc

        processor, is_plugin = desc.build_processor(bound_params)
        temp = FXStage(
            processor=processor,
            is_plugin=is_plugin,
            name=stage.name,
            enabled=True,
            mix=1.0,
            method_name=stage.method_name,
            params=bound_params,
            explicit_params=set(stage.explicit_params),
        )
        return temp, process_sc

    def _process_stage(
        self,
        stage: FXStage,
        current: AudioBuffer,
        *,
        timeline: Timeline | None = None,
        sidechain_trigger: AudioBuffer | None = None,
        reset: bool = True,
    ) -> AudioBuffer:
        if not stage.enabled or stage.mix <= 0.0 or current.num_samples == 0:
            return current
        if getattr(stage.processor, "_accepts_fx_context", False):
            wet = stage.processor.process(
                current, timeline=timeline, sidechain_trigger=sidechain_trigger
            )
            return self._apply_stage_mix(stage, current, wet)
        eff_stage, process_sc = self._build_context_stage(
            stage, timeline=timeline, sidechain_trigger=sidechain_trigger
        )
        if process_sc is not None:
            desc = FX_STAGE_REGISTRY.get(eff_stage.method_name or eff_stage.name)
            sc_kw = desc.sidechain_param if desc is not None else "sidechain"
            wet = eff_stage.processor.process(current, **{str(sc_kw): process_sc})
            return self._apply_stage_mix(stage, current, wet)
        if eff_stage is not stage:
            wet = eff_stage.process_wet(current, reset=reset)
            return self._apply_stage_mix(stage, current, wet)
        return stage.process(current, reset=reset)

    @staticmethod
    def _smooth_enabled_mask(on_mask: np.ndarray, ramp_samples: int = 32) -> np.ndarray:
        from vibewhl.fx._mod_fastpath import _smooth_enabled_mask

        return _smooth_enabled_mask(on_mask, ramp_samples=ramp_samples)

    @staticmethod
    def _apply_stage_mix_curve(
        dry: AudioBuffer,
        wet: AudioBuffer,
        mix_curve: np.ndarray,
        *,
        stage: FXStage | None = None,
    ) -> AudioBuffer:
        from vibewhl.fx._mod_fastpath import _apply_stage_mix_curve

        return _apply_stage_mix_curve(dry, wet, mix_curve, stage=stage)

    def _process_stage_wet(
        self,
        stage: FXStage,
        current: AudioBuffer,
        *,
        timeline: Timeline | None = None,
        sidechain_trigger: AudioBuffer | None = None,
        reset: bool = True,
    ) -> AudioBuffer:
        if current.num_samples == 0:
            return current
        if getattr(stage.processor, "_accepts_fx_context", False):
            return stage.processor.process(
                current, timeline=timeline, sidechain_trigger=sidechain_trigger
            )
        eff_stage, process_sc = self._build_context_stage(
            stage, timeline=timeline, sidechain_trigger=sidechain_trigger
        )
        if process_sc is not None:
            desc = FX_STAGE_REGISTRY.get(eff_stage.method_name or eff_stage.name)
            sc_kw = desc.sidechain_param if desc is not None else "sidechain"
            return eff_stage.processor.process(current, **{str(sc_kw): process_sc})
        if eff_stage is not stage:
            return eff_stage.process_wet(current, reset=reset)
        return stage.process_wet(current, reset=reset)

    def _process_stage_modulated(
        self,
        stage: FXStage,
        current: AudioBuffer,
        curves: dict[str, np.ndarray],
        *,
        timeline: Timeline | None = None,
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

        desc = FX_STAGE_REGISTRY.get(stage.method_name or stage.name)
        for raw_param, raw_curve in curves.items():
            param = stage.param_name(raw_param)
            raw_arr = np.asarray(raw_curve)
            was_f32 = raw_arr.dtype == np.float32
            arr = raw_arr.astype(np.float64, copy=False).reshape(-1)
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
            if desc is not None:
                bounds = desc.param_ranges.get(param) or desc.param_ranges.get(
                    str(raw_param)
                )
                if bounds is not None:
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
            wet = stage.processor.process(
                current,
                weight_curves=parallel_weight_curves,
                timeline=timeline,
                sidechain_trigger=sidechain_trigger,
            )
            return _finalize(wet)

        if const_overrides and stage.params:
            if all(
                abs(const_overrides[p] - stage.get_param(p)) < 1e-7
                for p in const_overrides
            ):
                const_overrides = {}
            elif not varying:
                try:
                    from vibewhl.fx._mod_fastpath import clamp_stage_param_value

                    clamped_const: dict[str, Any] = {
                        p: clamp_stage_param_value(stage, p, val)
                        for p, val in const_overrides.items()
                    }
                    temp = stage.fresh_stage(clamped_const)
                    temp.enabled = True
                    temp.mix = 1.0
                    wet = self._process_stage_wet(
                        temp,
                        current,
                        timeline=timeline,
                        sidechain_trigger=sidechain_trigger,
                    )
                    return _finalize(wet)
                except (KeyError, ValueError, TypeError, RuntimeError) as exc:
                    from vibewhl.fx._mod_fastpath import _warn_modulation_fallback

                    _warn_modulation_fallback(stage.name, const_overrides.keys(), exc)
        if not varying:
            if eff_mix is not None:
                wet = self._process_stage_wet(
                    stage,
                    current,
                    timeline=timeline,
                    sidechain_trigger=sidechain_trigger,
                )
                return _finalize(wet)
            return self._process_stage(
                stage, current, timeline=timeline, sidechain_trigger=sidechain_trigger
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

        from vibewhl.fx._mod_fastpath import try_modulate_stage_fastpath

        fast_wet = try_modulate_stage_fastpath(
            stage,
            current,
            varying,
            const_overrides,
            n,
            timeline=timeline,
            sidechain_trigger=sidechain_trigger,
        )
        if fast_wet is not None:
            return _finalize(fast_wet)

        hop = 64 if n >= 256 else 32
        if n <= 64:
            overrides = {p: float(v[0]) for p, v in varying.items()}
            overrides = {**const_overrides, **overrides}
            try:
                temp = stage.fresh_stage(overrides)
                temp.enabled = True
                temp.mix = 1.0  # original stage mix is applied once by _finalize
                wet = self._process_stage(
                    temp,
                    current,
                    timeline=timeline,
                    sidechain_trigger=sidechain_trigger,
                )
                return _finalize(wet)
            except (KeyError, ValueError, TypeError, RuntimeError):
                return self._process_stage(
                    stage,
                    current,
                    timeline=timeline,
                    sidechain_trigger=sidechain_trigger,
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

        from vibewhl.fx._mod_fastpath import modulate_stage_ola

        return _finalize(
            modulate_stage_ola(
                stage,
                current,
                varying,
                const_overrides,
                n,
                self._process_stage,
                sidechain_trigger=sidechain_trigger,
                timeline=timeline,
            )
        )

    def _compile_param_curves(
        self,
        param_curves: dict[Any, dict[str, Any]] | None,
        timeline: Timeline | None,
        num_samples: int | None = None,
        *,
        sample_offset: int = 0,
    ) -> dict[int, dict[str, np.ndarray | float]]:
        compiled: dict[int, dict[str, np.ndarray | float]] = {}
        offset = max(0, int(sample_offset))
        if param_curves:
            for stage_key, pmap in param_curves.items():
                if not pmap:
                    continue
                idx = self._resolve_stage_index(stage_key)
                slot = compiled.setdefault(idx, {})
                for key, val in pmap.items():
                    if isinstance(val, np.ndarray):
                        arr = val
                    elif isinstance(val, (int, float, np.floating)):
                        arr = np.full(1, float(val), dtype=np.float64)
                    else:
                        arr = np.asarray(val, dtype=np.float64).reshape(-1)
                    if offset > 0 and num_samples is not None and arr.size > 1:
                        end = offset + int(num_samples)
                        if arr.size < end:
                            arr = np.pad(arr, (0, end - arr.size), mode="edge")
                        arr = arr[offset:end]
                    slot[key] = arr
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
                eval_n = offset + n
                raw = evaluate_modulator(
                    source, tl, eval_n, trigger=trigger, target=entry["param"]
                )
                if offset > 0:
                    raw = raw[offset : offset + n]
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
                compiled.setdefault(idx, {})[entry["param"]] = vals.astype(np.float64)
        return compiled

    def reset(self) -> FXChain:
        """Clear internal DSP state on all Pedalboard plugin stages."""
        for stage in self._stages:
            stage.reset()
        return self  # type: ignore[return-value]

    @staticmethod
    def _is_stage_stream_safe(stage: FXStage) -> tuple[bool, str]:
        """Return ``(is_safe, label)`` for streaming / ``reset=False`` execution."""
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

    def validate_streaming(self, *, allow_stateful_callables: bool = False) -> None:
        """Raise ``NotImplementedError`` if any active stage is unsafe for chunked streaming."""
        from vibewhl.fx._mod_fastpath import _validate_chain_streaming

        _validate_chain_streaming(
            self, allow_stateful_callables=allow_stateful_callables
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
        sample_offset: int = 0,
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

        compiled = self._compile_param_curves(
            param_curves, timeline, buf.num_samples, sample_offset=sample_offset
        )
        current = AudioBuffer(buf.data.copy())
        pb_batch: list[Any] = []
        pb_tail_samples = 0
        pb_tail_fade = False

        from vibewhl.fx._mod_fastpath import _pb_stage_tail

        def _flush_pb() -> None:
            nonlocal current, pb_batch, pb_tail_samples, pb_tail_fade
            if pb_batch:
                orig_len = current.num_samples
                if pb_tail_samples > 0:
                    from vibewhl.fx.reverb import _apply_tail_fade_out

                    padded = np.zeros((2, orig_len + pb_tail_samples), dtype=np.float32)
                    padded[:, :orig_len] = current.data
                    out = run_pedalboard(pb_batch, padded, SAMPLE_RATE, reset=reset)
                    if pb_tail_fade:
                        out = _apply_tail_fade_out(
                            out.astype(np.float64, copy=True)
                        ).astype(np.float32)
                    current = AudioBuffer(out).pad_or_trim(orig_len + pb_tail_samples)
                else:
                    out = run_pedalboard(
                        pb_batch, current.data, SAMPLE_RATE, reset=reset
                    )
                    buf_out = AudioBuffer(out)
                    current = buf_out.pad_or_trim(orig_len) if reset else buf_out
                pb_batch, pb_tail_samples, pb_tail_fade = [], 0, False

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
                    timeline=timeline,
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
                t_samps, t_fade = _pb_stage_tail(stage, reset=reset)
                if t_samps > pb_tail_samples:
                    pb_tail_samples, pb_tail_fade = t_samps, t_fade
                pb_batch.append(stage.processor)
            else:
                _flush_pb()
                t_samps, t_fade = (
                    _pb_stage_tail(stage, reset=reset)
                    if stage.is_plugin
                    else (0, False)
                )
                stage_in = (
                    current.pad_or_trim(current.num_samples + t_samps)
                    if t_samps > 0
                    else current
                )
                res = self._process_stage(
                    stage,
                    stage_in,
                    timeline=timeline,
                    sidechain_trigger=sidechain_trigger,
                    reset=reset,
                )
                if t_samps > 0 and t_fade:
                    from vibewhl.fx.reverb import _apply_tail_fade_out

                    arr = _apply_tail_fade_out(res.data.astype(np.float64, copy=True))
                    res = AudioBuffer(arr.astype(np.float32))
                current = res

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
        """Stream an audio file through this chain in bounded memory."""
        from vibewhl.fx._mod_fastpath import _stream_process_file

        return Path(
            _stream_process_file(
                self,
                input_path,
                output_path,
                chunk_frames=chunk_frames,
                tail_seconds=tail_seconds,
                output_format=output_format,
                quality=quality,
                bit_depth=bit_depth,
                dither=dither,
                dither_seed=dither_seed,
                clip_guard=clip_guard,
                allow_stateful_callables=allow_stateful_callables,
            )
        )

    def __call__(self, buf: AudioBuffer, **kwargs: Any) -> AudioBuffer:
        return self.process(buf, **kwargs)
