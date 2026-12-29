"""Audio processing, parameter modulation, and streaming methods for FXChain."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from pedalboard import (
    HighShelfFilter,
    LowShelfFilter,
    PeakFilter,
    Pedalboard,
    Reverb,
)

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
        sidechain_resolver: Callable[[str], AudioBuffer | None] | None = None,
    ) -> tuple[FXStage, AudioBuffer | None]:
        """Return ``(effective_stage, process_kwarg_sidechain)`` with tempo/sidechain bound."""
        from vibewhl.fx._stage_ops import build_context_stage

        return build_context_stage(
            stage,
            timeline=timeline,
            sidechain_trigger=sidechain_trigger,
            sidechain_resolver=sidechain_resolver,
        )

    def _process_stage(
        self,
        stage: FXStage,
        current: AudioBuffer,
        *,
        timeline: Timeline | None = None,
        sidechain_trigger: AudioBuffer | None = None,
        sidechain_resolver: Callable[[str], AudioBuffer | None] | None = None,
        reset: bool = True,
    ) -> AudioBuffer:
        if not stage.enabled or stage.mix <= 0.0 or current.num_samples == 0:
            return current
        if getattr(stage.processor, "_accepts_fx_context", False):
            wet = stage.processor.process(
                current,
                timeline=timeline,
                sidechain_trigger=sidechain_trigger,
                sidechain_resolver=sidechain_resolver,
            )
            return self._apply_stage_mix(stage, current, wet)
        eff_stage, process_sc = self._build_context_stage(
            stage,
            timeline=timeline,
            sidechain_trigger=sidechain_trigger,
            sidechain_resolver=sidechain_resolver,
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
        sidechain_resolver: Callable[[str], AudioBuffer | None] | None = None,
        reset: bool = True,
    ) -> AudioBuffer:
        if current.num_samples == 0:
            return current
        if getattr(stage.processor, "_accepts_fx_context", False):
            return stage.processor.process(
                current,
                timeline=timeline,
                sidechain_trigger=sidechain_trigger,
                sidechain_resolver=sidechain_resolver,
            )
        eff_stage, process_sc = self._build_context_stage(
            stage,
            timeline=timeline,
            sidechain_trigger=sidechain_trigger,
            sidechain_resolver=sidechain_resolver,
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
        sidechain_resolver: Callable[[str], AudioBuffer | None] | None = None,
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
            from vibewhl.fx._mod_fastpath import clamp_param_curve

            arr = clamp_param_curve(arr, desc, param, raw_param, was_f32=was_f32)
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
                sidechain_resolver=sidechain_resolver,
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
                        sidechain_resolver=sidechain_resolver,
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
                    sidechain_resolver=sidechain_resolver,
                )
                return _finalize(wet)
            return self._process_stage(
                stage,
                current,
                timeline=timeline,
                sidechain_trigger=sidechain_trigger,
                sidechain_resolver=sidechain_resolver,
            )

        if stage.name == "delay" and set(varying) <= {
            "delay_seconds",
            "feedback",
            "mix",
        }:
            from vibewhl.fx._stage_ops import modulate_delay_stage

            return _finalize(
                modulate_delay_stage(stage, current, varying, const_overrides, n)
            )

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
        from vibewhl.fx._mod_fastpath import _is_stage_stream_safe

        return _is_stage_stream_safe(stage)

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
        sidechain_resolver: Callable[[str], AudioBuffer | None] | None = None,
        reset: bool = True,
        allow_stateful_callables: bool = False,
        sample_offset: int = 0,
        gain_match: bool = False,
        gain_match_method: Literal["lufs", "rms"] = "lufs",
        gain_match_max_db: float = 24.0,
    ) -> AudioBuffer:
        """Process ``buf`` through all active stages in order.

        ``mix=0.0`` or ``enabled=False`` stages are skipped bit-identically.
        Optional ``param_curves`` maps stage index/name -> parameter -> array for
        block overlap-add parameter modulation. Pass ``reset=False`` to preserve
        Pedalboard plugin DSP state across consecutive chunks.
        """
        if not isinstance(gain_match, bool):
            from vibewhl.core.errors import TypeValidationError

            raise TypeValidationError(
                f"gain_match must be a bool, got {type(gain_match).__name__}.",
                parameter="gain_match",
                expected_type="bool",
                actual_type=type(gain_match).__name__,
            )
        from vibewhl.core.errors import validate_finite_float

        max_db = validate_finite_float(
            "gain_match_max_db", gain_match_max_db, min_value=0.0
        )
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
                    from vibewhl.core.dsp import apply_tail_fade_out

                    padded = np.zeros((2, orig_len + pb_tail_samples), dtype=np.float32)
                    padded[:, :orig_len] = current.data
                    out = run_pedalboard(pb_batch, padded, SAMPLE_RATE, reset=reset)
                    if pb_tail_fade:
                        out = apply_tail_fade_out(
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

        def _shift_curve(arr: Any, off: int) -> np.ndarray:
            a = np.asarray(arr)
            if off <= 0 or a.size == 0:
                return a
            n = a.size
            out = np.empty_like(a)
            if off >= n:
                out[:] = a[0]
            else:
                out[:off] = a[0]
                out[off:] = a[: n - off]
            return out

        def _delay_buf(
            b: AudioBuffer | None, off: int, length: int
        ) -> AudioBuffer | None:
            if b is None or off <= 0:
                return b
            out = np.zeros((2, length), dtype=np.float32)
            if off < length:
                n = min(b.num_samples, length - off)
                if n > 0:
                    out[:, off : off + n] = b.data[:, :n]
            return AudioBuffer._from_trusted(out)

        cum_lat = 0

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
            eff_sc_trig = (
                _delay_buf(sidechain_trigger, cum_lat, current.num_samples)
                if cum_lat > 0 and sidechain_trigger is not None
                else sidechain_trigger
            )
            if cum_lat > 0 and sidechain_resolver is not None:
                _lat_c = cum_lat
                _cur_len = current.num_samples
                _base_res = sidechain_resolver

                def _shifted_res(
                    key: str,
                    _off: int = _lat_c,
                    _ln: int = _cur_len,
                    _fn: Callable[[str], AudioBuffer | None] = _base_res,
                ) -> AudioBuffer | None:
                    return _delay_buf(_fn(key), _off, _ln)

                eff_sc_res: Callable[[str], AudioBuffer | None] | None = _shifted_res
            else:
                eff_sc_res = sidechain_resolver

            if stage_curves:
                if stage.mix <= 0.0 and not has_mix_mod:
                    continue
                _flush_pb()
                eff_curves = (
                    {k: _shift_curve(v, cum_lat) for k, v in stage_curves.items()}
                    if cum_lat > 0
                    else stage_curves
                )
                current = self._process_stage_modulated(
                    stage,
                    current,
                    eff_curves,  # type: ignore[arg-type]
                    timeline=timeline,
                    sidechain_trigger=eff_sc_trig,
                    sidechain_resolver=eff_sc_res,
                )
                cum_lat += max(0, int(stage.latency_samples))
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
            if (
                stage.is_plugin
                and isinstance(
                    stage.processor, (PeakFilter, LowShelfFilter, HighShelfFilter)
                )
                and abs(float(getattr(stage.processor, "gain_db", 0.0))) < 1e-6
            ):
                continue
            if stage.is_plugin and stage.mix >= 1.0:
                t_samps, t_fade = _pb_stage_tail(stage, reset=reset)
                if t_samps > pb_tail_samples:
                    pb_tail_samples, pb_tail_fade = t_samps, t_fade
                pb_batch.append(stage.processor)
                cum_lat += max(0, int(stage.latency_samples))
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
                    sidechain_trigger=eff_sc_trig,
                    sidechain_resolver=eff_sc_res,
                    reset=reset,
                )
                if t_samps > 0 and t_fade:
                    from vibewhl.core.dsp import apply_tail_fade_out

                    arr = apply_tail_fade_out(res.data.astype(np.float64, copy=True))
                    res = AudioBuffer(arr.astype(np.float32))
                current = res
                cum_lat += max(0, int(stage.latency_samples))

        _flush_pb()
        if gain_match:
            from vibewhl.fx._gain_match import apply_gain_match

            current = apply_gain_match(
                buf,
                current,
                method=gain_match_method,
                max_boost_db=max_db,
                max_cut_db=max_db,
            )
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
