"""Chainable studio FX wrapping Pedalboard and DawDreamer Faust DSP."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import dawdreamer as daw

if TYPE_CHECKING:
    from vibewhl.core.automation import AutomationLane
    from vibewhl.core.timeline import Timeline
import numpy as np
from pedalboard import (
    Chorus,
    Compressor,
    Delay,
    Distortion,
    Gain,
    HighpassFilter,
    HighShelfFilter,
    LowpassFilter,
    LowShelfFilter,
    PeakFilter,
    Pedalboard,
    Phaser,
    PitchShift,
    Reverb,
)

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.fx import effects as _ext_fx
from vibewhl.fx.reverb import (
    analog_saturate,
    convolve_reverb,
    mono_below_hz,
    ping_pong_delay,
)

_FAUST_DE_ESSER_DSP = """
declare name "deesser";
import("stdfaust.lib");

split_hz = hslider("split_hz", 4500.0, 2000.0, 10000.0, 10.0);
thresh   = hslider("thresh", -24.0, -60.0, 0.0, 0.5);
ratio    = hslider("ratio", 6.0, 1.0, 20.0, 0.1);
att      = hslider("attack", 0.002, 0.0005, 0.05, 0.0005);
rel      = hslider("release", 0.04, 0.005, 0.25, 0.005);

deess_ch(x) = low + high_comp
with {
    low = x : fi.lowpass(2, split_hz);
    high = x - low;
    gain = high : co.compression_gain_mono(ratio, thresh, att, rel);
    high_comp = high * gain;
};

process = deess_ch, deess_ch;
"""


def _run_faust_de_esser(
    buf: AudioBuffer,
    freq_hz: float,
    threshold_db: float,
    ratio: float,
    attack_ms: float,
    release_ms: float,
) -> AudioBuffer:
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)

    # Set crossover slightly below target sibilance frequency so target sits cleanly in high band.
    split_hz = float(np.clip(freq_hz * 0.65, 2000.0, 10000.0))

    from vibewhl.core.faust_util import make_faust_processor_quiet

    engine = daw.RenderEngine(SAMPLE_RATE, 512)
    playback = engine.make_playback_processor("in", buf.data)
    deess = make_faust_processor_quiet(engine, "deesser")
    deess.set_dsp_string(_FAUST_DE_ESSER_DSP)
    deess.compile()

    params = {
        "split_hz": split_hz,
        "thresh": float(threshold_db),
        "ratio": float(ratio),
        "attack": float(attack_ms) / 1000.0,
        "release": float(release_ms) / 1000.0,
    }
    for desc in deess.get_parameters_description():
        name = desc["name"]
        for key, val in params.items():
            if name.endswith(f"/{key}"):
                deess.set_parameter(name, val)

    engine.load_graph([(playback, []), (deess, ["in"])])
    engine.render(buf.duration_seconds)
    out = engine.get_audio().astype(np.float32)
    return AudioBuffer(out).pad_or_trim(buf.num_samples)


def _capture_plugin_config(plugin: Any) -> dict[str, Any]:
    """Capture all writable/public attributes (including enums like Resample.quality)."""
    config: dict[str, Any] = {}
    cls = type(plugin)
    for attr in dir(cls):
        if attr.startswith("_") or attr in ("is_effect", "is_instrument"):
            continue
        desc = getattr(cls, attr, None)
        if hasattr(desc, "__set__") or isinstance(desc, property):
            try:
                val = getattr(plugin, attr)
            except (AttributeError, RuntimeError, TypeError, ValueError):
                continue
            if not callable(val):
                config[attr] = val
    inst_dict = getattr(plugin, "__dict__", None)
    if isinstance(inst_dict, dict):
        for attr, val in inst_dict.items():
            if not attr.startswith("_") and attr not in ("is_effect", "is_instrument") and not callable(val):
                config[attr] = val
    return config


def _rebuild_plugin(plugin: Any, base_config: dict[str, Any], overrides: dict[str, float]) -> Any:
    """Rebuild a plugin preserving non-numeric settings (e.g. Resample.quality)."""
    merged = dict(base_config)
    merged.update(_capture_plugin_config(plugin))
    merged.update(overrides)
    cls = type(plugin)
    try:
        return cls(**merged)
    except TypeError:
        inst = cls(**overrides)
        for attr, val in merged.items():
            if attr not in overrides:
                try:
                    setattr(inst, attr, val)
                except (AttributeError, RuntimeError, TypeError, ValueError):
                    continue
        return inst


@dataclass
class FXStage:
    """One wrapped FXChain slot with per-slot ``enabled`` and wet/dry ``mix``.

    ``processor`` is either a Pedalboard plugin (``is_plugin=True``) or a
    callable ``AudioBuffer -> AudioBuffer``.  Built-in fluent stages also keep
    their original method name and keyword parameters so individual parameters
    can be targeted by automation/modulation or changed via ``set_param``.
    """

    processor: Any
    is_plugin: bool = False
    name: str = "stage"
    enabled: bool = True
    mix: float = 1.0
    method_name: str | None = None
    params: dict[str, Any] = field(default_factory=dict)
    plugin_config: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.enabled = bool(self.enabled)
        self.mix = float(self.mix)
        if not self.name:
            self.name = "stage"

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)

    def process_wet(self, buf: AudioBuffer) -> AudioBuffer:
        """Run the underlying processor on ``buf`` without applying slot enabled/mix."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        if self.is_plugin:
            board = Pedalboard([self.processor])
            out = board(buf.data, SAMPLE_RATE).astype(np.float32)
            return AudioBuffer(out).pad_or_trim(buf.num_samples)
        out = self.processor(buf)
        if not isinstance(out, AudioBuffer):
            out = AudioBuffer.from_array(np.asarray(out))
        # Callable stages may legitimately EXTEND length (reverb/delay tails);
        # length preservation is the chain mixer's job (see process()).
        return out

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        if not self.enabled or self.mix <= 0.0:
            return AudioBuffer(buf.data.copy())
        wet = self.process_wet(buf)
        if self.mix < 1.0:
            m = float(np.clip(self.mix, 0.0, 1.0))
            length = max(buf.num_samples, wet.num_samples)
            dry_aligned = buf.pad_or_trim(length)
            wet_aligned = wet.pad_or_trim(length)
            out = (
                dry_aligned.data.astype(np.float32) * (1.0 - m)
                + wet_aligned.data.astype(np.float32) * m
            )
            return AudioBuffer(out.astype(np.float32))
        return wet

    def set_enabled(self, enabled: bool) -> FXStage:
        self.enabled = bool(enabled)
        return self

    def set_mix(self, mix: float) -> FXStage:
        self.mix = float(np.clip(float(mix), 0.0, 1.0))
        return self

    def _resolve_value(self, raw: str, key: str, value: float) -> float:
        # The bitcrusher "sample_rate" alias denotes Hz, but the real parameter is a
        # divisor: convert Hz -> divisor instead of feeding 48000 as a divisor (silence).
        if raw == "sample_rate" and key == "sample_rate_div":
            v = float(value)
            return float(SAMPLE_RATE) / v if v > 0 else 1.0
        return float(value)

    def param_name(self, param: str) -> str:
        """Resolve convenient parameter aliases to this stage's real kwarg name."""
        desc = FX_STAGE_REGISTRY.get(self.method_name or self.name)
        aliases = desc.param_aliases if desc is not None else {}
        raw = str(param)
        key = aliases.get(raw, raw)
        if self.params and key not in self.params:
            if raw in self.params:
                return raw
            low = raw.lower()
            for candidate in self.params:
                if candidate.lower() == low:
                    return str(candidate)
                if aliases.get(str(candidate), str(candidate)) == key:
                    return str(candidate)
        return key

    def get_param(self, param: str) -> float:
        key = self.param_name(param)
        if key not in self.params:
            raise KeyError(
                f"FX stage '{self.name}' (index method '{self.method_name}') has no parameter "
                f"'{param}'. Available: {', '.join(self.params) or '(none)'}"
            )
        return float(self.params[key])

    def set_param(self, param: str, value: float) -> FXStage:
        key = self.param_name(param)
        if key not in self.params:
            raise KeyError(
                f"FX stage '{self.name}' has no parameter '{param}'. "
                f"Available: {', '.join(self.params) or '(none)'}"
            )
        next_params = dict(self.params)
        next_params[key] = self._resolve_value(str(param), key, float(value))
        desc = FX_STAGE_REGISTRY.get(self.method_name or "")
        if desc is not None:
            processor, is_plugin = desc.build_processor(next_params)
            self.is_plugin = is_plugin
            self.plugin_config = _capture_plugin_config(processor) if is_plugin else {}
        elif self.is_plugin:
            processor = _rebuild_plugin(self.processor, self.plugin_config, next_params)
            self.plugin_config = _capture_plugin_config(processor)
        else:
            raise KeyError(f"FX stage '{self.name}' does not support parameter updates")
        self.processor = processor
        self.params = next_params
        return self

    def make_processor(self, overrides: dict[str, float] | None = None) -> Any:
        """Return a processor rebuilt with ``overrides`` merged over stored params."""
        if not overrides:
            return self.processor
        desc = FX_STAGE_REGISTRY.get(self.method_name or "")
        if desc is not None and self.params:
            new_params = dict(self.params)
            for raw_key, val in overrides.items():
                key = self.param_name(raw_key)
                if key not in new_params:
                    raise KeyError(
                        f"FX stage '{self.name}' has no parameter '{raw_key}'. "
                        f"Available: {', '.join(new_params)}"
                    )
                new_params[key] = self._resolve_value(str(raw_key), key, float(val))
            processor, _is_plugin = desc.build_processor(new_params)
            return processor
        if self.is_plugin:
            params = dict(self.params)
            for raw_key, val in overrides.items():
                key = self.param_name(raw_key)
                if key not in params:
                    raise KeyError(f"FX stage '{self.name}' has no parameter '{raw_key}'.")
                params[key] = self._resolve_value(str(raw_key), key, float(val))
            return _rebuild_plugin(self.processor, self.plugin_config, params)
        raise KeyError(f"FX stage '{self.name}' does not expose modulatable parameters")

    def fresh_stage(self, overrides: dict[str, float] | None = None) -> FXStage:
        params = dict(self.params)
        for raw_key, value in (overrides or {}).items():
            key = self.param_name(raw_key)
            if key not in params:
                raise KeyError(f"FX stage '{self.name}' has no parameter '{raw_key}'.")
            params[key] = self._resolve_value(str(raw_key), key, float(value))
        desc = FX_STAGE_REGISTRY.get(self.method_name or "")
        if desc is not None and overrides:
            processor, is_plugin = desc.build_processor(params)
            plugin_config = _capture_plugin_config(processor) if is_plugin else {}
        else:
            processor = self.make_processor(overrides)
            is_plugin = self.is_plugin
            plugin_config = dict(self.plugin_config)
        return FXStage(
            processor=processor,
            is_plugin=is_plugin,
            name=self.name,
            enabled=self.enabled,
            mix=self.mix,
            method_name=self.method_name,
            params=params,
            plugin_config=plugin_config,
        )


class ParallelFX:
    """Parallel multi-chain FX container (Patcher-lite) with linear branch weights.

    Each branch receives the same input buffer; outputs are summed with
    ``weights`` (default equal weights ``1/n``).  An empty branch is dry.
    """

    def __init__(
        self,
        chains: Sequence[FXChain | Callable[[AudioBuffer], AudioBuffer] | None],
        weights: Sequence[float] | None = None,
        *,
        enabled: bool = True,
        mix: float = 1.0,
    ) -> None:
        self.chains: list[Any] = list(chains)
        if not self.chains:
            raise ValueError("ParallelFX requires at least one chain/branch")
        if weights is None:
            n = len(self.chains)
            self.weights = [1.0 / float(n)] * n
        else:
            if len(weights) == 0:
                raise ValueError("ParallelFX weights cannot be empty")
            if len(weights) != len(self.chains):
                raise ValueError(
                    f"ParallelFX: expected {len(self.chains)} weights, got {len(weights)}"
                )
            self.weights = [float(w) for w in weights]
        self.enabled = bool(enabled)
        self.mix = float(np.clip(float(mix), 0.0, 1.0))

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        if not self.enabled or self.mix <= 0.0:
            return AudioBuffer(buf.data.copy())
        n = buf.num_samples
        out = np.zeros((2, n), dtype=np.float64)
        for branch, weight in zip(self.chains, self.weights, strict=True):
            if branch is None:
                branch_out = buf.data
            elif hasattr(branch, "process") and callable(branch.process):
                branch_out = branch.process(AudioBuffer(buf.data.copy())).pad_or_trim(n).data
            elif callable(branch):
                branch_out = branch(AudioBuffer(buf.data.copy()))
                if not isinstance(branch_out, AudioBuffer):
                    branch_out = AudioBuffer.from_array(np.asarray(branch_out))
                branch_out = branch_out.pad_or_trim(n).data
            else:
                raise TypeError(f"ParallelFX branch {type(branch).__name__} is not processible")
            out += float(weight) * np.asarray(branch_out, dtype=np.float64)
        if self.mix < 1.0:
            out = (1.0 - self.mix) * buf.data.astype(np.float64) + self.mix * out
        return AudioBuffer(out.astype(np.float32))

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


@dataclass(frozen=True)
class FXStageDescriptor:
    """Declarative metadata and processor factory for one registered FXChain stage."""

    name: str
    factory: Callable[[dict[str, Any]], tuple[Any, bool]]
    defaults: dict[str, Any] = field(default_factory=dict)
    param_ranges: dict[str, tuple[float | None, float | None]] = field(default_factory=dict)
    param_aliases: dict[str, str] = field(default_factory=dict)
    category: str = "utility"
    tags: tuple[str, ...] = ()
    description: str = ""
    presets: tuple[str, ...] = ()
    has_internal_mix: bool = False
    supports_sidechain_context: bool = False
    sidechain_param: str | None = None

    def build_processor(self, params: dict[str, Any]) -> tuple[Any, bool]:
        """Build ``(processor, is_plugin)`` from ``defaults`` overlaid with ``params``."""
        merged = dict(self.defaults)
        merged.update(params)
        return self.factory(merged)


FX_STAGE_REGISTRY: dict[str, FXStageDescriptor] = {}


def register_fx_stage(descriptor: FXStageDescriptor) -> FXStageDescriptor:
    """Register a declarative :class:`FXStageDescriptor` in ``FX_STAGE_REGISTRY``."""
    FX_STAGE_REGISTRY[descriptor.name] = descriptor
    return descriptor


class FXChain:
    """Fluent, ordered studio FX chain operating on canonical AudioBuffers."""

    def __init__(self) -> None:
        # ``_stages`` contains FXStage wrappers around plugins/callables.
        self._stages: list[FXStage] = []
        self._param_modulations: list[dict[str, Any]] = []

    @property
    def stages(self) -> list[FXStage]:
        """Public list of stage slots (mutable ``enabled``/``mix``/params)."""
        return self._stages

    def __len__(self) -> int:
        return len(self._stages)

    def __getitem__(self, index: int | slice) -> Any:
        return self._stages[index]

    def _infer_name(self, processor: Any) -> str:
        mapping = {
            HighpassFilter: "highpass",
            LowpassFilter: "lowpass",
            PeakFilter: "peak_eq",
            LowShelfFilter: "low_shelf",
            HighShelfFilter: "high_shelf",
            Compressor: "compressor",
            Chorus: "chorus",
            Delay: "delay",
            Reverb: "reverb",
            Distortion: "distortion",
            Gain: "gain",
            PitchShift: "pitch_shift",
            Phaser: "phaser",
        }
        for cls, name in mapping.items():
            if isinstance(processor, cls):
                return name
        nm = getattr(processor, "__name__", None)
        if nm and nm != "<lambda>":
            return str(nm)
        return type(processor).__name__

    def add_plugin(
        self,
        plugin: Any,
        *,
        enabled: bool = True,
        mix: float = 1.0,
        name: str | None = None,
    ) -> FXChain:
        params: dict[str, Any] = {}
        for attr in dir(plugin):
            if attr.startswith("_") or attr in ("is_effect", "is_instrument"):
                continue
            try:
                value = getattr(plugin, attr)
            except Exception:  # noqa: BLE001 - properties may raise on probe
                value = None
            if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
                params[attr] = float(value)
        self._stages.append(
            FXStage(
                processor=plugin,
                is_plugin=True,
                name=name or self._infer_name(plugin),
                enabled=enabled,
                mix=mix,
                params=params,
                plugin_config=_capture_plugin_config(plugin),
            )
        )
        return self

    def add_stage(
        self,
        fn: Callable[[AudioBuffer], AudioBuffer],
        *,
        enabled: bool = True,
        mix: float = 1.0,
        name: str | None = None,
        params: dict[str, Any] | None = None,
    ) -> FXChain:
        self._stages.append(
            FXStage(
                processor=fn,
                is_plugin=False,
                name=name or getattr(fn, "__name__", type(fn).__name__),
                enabled=enabled,
                mix=mix,
                params=dict(params or {}),
            )
        )
        return self

    def _resolve_stage_index(self, stage: int | str | FXStage) -> int:
        if isinstance(stage, FXStage):
            for i, st in enumerate(self._stages):
                if st is stage:
                    return i
            raise IndexError("FXStage does not belong to this FXChain")
        if isinstance(stage, (int, np.integer)):
            idx = int(stage)
            if idx < 0:
                idx += len(self._stages)
            if not (0 <= idx < len(self._stages)):
                raise IndexError(f"FXChain stage index {stage} out of range (len={len(self._stages)})")
            return idx
        key = str(stage)
        if key.isdigit():
            return self._resolve_stage_index(int(key))
        key = key.removeprefix("fx:")
        key = key.removeprefix("fx.")
        for i, st in enumerate(self._stages):
            if st.name == key or st.method_name == key:
                return i
        raise KeyError(
            f"FXChain has no stage named '{stage}'. Available: "
            + ", ".join(f"{i}:{st.name}" for i, st in enumerate(self._stages))
        )

    def get_stage(self, stage: int | str | FXStage) -> FXStage:
        return self._stages[self._resolve_stage_index(stage)]

    # Fluent/imperative per-slot controls (multiple intuitive spellings).
    def set_stage(
        self,
        stage: int | str | FXStage,
        *,
        enabled: bool | None = None,
        mix: float | None = None,
        params: dict[str, float] | None = None,
    ) -> FXChain:
        slot = self.get_stage(stage)
        if enabled is not None:
            slot.enabled = bool(enabled)
        if mix is not None:
            slot.mix = float(np.clip(float(mix), 0.0, 1.0))
        if params:
            for key, value in params.items():
                slot.set_param(key, value)
        return self

    def set_enabled(self, stage: int | str | FXStage, enabled: bool) -> FXChain:
        self.get_stage(stage).enabled = bool(enabled)
        return self

    def set_mix(self, stage: int | str | FXStage, mix: float) -> FXChain:
        self.get_stage(stage).mix = float(np.clip(float(mix), 0.0, 1.0))
        return self

    def set_stage_param(self, stage: int | str | FXStage, param: str, value: float) -> FXChain:
        self.get_stage(stage).set_param(param, value)
        return self

    set_stage_enabled = set_enabled
    set_stage_mix = set_mix
    configure_stage = set_stage

    def modulate_param(
        self,
        stage: int | str | FXStage,
        param: str,
        source: Any,
        *,
        depth: float = 1.0,
        base: float | None = None,
        mode: Literal["add", "replace", "multiply"] = "add",
        timeline: Timeline | None = None,
        trigger: AudioBuffer | None = None,
        min_value: float | None = None,
        max_value: float | None = None,
    ) -> FXChain:
        """Attach an inline parameter source (LFO/Modulator/AutomationLane) to a stage."""
        idx = self._resolve_stage_index(stage)
        if mode not in ("add", "replace", "multiply"):
            raise ValueError(f"Unknown parameter modulation mode '{mode}'. Valid: add, replace, multiply")
        slot = self._stages[idx]
        canon = slot.param_name(str(param))
        try:
            slot.get_param(canon)
        except (KeyError, TypeError, ValueError) as exc:
            avail = ", ".join(slot.params) or "(none)"
            raise KeyError(
                f"FX stage {idx}:{slot.name} has no numeric parameter '{param}'. Available: {avail}"
            ) from exc
        self._param_modulations.append(
            {
                "stage": idx,
                "param": canon,
                "source": source,
                "depth": float(depth),
                "base": None if base is None else float(base),
                "mode": mode,
                "timeline": timeline,
                "trigger": trigger,
                "min_value": min_value,
                "max_value": max_value,
            }
        )
        return self

    modulate = modulate_param
    add_param_modulation = modulate_param
    automate_param = modulate_param

    def _add_registered_stage(
        self,
        name: str,
        params: dict[str, Any],
        *,
        enabled: bool = True,
        stage_mix: float | None = None,
        mix_override: float | None = None,
    ) -> FXChain:
        desc = FX_STAGE_REGISTRY[name]
        merged = dict(desc.defaults)
        merged.update(params)
        processor, is_plugin = desc.factory(merged)
        eff_mix = 1.0
        if stage_mix is not None:
            eff_mix = float(np.clip(float(stage_mix), 0.0, 1.0))
        elif mix_override is not None and not desc.has_internal_mix:
            eff_mix = float(np.clip(float(mix_override), 0.0, 1.0))
        self._stages.append(
            FXStage(
                processor=processor,
                is_plugin=is_plugin,
                name=desc.name,
                enabled=bool(enabled),
                mix=eff_mix,
                method_name=desc.name,
                params=merged,
                plugin_config=_capture_plugin_config(processor) if is_plugin else {},
            )
        )
        return self

    def _add_parallel_stage(
        self,
        chains: Sequence[FXChain | Callable[[AudioBuffer], AudioBuffer] | None] | None,
        weights: Sequence[float] | None = None,
        *,
        enabled: bool = True,
        mix: float = 1.0,
    ) -> FXChain:
        if chains is None:
            raise ValueError("FXChain.parallel() requires chains=[...]")
        container = ParallelFX(chains, weights, enabled=True, mix=1.0)
        self._stages.append(
            FXStage(
                processor=container,
                is_plugin=False,
                name="parallel",
                enabled=enabled,
                mix=mix,
                method_name="parallel",
                params={"chains": list(chains), "weights": container.weights},
            )
        )
        return self

    def _parallel(
        self,
        chains: Sequence[FXChain | Callable[[AudioBuffer], AudioBuffer] | None] | None = None,
        weights: Sequence[float] | None = None,
        *,
        enabled: bool = True,
        mix: float = 1.0,
    ) -> FXChain:
        return self._add_parallel_stage(chains, weights, enabled=enabled, mix=mix)

    def highpass(
        self,
        cutoff_hz: float = 80.0,
        *,
        enabled: bool = True,
        stage_mix: float | None = None,
        mix: float | None = None,
    ) -> FXChain:
        """High-pass filter removing sub-bass rumble below ``cutoff_hz``."""
        return self._add_registered_stage(
            "highpass",
            {"cutoff_hz": cutoff_hz},
            enabled=enabled,
            stage_mix=stage_mix,
            mix_override=mix,
        )

    def lowpass(
        self,
        cutoff_hz: float = 16000.0,
        *,
        enabled: bool = True,
        stage_mix: float | None = None,
        mix: float | None = None,
    ) -> FXChain:
        """Low-pass filter rolling off highs above ``cutoff_hz``."""
        return self._add_registered_stage(
            "lowpass",
            {"cutoff_hz": cutoff_hz},
            enabled=enabled,
            stage_mix=stage_mix,
            mix_override=mix,
        )

    def peak_eq(
        self,
        cutoff_hz: float,
        gain_db: float,
        q: float = 1.0,
        *,
        enabled: bool = True,
        stage_mix: float | None = None,
        mix: float | None = None,
    ) -> FXChain:
        """Parametric peaking EQ bell filter."""
        return self._add_registered_stage(
            "peak_eq",
            {"cutoff_hz": cutoff_hz, "gain_db": gain_db, "q": q},
            enabled=enabled,
            stage_mix=stage_mix,
            mix_override=mix,
        )

    def low_shelf(
        self,
        cutoff_hz: float,
        gain_db: float,
        q: float = 0.707,
        *,
        enabled: bool = True,
        stage_mix: float | None = None,
        mix: float | None = None,
    ) -> FXChain:
        """Low-shelving EQ filter."""
        return self._add_registered_stage(
            "low_shelf",
            {"cutoff_hz": cutoff_hz, "gain_db": gain_db, "q": q},
            enabled=enabled,
            stage_mix=stage_mix,
            mix_override=mix,
        )

    def high_shelf(
        self,
        cutoff_hz: float,
        gain_db: float,
        q: float = 0.707,
        *,
        enabled: bool = True,
        stage_mix: float | None = None,
        mix: float | None = None,
    ) -> FXChain:
        """High-shelving EQ filter."""
        return self._add_registered_stage(
            "high_shelf",
            {"cutoff_hz": cutoff_hz, "gain_db": gain_db, "q": q},
            enabled=enabled,
            stage_mix=stage_mix,
            mix_override=mix,
        )

    def compressor(
        self,
        threshold_db: float = -18.0,
        ratio: float = 3.5,
        attack_ms: float = 8.0,
        release_ms: float = 90.0,
        *,
        enabled: bool = True,
        stage_mix: float | None = None,
        mix: float | None = None,
    ) -> FXChain:
        """Dynamic range compressor."""
        return self._add_registered_stage(
            "compressor",
            {
                "threshold_db": threshold_db,
                "ratio": ratio,
                "attack_ms": attack_ms,
                "release_ms": release_ms,
            },
            enabled=enabled,
            stage_mix=stage_mix,
            mix_override=mix,
        )

    def chorus(
        self,
        rate_hz: float = 1.0,
        depth: float = 0.2,
        mix: float = 0.2,
        *,
        enabled: bool = True,
        stage_mix: float | None = None,
    ) -> FXChain:
        """Stereo modulated chorus."""
        return self._add_registered_stage(
            "chorus",
            {"rate_hz": rate_hz, "depth": depth, "mix": mix},
            enabled=enabled,
            stage_mix=stage_mix,
        )

    def delay(
        self,
        delay_seconds: float = 0.25,
        feedback: float = 0.25,
        mix: float = 0.15,
        *,
        enabled: bool = True,
        stage_mix: float | None = None,
    ) -> FXChain:
        """Stereo feedback delay."""
        return self._add_registered_stage(
            "delay",
            {"delay_seconds": delay_seconds, "feedback": feedback, "mix": mix},
            enabled=enabled,
            stage_mix=stage_mix,
        )

    def reverb(
        self,
        room_size: float = 0.5,
        damping: float = 0.5,
        wet_level: float = 0.25,
        dry_level: float = 0.85,
        width: float = 1.0,
        *,
        enabled: bool = True,
        stage_mix: float | None = None,
        mix: float | None = None,
    ) -> FXChain:
        """Algorithmic Freeverb-style stereo reverb."""
        return self._add_registered_stage(
            "reverb",
            {
                "room_size": room_size,
                "damping": damping,
                "wet_level": wet_level,
                "dry_level": dry_level,
                "width": width,
            },
            enabled=enabled,
            stage_mix=stage_mix,
            mix_override=mix,
        )

    def distortion(
        self,
        drive_db: float = 12.0,
        *,
        enabled: bool = True,
        stage_mix: float | None = None,
        mix: float | None = None,
    ) -> FXChain:
        """Hyperbolic tangent overdrive distortion."""
        return self._add_registered_stage(
            "distortion",
            {"drive_db": drive_db},
            enabled=enabled,
            stage_mix=stage_mix,
            mix_override=mix,
        )

    def gain(
        self,
        gain_db: float = 0.0,
        *,
        enabled: bool = True,
        stage_mix: float | None = None,
        mix: float | None = None,
    ) -> FXChain:
        """Linear output gain trim in dB."""
        return self._add_registered_stage(
            "gain",
            {"gain_db": gain_db},
            enabled=enabled,
            stage_mix=stage_mix,
            mix_override=mix,
        )

    def pitch_shift(
        self,
        semitones: float = 0.0,
        *,
        enabled: bool = True,
        stage_mix: float | None = None,
        mix: float | None = None,
    ) -> FXChain:
        """Pitch shifter in semitones."""
        return self._add_registered_stage(
            "pitch_shift",
            {"semitones": semitones},
            enabled=enabled,
            stage_mix=stage_mix,
            mix_override=mix,
        )

    def de_esser(
        self,
        freq_hz: float = 6500.0,
        threshold_db: float = -24.0,
        ratio: float = 6.0,
        attack_ms: float = 2.0,
        release_ms: float = 40.0,
        *,
        enabled: bool = True,
        stage_mix: float | None = None,
        mix: float | None = None,
    ) -> FXChain:
        """Split-band Faust de-esser attenuating sibilance while preserving low/mid body."""
        return self._add_registered_stage(
            "de_esser",
            {
                "freq_hz": freq_hz,
                "threshold_db": threshold_db,
                "ratio": ratio,
                "attack_ms": attack_ms,
                "release_ms": release_ms,
            },
            enabled=enabled,
            stage_mix=stage_mix,
            mix_override=mix,
        )

    def convolution_reverb(
        self,
        preset: str = "concert_hall",
        *,
        wet: float = 0.28,
        dry: float = 1.0,
        rt60_sec: float | None = None,
        pre_delay_ms: float | None = None,
        hp_hz: float = 250.0,
        lp_hz: float = 7500.0,
        ir_path: str | Path | None = None,
        ir_name: str | None = None,
        true_stereo: bool = True,
        enabled: bool = True,
        stage_mix: float | None = None,
        mix: float | None = None,
    ) -> FXChain:
        """True stereo convolution reverb with Abbey Road wet-return filtering."""
        return self._add_registered_stage(
            "convolution_reverb",
            {
                "preset": preset,
                "wet": wet,
                "dry": dry,
                "rt60_sec": rt60_sec,
                "pre_delay_ms": pre_delay_ms,
                "hp_hz": hp_hz,
                "lp_hz": lp_hz,
                "ir_path": ir_path,
                "ir_name": ir_name,
                "true_stereo": true_stereo,
            },
            enabled=enabled,
            stage_mix=stage_mix,
            mix_override=mix,
        )

    def mono_below(
        self,
        cutoff_hz: float = 120.0,
        *,
        enabled: bool = True,
        stage_mix: float | None = None,
        mix: float | None = None,
    ) -> FXChain:
        """Collapse low frequencies below `cutoff_hz` to mono for tight sub phase coherence."""
        return self._add_registered_stage(
            "mono_below",
            {"cutoff_hz": cutoff_hz},
            enabled=enabled,
            stage_mix=stage_mix,
            mix_override=mix,
        )

    def stereo_width(
        self,
        width: float = 1.2,
        *,
        enabled: bool = True,
        stage_mix: float | None = None,
        mix: float | None = None,
    ) -> FXChain:
        """Adjust Mid/Side stereo width (`0.0`=mono, `1.0`=original, `1.5`=wide)."""
        return self._add_registered_stage(
            "stereo_width",
            {"width": width},
            enabled=enabled,
            stage_mix=stage_mix,
            mix_override=mix,
        )

    def saturate(
        self,
        drive_db: float = 6.0,
        mix: float = 0.35,
        *,
        enabled: bool = True,
        stage_mix: float | None = None,
    ) -> FXChain:
        """Warm analog soft-clipping saturation with dry/wet blend."""
        return self._add_registered_stage(
            "saturate",
            {"drive_db": drive_db, "mix": mix},
            enabled=enabled,
            stage_mix=stage_mix,
        )

    def ping_pong_delay(
        self,
        delay_seconds: float = 0.375,
        feedback: float = 0.32,
        mix: float = 0.22,
        hp_hz: float = 300.0,
        lp_hz: float = 5500.0,
        *,
        enabled: bool = True,
        stage_mix: float | None = None,
    ) -> FXChain:
        """Filtered stereo ping-pong delay."""
        return self._add_registered_stage(
            "ping_pong_delay",
            {
                "delay_seconds": delay_seconds,
                "feedback": feedback,
                "mix": mix,
                "hp_hz": hp_hz,
                "lp_hz": lp_hz,
            },
            enabled=enabled,
            stage_mix=stage_mix,
        )

    def tempo_delay(
        self,
        note: str = "8n.",
        bpm: float = 120.0,
        *,
        feedback: float = 0.35,
        ping_pong: bool = True,
        mix: float = 0.25,
        enabled: bool = True,
        stage_mix: float | None = None,
    ) -> FXChain:
        """Tempo-synced delay using vibewhl note notation (`'8n.'`, `'16n'`, `'4n'`)."""
        return self._add_registered_stage(
            "tempo_delay",
            {
                "note": note,
                "bpm": bpm,
                "feedback": feedback,
                "ping_pong": ping_pong,
                "mix": mix,
            },
            enabled=enabled,
            stage_mix=stage_mix,
        )

    def eq3(
        self,
        low_db: float = 0.0,
        mid_db: float = 0.0,
        high_db: float = 0.0,
        *,
        low_hz: float = 250.0,
        high_hz: float = 3500.0,
        enabled: bool = True,
        stage_mix: float | None = None,
        mix: float | None = None,
    ) -> FXChain:
        """3-band EQ with adjustable crossover points (vibewhl `eq` / crossover EQ)."""
        return self._add_registered_stage(
            "eq3",
            {
                "low_db": low_db,
                "mid_db": mid_db,
                "high_db": high_db,
                "low_hz": low_hz,
                "high_hz": high_hz,
            },
            enabled=enabled,
            stage_mix=stage_mix,
            mix_override=mix,
        )

    def phaser(
        self,
        rate_hz: float = 0.5,
        depth: float = 0.6,
        feedback: float = 0.35,
        mix: float = 0.5,
        *,
        enabled: bool = True,
        stage_mix: float | None = None,
    ) -> FXChain:
        """Sweeping notch phaser (vibewhl `phaser`)."""
        return self._add_registered_stage(
            "phaser",
            {"rate_hz": rate_hz, "depth": depth, "feedback": feedback, "mix": mix},
            enabled=enabled,
            stage_mix=stage_mix,
        )

    def bitcrusher(
        self,
        bits: float = 8.0,
        sample_rate_div: int = 1,
        mix: float = 0.5,
        *,
        enabled: bool = True,
        stage_mix: float | None = None,
    ) -> FXChain:
        """Bit-depth and sample-rate crusher (vibewhl `bitcrusher` / bitcrush)."""
        return self._add_registered_stage(
            "bitcrusher",
            {"bits": bits, "sample_rate_div": sample_rate_div, "mix": mix},
            enabled=enabled,
            stage_mix=stage_mix,
        )

    def tremolo(
        self,
        rate_hz: float = 4.0,
        depth: float = 0.5,
        stereo_phase_deg: float = 0.0,
        *,
        enabled: bool = True,
        stage_mix: float | None = None,
        mix: float | None = None,
    ) -> FXChain:
        """Amplitude tremolo (vibewhl `tremolo`)."""
        return self._add_registered_stage(
            "tremolo",
            {"rate_hz": rate_hz, "depth": depth, "stereo_phase_deg": stereo_phase_deg},
            enabled=enabled,
            stage_mix=stage_mix,
            mix_override=mix,
        )

    def flanger(
        self,
        rate_hz: float = 0.4,
        depth_ms: float = 3.0,
        delay_ms: float = 2.0,
        feedback: float = 0.35,
        mix: float = 0.5,
        *,
        enabled: bool = True,
        stage_mix: float | None = None,
    ) -> FXChain:
        """Stereo flanger (stereo flanger)."""
        return self._add_registered_stage(
            "flanger",
            {
                "rate_hz": rate_hz,
                "depth_ms": depth_ms,
                "delay_ms": delay_ms,
                "feedback": feedback,
                "mix": mix,
            },
            enabled=enabled,
            stage_mix=stage_mix,
        )

    def lofi(
        self,
        wow: float = 0.35,
        tone: float = 0.45,
        noise: float = 0.15,
        mix: float = 1.0,
        *,
        seed: int = 0x5EED,
        enabled: bool = True,
        stage_mix: float | None = None,
    ) -> FXChain:
        """Vintage tape wobble + band-limiting + vinyl noise (vibewhl `lofi`)."""
        return self._add_registered_stage(
            "lofi",
            {"wow": wow, "tone": tone, "noise": noise, "mix": mix, "seed": seed},
            enabled=enabled,
            stage_mix=stage_mix,
        )

    def resonant_filter(
        self,
        mode: Literal["lowpass", "highpass", "bandpass"] = "lowpass",
        cutoff_hz: float = 1200.0,
        q: float = 1.5,
        *,
        enabled: bool = True,
        stage_mix: float | None = None,
        mix: float | None = None,
    ) -> FXChain:
        """Resonant LP/HP/BP filter (vibewhl `filter` / dual filter)."""
        return self._add_registered_stage(
            "resonant_filter",
            {"mode": mode, "cutoff_hz": cutoff_hz, "q": q},
            enabled=enabled,
            stage_mix=stage_mix,
            mix_override=mix,
        )

    def bass_booster(
        self,
        freq_hz: float = 100.0,
        gain_db: float = 6.0,
        ratio: float = 2.0,
        *,
        enabled: bool = True,
        stage_mix: float | None = None,
        mix: float | None = None,
    ) -> FXChain:
        """Low-band harmonic bass booster (bass booster)."""
        return self._add_registered_stage(
            "bass_booster",
            {"freq_hz": freq_hz, "gain_db": gain_db, "ratio": ratio},
            enabled=enabled,
            stage_mix=stage_mix,
            mix_override=mix,
        )

    def waveshaper(
        self,
        drive: float = 0.5,
        mode: Literal["tanh", "fold", "hard", "asym"] = "tanh",
        mix: float = 1.0,
        *,
        enabled: bool = True,
        stage_mix: float | None = None,
    ) -> FXChain:
        """Non-linear waveshaper distortion (waveshaper)."""
        return self._add_registered_stage(
            "waveshaper",
            {"drive": drive, "mode": mode, "mix": mix},
            enabled=enabled,
            stage_mix=stage_mix,
        )

    def slew_distortion(
        self,
        max_slew: float = 0.15,
        drive: float = 1.5,
        mix: float = 1.0,
        *,
        enabled: bool = True,
        stage_mix: float | None = None,
    ) -> FXChain:
        """Slew-rate limiter distortion (slew distortion)."""
        return self._add_registered_stage(
            "slew_distortion",
            {"max_slew": max_slew, "drive": drive, "mix": mix},
            enabled=enabled,
            stage_mix=stage_mix,
        )

    def lomm(
        self,
        depth: float = 0.5,
        low_hz: float = 200.0,
        high_hz: float = 2500.0,
        up_ratio: float = 4.0,
        down_ratio: float = 4.0,
        *,
        enabled: bool = True,
        stage_mix: float | None = None,
        mix: float | None = None,
    ) -> FXChain:
        """3-band upward/downward multiband dynamics (OTT-style)."""
        return self._add_registered_stage(
            "lomm",
            {
                "depth": depth,
                "low_hz": low_hz,
                "high_hz": high_hz,
                "up_ratio": up_ratio,
                "down_ratio": down_ratio,
            },
            enabled=enabled,
            stage_mix=stage_mix,
            mix_override=mix,
        )

    def dispersion(
        self,
        freq_hz: float = 800.0,
        stages: int = 8,
        amount: float = 0.7,
        *,
        enabled: bool = True,
        stage_mix: float | None = None,
        mix: float | None = None,
    ) -> FXChain:
        """Cascaded allpass phase disperser (allpass dispersion)."""
        return self._add_registered_stage(
            "dispersion",
            {"freq_hz": freq_hz, "stages": stages, "amount": amount},
            enabled=enabled,
            stage_mix=stage_mix,
            mix_override=mix,
        )

    def frequency_shifter(
        self,
        shift_hz: float = 5.0,
        mix: float = 0.5,
        *,
        enabled: bool = True,
        stage_mix: float | None = None,
    ) -> FXChain:
        """Single-sideband Hilbert frequency shifter (SSB frequency shifter)."""
        return self._add_registered_stage(
            "frequency_shifter",
            {"shift_hz": shift_hz, "mix": mix},
            enabled=enabled,
            stage_mix=stage_mix,
        )

    def stereo_matrix(
        self,
        ll: float = 1.0,
        lr: float = 0.0,
        rl: float = 0.0,
        rr: float = 1.0,
        *,
        enabled: bool = True,
        stage_mix: float | None = None,
        mix: float | None = None,
    ) -> FXChain:
        """2x2 stereo channel routing matrix (stereo matrix)."""
        return self._add_registered_stage(
            "stereo_matrix",
            {"ll": ll, "lr": lr, "rl": rl, "rr": rr},
            enabled=enabled,
            stage_mix=stage_mix,
            mix_override=mix,
        )

    def multitap_echo(
        self,
        taps_ms: Sequence[float] = (120.0, 240.0, 360.0),
        gains: Sequence[float] = (0.5, 0.35, 0.2),
        mix: float = 0.3,
        *,
        enabled: bool = True,
        stage_mix: float | None = None,
    ) -> FXChain:
        """Multi-tap stereo delay (multitap echo)."""
        return self._add_registered_stage(
            "multitap_echo",
            {"taps_ms": tuple(taps_ms), "gains": tuple(gains), "mix": mix},
            enabled=enabled,
            stage_mix=stage_mix,
        )

    def auto_pan(
        self,
        *,
        bpm: float | None = None,
        note: str = "2n",
        rate_hz: float | None = None,
        depth: float = 0.85,
        phase_deg: float = 0.0,
        enabled: bool = True,
        stage_mix: float | None = None,
        mix: float | None = None,
    ) -> FXChain:
        """Tempo-synced stereo pendulum auto-panner."""
        return self._add_registered_stage(
            "auto_pan",
            {
                "bpm": bpm,
                "note": note,
                "rate_hz": rate_hz,
                "depth": depth,
                "phase_deg": phase_deg,
            },
            enabled=enabled,
            stage_mix=stage_mix,
            mix_override=mix,
        )

    def tape_stop(
        self,
        *,
        start_sec: float | None = None,
        duration_sec: float | None = None,
        start_beat: float | None = None,
        duration_beats: float | None = None,
        timeline: Timeline | None = None,
        curve: float = 2.0,
        mute_after: bool = False,
        silence_after_beats: float = 0.0,
        silence_after_sec: float = 0.0,
        enabled: bool = True,
        stage_mix: float | None = None,
        mix: float | None = None,
    ) -> FXChain:
        """Vinyl brake / tape power-off pitch-down halt."""
        return self._add_registered_stage(
            "tape_stop",
            {
                "start_sec": start_sec,
                "duration_sec": duration_sec,
                "start_beat": start_beat,
                "duration_beats": duration_beats,
                "timeline": timeline,
                "curve": curve,
                "mute_after": mute_after,
                "silence_after_beats": silence_after_beats,
                "silence_after_sec": silence_after_sec,
            },
            enabled=enabled,
            stage_mix=stage_mix,
            mix_override=mix,
        )

    def stutter_glitch(
        self,
        *,
        start_beat: float,
        duration_beats: float,
        timeline: Timeline,
        slice_note: str = "16n",
        accelerate: bool = False,
        bits: float = 6.0,
        sample_rate_div: int = 4,
        mix: float = 1.0,
        enabled: bool = True,
        stage_mix: float | None = None,
    ) -> FXChain:
        """Glitch / bitcrush stutter fill within a beat window."""
        return self._add_registered_stage(
            "stutter_glitch",
            {
                "start_beat": start_beat,
                "duration_beats": duration_beats,
                "timeline": timeline,
                "slice_note": slice_note,
                "accelerate": accelerate,
                "bits": bits,
                "sample_rate_div": sample_rate_div,
                "mix": mix,
            },
            enabled=enabled,
            stage_mix=stage_mix,
        )

    def trance_gate(
        self,
        *,
        bpm: float,
        note: str = "16n",
        duty: float = 0.55,
        depth: float = 1.0,
        attack_ms: float = 1.5,
        release_ms: float = 3.5,
        pattern: Sequence[float] | None = None,
        enabled: bool = True,
        stage_mix: float | None = None,
        mix: float | None = None,
    ) -> FXChain:
        """Tempo-synced rhythmic gate/chopper."""
        return self._add_registered_stage(
            "trance_gate",
            {
                "bpm": bpm,
                "note": note,
                "duty": duty,
                "depth": depth,
                "attack_ms": attack_ms,
                "release_ms": release_ms,
                "pattern": pattern,
            },
            enabled=enabled,
            stage_mix=stage_mix,
            mix_override=mix,
        )

    def automated_filter(
        self,
        *,
        mode: Literal["lowpass", "highpass", "bandpass"] = "highpass",
        cutoff_lane: AutomationLane,
        timeline: Timeline,
        high_cutoff_lane: AutomationLane | None = None,
        mix_lane: AutomationLane | None = None,
        q: float = 1.6,
        order: int = 2,
        hop: int = 512,
        enabled: bool = True,
        stage_mix: float | None = None,
        mix: float | None = None,
    ) -> FXChain:
        """Click-free time-varying LP/HP/BP filter sweep driven by AutomationLane(s)."""
        return self._add_registered_stage(
            "automated_filter",
            {
                "mode": mode,
                "cutoff_lane": cutoff_lane,
                "timeline": timeline,
                "high_cutoff_lane": high_cutoff_lane,
                "mix_lane": mix_lane,
                "q": q,
                "order": order,
                "hop": hop,
            },
            enabled=enabled,
            stage_mix=stage_mix,
            mix_override=mix,
        )

    def hard_cut(
        self,
        *,
        cut_sec: float | None = None,
        cut_beat: float | None = None,
        timeline: Timeline | None = None,
        fade_ms: float = 15.0,
        enabled: bool = True,
        stage_mix: float | None = None,
        mix: float | None = None,
    ) -> FXChain:
        """Abruptly mute audio (including all reverb/delay tails) to exact digital silence (0.0)."""
        return self._add_registered_stage(
            "hard_cut",
            {
                "cut_sec": cut_sec,
                "cut_beat": cut_beat,
                "timeline": timeline,
                "fade_ms": fade_ms,
            },
            enabled=enabled,
            stage_mix=stage_mix,
            mix_override=mix,
        )

    def windowed(
        self,
        *,
        start_beat: float,
        end_beat: float,
        timeline: Timeline,
        fn: Callable[[AudioBuffer], AudioBuffer],
        fade_ms: float = 10.0,
        enabled: bool = True,
        stage_mix: float | None = None,
        mix: float | None = None,
    ) -> FXChain:
        """Apply `fn` (an FXChain or callable) only within `[start_beat, end_beat)`."""
        return self._add_registered_stage(
            "windowed",
            {
                "start_beat": start_beat,
                "end_beat": end_beat,
                "timeline": timeline,
                "fn": fn,
                "fade_ms": fade_ms,
            },
            enabled=enabled,
            stage_mix=stage_mix,
            mix_override=mix,
        )

    def dynamic_eq(
        self,
        freq_hz: float = 3200.0,
        *,
        q: float = 1.4,
        threshold_db: float = -24.0,
        max_cut_db: float = 5.0,
        ratio: float = 3.0,
        attack_ms: float = 8.0,
        release_ms: float = 90.0,
        trigger: AudioBuffer | None = None,
        enabled: bool = True,
        stage_mix: float | None = None,
        mix: float | None = None,
    ) -> FXChain:
        """Dynamic EQ: attenuates a target band only when `trigger`/input has band energy above `threshold_db`."""
        return self._add_registered_stage(
            "dynamic_eq",
            {
                "freq_hz": freq_hz,
                "q": q,
                "threshold_db": threshold_db,
                "max_cut_db": max_cut_db,
                "ratio": ratio,
                "attack_ms": attack_ms,
                "release_ms": release_ms,
                "trigger": trigger,
            },
            enabled=enabled,
            stage_mix=stage_mix,
            mix_override=mix,
        )

    def transient_shaper(
        self,
        attack: float = 0.35,
        sustain: float = 0.0,
        ceiling_db: float | None = None,
        *,
        enabled: bool = True,
        stage_mix: float | None = None,
        mix: float | None = None,
    ) -> FXChain:
        """Level-independent differential-envelope transient shaper."""
        return self._add_registered_stage(
            "transient_shaper",
            {"attack": attack, "sustain": sustain, "ceiling_db": ceiling_db},
            enabled=enabled,
            stage_mix=stage_mix,
            mix_override=mix,
        )

    def console_strip(
        self,
        *,
        hpf_hz: float = 20.0,
        lpf_hz: float = 20000.0,
        low_db: float = 0.0,
        low_mid_db: float = 0.0,
        high_mid_db: float = 0.0,
        high_db: float = 0.0,
        low_hz: float = 80.0,
        low_mid_hz: float = 250.0,
        high_mid_hz: float = 2500.0,
        high_hz: float = 10000.0,
        low_mid_q: float = 0.9,
        high_mid_q: float = 1.1,
        threshold_db: float = -18.0,
        ratio: float = 2.0,
        attack_ms: float = 10.0,
        release_ms: float = 100.0,
        knee_db: float = 6.0,
        makeup_db: float = 0.0,
        warmth: float = 0.0,
        mix: float = 1.0,
        enabled: bool = True,
        stage_mix: float | None = None,
    ) -> FXChain:
        """Clean-room SSL/Harrison-style channel/bus strip."""
        return self._add_registered_stage(
            "console_strip",
            {
                "hpf_hz": hpf_hz,
                "lpf_hz": lpf_hz,
                "low_db": low_db,
                "low_mid_db": low_mid_db,
                "high_mid_db": high_mid_db,
                "high_db": high_db,
                "low_hz": low_hz,
                "low_mid_hz": low_mid_hz,
                "high_mid_hz": high_mid_hz,
                "high_hz": high_hz,
                "low_mid_q": low_mid_q,
                "high_mid_q": high_mid_q,
                "threshold_db": threshold_db,
                "ratio": ratio,
                "attack_ms": attack_ms,
                "release_ms": release_ms,
                "knee_db": knee_db,
                "makeup_db": makeup_db,
                "warmth": warmth,
                "mix": mix,
            },
            enabled=enabled,
            stage_mix=stage_mix,
        )

    def optical_leveler(
        self,
        *,
        threshold_db: float = -18.0,
        ratio: float = 3.0,
        attack_ms: float = 10.0,
        release_ms: float = 120.0,
        slow_release_ms: float = 1500.0,
        makeup_db: float = 0.0,
        mode: Literal["compress", "limit"] = "compress",
        mix: float = 1.0,
        harmonics: float = 0.15,
        enabled: bool = True,
        stage_mix: float | None = None,
    ) -> FXChain:
        """Program-dependent LA-2A-style optical leveler."""
        return self._add_registered_stage(
            "optical_leveler",
            {
                "threshold_db": threshold_db,
                "ratio": ratio,
                "attack_ms": attack_ms,
                "release_ms": release_ms,
                "slow_release_ms": slow_release_ms,
                "makeup_db": makeup_db,
                "mode": mode,
                "mix": mix,
                "harmonics": harmonics,
            },
            enabled=enabled,
            stage_mix=stage_mix,
        )

    def multiband_saturator(
        self,
        *,
        crossover_hz: Sequence[float] = (120.0, 800.0, 4000.0),
        style: Literal["tube", "tape", "transistor", "fuzz"] = "tube",
        drive_db: float = 6.0,
        mix: float = 1.0,
        oversample: int = 2,
        auto_gain: bool = True,
        enabled: bool = True,
        stage_mix: float | None = None,
    ) -> FXChain:
        """4-band Linkwitz-Riley crossover saturator with soxr oversampling."""
        return self._add_registered_stage(
            "multiband_saturator",
            {
                "crossover_hz": tuple(crossover_hz),
                "style": style,
                "drive_db": drive_db,
                "mix": mix,
                "oversample": oversample,
                "auto_gain": auto_gain,
            },
            enabled=enabled,
            stage_mix=stage_mix,
        )

    def shimmer_reverb(
        self,
        *,
        preset: str = "shimmer",
        wet: float = 0.35,
        dry: float = 1.0,
        rt60_sec: float = 4.0,
        shift_semitones: float = 12.0,
        feedback: float = 0.55,
        hp_hz: float = 180.0,
        lp_hz: float = 8500.0,
        enabled: bool = True,
        stage_mix: float | None = None,
        mix: float | None = None,
    ) -> FXChain:
        """Shimmer / supermassive lush pitch-shifted feedback reverb."""
        return self._add_registered_stage(
            "shimmer_reverb",
            {
                "preset": preset,
                "wet": wet,
                "dry": dry,
                "rt60_sec": rt60_sec,
                "shift_semitones": shift_semitones,
                "feedback": feedback,
                "hp_hz": hp_hz,
                "lp_hz": lp_hz,
            },
            enabled=enabled,
            stage_mix=stage_mix,
            mix_override=mix,
        )

    def supermassive_reverb(
        self,
        *,
        preset: str = "supermassive",
        wet: float = 0.35,
        dry: float = 1.0,
        rt60_sec: float = 8.0,
        shift_semitones: float = 12.0,
        feedback: float = 0.55,
        hp_hz: float = 180.0,
        lp_hz: float = 8500.0,
        enabled: bool = True,
        stage_mix: float | None = None,
        mix: float | None = None,
    ) -> FXChain:
        """Supermassive wall-of-sound shimmer reverb."""
        return self._add_registered_stage(
            "supermassive_reverb",
            {
                "preset": preset,
                "wet": wet,
                "dry": dry,
                "rt60_sec": rt60_sec,
                "shift_semitones": shift_semitones,
                "feedback": feedback,
                "hp_hz": hp_hz,
                "lp_hz": lp_hz,
            },
            enabled=enabled,
            stage_mix=stage_mix,
            mix_override=mix,
        )

    def future_bass_wobble(
        self,
        *,
        segments: Sequence[tuple[float, float, float, str, float, float, float]],
        timeline: Timeline,
        q: float = 1.1,
        hop: int = 64,
        enabled: bool = True,
        stage_mix: float | None = None,
        mix: float | None = None,
    ) -> FXChain:
        """Tempo-synced future-bass LFO lowpass wobble filter."""
        return self._add_registered_stage(
            "future_bass_wobble",
            {"segments": list(segments), "timeline": timeline, "q": q, "hop": hop},
            enabled=enabled,
            stage_mix=stage_mix,
            mix_override=mix,
        )

    def sidechain_duck(
        self,
        trigger: AudioBuffer | None = None,
        *,
        threshold_db: float = -24.0,
        ratio: float = 6.0,
        attack_ms: float = 5.0,
        release_ms: float = 120.0,
        enabled: bool = True,
        stage_mix: float | None = None,
        mix: float | None = None,
    ) -> FXChain:
        """Duck audio using an explicit ``trigger`` or ``process(..., sidechain_trigger=...)`` key."""
        return self._add_registered_stage(
            "sidechain_duck",
            {
                "trigger": trigger,
                "threshold_db": threshold_db,
                "ratio": ratio,
                "attack_ms": attack_ms,
                "release_ms": release_ms,
            },
            enabled=enabled,
            stage_mix=stage_mix,
            mix_override=mix,
        )

    def parallel_saturate(
        self,
        drive_db: float = 14.0,
        mix: float = 0.25,
        *,
        enabled: bool = True,
        stage_mix: float | None = None,
    ) -> FXChain:
        """Blend unity-RMS soft-clipped parallel saturation back into the signal."""
        return self._add_registered_stage(
            "parallel_saturate",
            {"drive_db": drive_db, "mix": mix},
            enabled=enabled,
            stage_mix=stage_mix,
        )

    def dynamic_vocal_pocket(
        self,
        vocal: AudioBuffer | None = None,
        *,
        threshold_db: float = -24.0,
        ratio: float = 3.0,
        attack_ms: float = 10.0,
        release_ms: float = 140.0,
        enabled: bool = True,
        stage_mix: float | None = None,
        mix: float | None = None,
    ) -> FXChain:
        """Gently duck an instrumental bus whenever a vocal key buffer is active."""
        return self._add_registered_stage(
            "dynamic_vocal_pocket",
            {
                "vocal": vocal,
                "threshold_db": threshold_db,
                "ratio": ratio,
                "attack_ms": attack_ms,
                "release_ms": release_ms,
            },
            enabled=enabled,
            stage_mix=stage_mix,
            mix_override=mix,
        )

    def multiband_sidechain_duck(
        self,
        trigger: AudioBuffer | None = None,
        *,
        threshold_db: float = -24.0,
        ratio: float = 4.0,
        max_depth_db: float = 9.0,
        attack_ms: float = 3.0,
        release_ms: float = 95.0,
        low_hz: float | None = None,
        high_hz: float | None = None,
        key_hp_hz: float | None = None,
        key_lp_hz: float | None = None,
        enabled: bool = True,
        stage_mix: float | None = None,
        mix: float | None = None,
    ) -> FXChain:
        """Full-band or multiband envelope-follower sidechain ducker with optional key filtering."""
        return self._add_registered_stage(
            "multiband_sidechain_duck",
            {
                "trigger": trigger,
                "threshold_db": threshold_db,
                "ratio": ratio,
                "max_depth_db": max_depth_db,
                "attack_ms": attack_ms,
                "release_ms": release_ms,
                "low_hz": low_hz,
                "high_hz": high_hz,
                "key_hp_hz": key_hp_hz,
                "key_lp_hz": key_lp_hz,
            },
            enabled=enabled,
            stage_mix=stage_mix,
            mix_override=mix,
        )

    def master_bus(
        self,
        *,
        target_lufs: float = -10.5,
        ceiling_dbtp: float = -1.0,
        tolerance_lufs: float = 0.15,
        max_iters: int = 16,
        look: str | Any | None = None,
        enabled: bool = True,
        stage_mix: float | None = None,
        mix: float | None = None,
    ) -> FXChain:
        """Iterative LUFS + 4x oversampled true-peak mastering bus."""
        return self._add_registered_stage(
            "master_bus",
            {
                "target_lufs": target_lufs,
                "ceiling_dbtp": ceiling_dbtp,
                "tolerance_lufs": tolerance_lufs,
                "max_iters": max_iters,
                "look": look,
            },
            enabled=enabled,
            stage_mix=stage_mix,
            mix_override=mix,
        )

    def ducked_dark_echo(
        self,
        *,
        bpm: float = 120.0,
        note: str = "4n",
        feedback: float = 0.35,
        mix: float = 0.25,
        hp_hz: float = 280.0,
        lp_hz: float = 6000.0,
        duck_amount: float = 0.40,
        wet_only: bool = False,
        enabled: bool = True,
        stage_mix: float | None = None,
    ) -> FXChain:
        """Tempo-synced dark filtered ping-pong echo that ducks cleanly under the dry signal."""
        return self._add_registered_stage(
            "ducked_dark_echo",
            {
                "bpm": bpm,
                "note": note,
                "feedback": feedback,
                "mix": mix,
                "hp_hz": hp_hz,
                "lp_hz": lp_hz,
                "duck_amount": duck_amount,
                "wet_only": wet_only,
            },
            enabled=enabled,
            stage_mix=stage_mix,
        )

    def de_harsh_eq(
        self,
        *,
        harsh_cut_db: float = -3.0,
        mud_cut_db: float = -1.8,
        cymbal_tame_db: float = -2.0,
        enabled: bool = True,
        stage_mix: float | None = None,
        mix: float | None = None,
    ) -> FXChain:
        """Studio anti-harshness EQ carving 300 Hz mud, 2.8 kHz fatigue, and 9.5 kHz fizz."""
        return self._add_registered_stage(
            "de_harsh_eq",
            {
                "harsh_cut_db": harsh_cut_db,
                "mud_cut_db": mud_cut_db,
                "cymbal_tame_db": cymbal_tame_db,
            },
            enabled=enabled,
            stage_mix=stage_mix,
            mix_override=mix,
        )

    @staticmethod
    def _apply_stage_mix(stage: FXStage, dry: AudioBuffer, wet: AudioBuffer) -> AudioBuffer:
        if stage.mix >= 1.0:
            return wet
        m = float(np.clip(stage.mix, 0.0, 1.0))
        length = max(dry.num_samples, wet.num_samples)
        dry_aligned = dry.pad_or_trim(length)
        wet_aligned = wet.pad_or_trim(length)
        out = dry_aligned.data.astype(np.float32) * (1.0 - m) + wet_aligned.data.astype(np.float32) * m
        return AudioBuffer(out.astype(np.float32))

    def _process_stage(
        self,
        stage: FXStage,
        current: AudioBuffer,
        *,
        sidechain_trigger: AudioBuffer | None = None,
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
            wet = temp.process_wet(current)
            return self._apply_stage_mix(stage, current, wet)
        return stage.process(current)

    def _process_stage_modulated(
        self,
        stage: FXStage,
        current: AudioBuffer,
        curves: dict[str, np.ndarray],
        *,
        sidechain_trigger: AudioBuffer | None = None,
    ) -> AudioBuffer:
        n = current.num_samples
        if n == 0 or not stage.enabled or stage.mix <= 0.0:
            return current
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
            if float(np.ptp(arr)) < 1e-9:
                const_overrides[param] = float(arr[0])
            else:
                varying[param] = arr
        if const_overrides and stage.params:
            # If all modulation is constant, render exactly like a static stage.
            if all(abs(const_overrides[p] - stage.get_param(p)) < 1e-7 for p in const_overrides):
                const_overrides = {}
            elif not varying:
                try:
                    temp = stage.fresh_stage(const_overrides)
                    wet = self._process_stage(temp, current, sidechain_trigger=sidechain_trigger)
                    return self._apply_stage_mix(stage, current, wet)
                except (KeyError, ValueError, TypeError, RuntimeError):
                    pass
        if not varying:
            return self._process_stage(stage, current, sidechain_trigger=sidechain_trigger)

        # Pedalboard Delay is stateful. Rebuilding a processor for overlapping
        # modulation blocks resets its delay line and drops all feedback repeats.
        # Evaluate the delay recurrence continuously across the full buffer for
        # varying delay_seconds, feedback, mix, simultaneous curves, and constant overrides.
        if stage.name == "delay" and set(varying) <= {"delay_seconds", "feedback", "mix"}:
            if "feedback" in varying:
                feedback = np.clip(varying["feedback"], 0.0, 0.999).astype(np.float32, copy=False)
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
                    np.clip(const_overrides.get("mix", stage.get_param("mix")), 0.0, 1.0)
                )

            if "delay_seconds" not in varying:
                eff_delay_sec = float(
                    const_overrides.get("delay_seconds", stage.get_param("delay_seconds"))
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
                in_data = current.data.astype(np.float32, copy=False)
                delayed = np.zeros((2, n), dtype=np.float32)
                delay_samps = np.maximum(0.0, varying["delay_seconds"].astype(np.float64)) * float(
                    SAMPLE_RATE
                )
                for i in range(n):
                    d = float(delay_samps[i])
                    if d <= 0.0:
                        delayed[0, i] = in_data[0, i]
                        delayed[1, i] = in_data[1, i]
                        continue
                    src = i - d
                    if src < 0.0:
                        continue
                    k0 = int(src)
                    frac = src - k0
                    if k0 >= i:
                        delayed[0, i] = in_data[0, i]
                        delayed[1, i] = in_data[1, i]
                        continue
                    fb0 = float(feedback[k0])
                    v0_l = float(in_data[0, k0]) + float(delayed[0, k0]) * fb0
                    v0_r = float(in_data[1, k0]) + float(delayed[1, k0]) * fb0
                    if frac <= 0.0 or k0 + 1 >= i:
                        delayed[0, i] = v0_l
                        delayed[1, i] = v0_r
                    else:
                        k1 = k0 + 1
                        fb1 = float(feedback[k1])
                        v1_l = float(in_data[0, k1]) + float(delayed[0, k1]) * fb1
                        v1_r = float(in_data[1, k1]) + float(delayed[1, k1]) * fb1
                        w0 = 1.0 - frac
                        delayed[0, i] = w0 * v0_l + frac * v1_l
                        delayed[1, i] = w0 * v0_r + frac * v1_r
            plugin_out = (
                current.data.astype(np.float32) * (1.0 - internal_mix)
                + delayed.astype(np.float32) * internal_mix
            )
            return self._apply_stage_mix(stage, current, AudioBuffer(plugin_out))

        hop = min(1024, max(64, n // 4 if n >= 256 else 64))
        if n <= 64:
            overrides = {p: float(v[0]) for p, v in varying.items()}
            overrides = {**const_overrides, **overrides}
            try:
                temp = stage.fresh_stage(overrides)
                temp.enabled = True
                temp.mix = 1.0  # original stage mix is applied once by _apply_stage_mix
                wet = self._process_stage(temp, current, sidechain_trigger=sidechain_trigger)
                return self._apply_stage_mix(stage, current, wet)
            except (KeyError, ValueError, TypeError, RuntimeError):
                return self._process_stage(stage, current, sidechain_trigger=sidechain_trigger)

        block = 2 * hop
        pad_in = np.zeros((2, hop + n + hop), dtype=np.float32)
        pad_in[:, hop : hop + n] = current.data
        out_pad = np.zeros_like(pad_in)
        win_acc = np.zeros(pad_in.shape[1], dtype=np.float32)
        k = np.arange(block, dtype=np.float32)
        win = 0.5 - 0.5 * np.cos(2.0 * np.pi * k / float(block))
        center = 0
        temp_stage: FXStage | None = None  # reused across blocks: preserves plugin LFO/envelope state
        while center - hop < n:
            p0 = center  # padded start corresponding to original center-hop
            seg = pad_in[:, p0 : p0 + block]
            if seg.shape[1] < block:
                seg = np.pad(seg, ((0, 0), (0, block - seg.shape[1])))
            idx = min(n - 1, max(0, center))
            overrides = {p: float(v[idx]) for p, v in varying.items()}
            try:
                block_overrides = {**const_overrides, **overrides}
                if temp_stage is None:
                    temp_stage = stage.fresh_stage(block_overrides)
                    temp_stage.enabled = True
                    temp_stage.mix = 1.0  # original stage mix applied once, below
                else:
                    for _rk, _val in block_overrides.items():
                        _key = temp_stage.param_name(str(_rk))
                        _resolved = temp_stage._resolve_value(str(_rk), _key, float(_val))
                        if temp_stage.is_plugin:
                            try:
                                setattr(temp_stage.processor, _key, _resolved)
                                temp_stage.params[_key] = _resolved
                                temp_stage.plugin_config[_key] = _resolved
                            except (AttributeError, RuntimeError, TypeError, ValueError):
                                temp_stage.set_param(str(_rk), float(_val))
                        else:
                            temp_stage.set_param(str(_rk), float(_val))
                wet_buf = self._process_stage(
                    temp_stage, AudioBuffer(seg.copy()), sidechain_trigger=sidechain_trigger
                )
                wet = wet_buf.data.astype(np.float32)
            except (KeyError, ValueError, TypeError, RuntimeError):
                wet = (
                    stage.process_wet(AudioBuffer(seg.copy()))
                    .pad_or_trim(block)
                    .data.astype(np.float32)
                )
            w = win
            valid_end = min(pad_in.shape[1], p0 + block)
            if valid_end > p0:
                ln = valid_end - p0
                out_pad[:, p0:valid_end] += wet[:, :ln] * w[:ln][np.newaxis, :]
                win_acc[p0:valid_end] += w[:ln]
            center += hop
        denom = np.maximum(win_acc[hop : hop + n], 1e-6)
        result = out_pad[:, hop : hop + n] / denom[np.newaxis, :]
        return self._apply_stage_mix(stage, current, AudioBuffer(result.astype(np.float32)))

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
                idx = int(entry["stage"])
                stage = self._stages[idx]
                if not stage.enabled:
                    continue
                source = entry["source"]
                trigger = entry.get("trigger")
                # Determine N from explicit render length, entry override, or source span.
                n = int(num_samples or 0)
                if not n:
                    n = int(entry.get("num_samples") or 0)
                if not n:
                    if hasattr(source, "points"):
                        n = max(1, int(tl.beats_to_samples(max((p.beat for p in source.points), default=1.0))))
                    else:
                        n = max(1, int(tl.bars_to_samples(1.0)))
                raw = evaluate_modulator(source, tl, n, trigger=trigger, target=entry["param"])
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
                    vals = float(base) + depth * curve if entry.get("base") is not None else depth * curve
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

    def process(
        self,
        buf: AudioBuffer,
        *,
        param_curves: dict[Any, dict[str, Any]] | None = None,
        timeline: Timeline | None = None,
        sidechain_trigger: AudioBuffer | None = None,
    ) -> AudioBuffer:
        """Process ``buf`` through all active stages in order.

        ``mix=0.0`` or ``enabled=False`` stages are skipped bit-identically.
        Optional ``param_curves`` maps stage index/name -> parameter -> array for
        block overlap-add parameter modulation.
        """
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
                board = Pedalboard(pb_batch)
                out = board(current.data, SAMPLE_RATE).astype(np.float32)
                current = AudioBuffer(out).pad_or_trim(current.num_samples)
                pb_batch = []

        for idx, stage in enumerate(self._stages):
            if not stage.enabled:
                continue
            if idx in compiled:
                if stage.mix <= 0.0:
                    continue
                _flush_pb()
                current = self._process_stage_modulated(
                    stage, current, compiled[idx], sidechain_trigger=sidechain_trigger
                )
                continue
            if stage.mix <= 0.0:
                continue
            if stage.is_plugin and stage.mix >= 1.0:
                pb_batch.append(stage.processor)
            else:
                _flush_pb()
                current = self._process_stage(stage, current, sidechain_trigger=sidechain_trigger)

        _flush_pb()
        return current

    def __call__(
        self,
        buf: AudioBuffer,
        *,
        param_curves: dict[Any, dict[str, Any]] | None = None,
        timeline: Timeline | None = None,
        sidechain_trigger: AudioBuffer | None = None,
    ) -> AudioBuffer:
        return self.process(
            buf,
            param_curves=param_curves,
            timeline=timeline,
            sidechain_trigger=sidechain_trigger,
        )


class _ParallelDescriptor:
    """Allow both ``chain.parallel([...])`` and ``FXChain.parallel([...])``."""

    def __get__(self, obj: Any, owner: type[FXChain] | None = None) -> Callable[..., Any]:
        cls = owner or FXChain

        if obj is None:
            def class_parallel(
                chains: Sequence[Any] | None = None,
                weights: Sequence[float] | None = None,
                *,
                enabled: bool = True,
                mix: float = 1.0,
            ) -> FXChain:
                """Create a new FXChain containing a parallel multi-branch container."""
                return cls()._add_parallel_stage(chains, weights, enabled=enabled, mix=mix)

            return class_parallel

        def instance_parallel(
            chains: Sequence[Any] | None = None,
            weights: Sequence[float] | None = None,
            *,
            enabled: bool = True,
            mix: float = 1.0,
        ) -> FXChain:
            """Append a parallel multi-branch container to this FXChain."""
            return obj._add_parallel_stage(chains, weights, enabled=enabled, mix=mix)

        return instance_parallel

    def __set__(self, obj: Any, value: Any) -> None:  # pragma: no cover
        raise AttributeError("FXChain.parallel is read-only")


_parallel_descriptor = _ParallelDescriptor()
FXChain.parallel = _parallel_descriptor  # type: ignore[assignment]
FXChain.add_parallel = _parallel_descriptor  # type: ignore[attr-defined]
FXChain.split_parallel = _parallel_descriptor  # type: ignore[attr-defined]


# ------------------------------------------------------------------ Declarative Stage Registry


def _make_eq3_processor(p: dict[str, Any]) -> tuple[Callable[[AudioBuffer], AudioBuffer], bool]:
    low_hz = float(p["low_hz"])
    high_hz = float(p["high_hz"])
    mid_hz = float(np.sqrt(max(20.0, low_hz) * max(100.0, high_hz)))
    board = Pedalboard(
        [
            LowShelfFilter(cutoff_frequency_hz=low_hz, gain_db=float(p["low_db"]), q=0.707),
            PeakFilter(cutoff_frequency_hz=mid_hz, gain_db=float(p["mid_db"]), q=0.7),
            HighShelfFilter(cutoff_frequency_hz=high_hz, gain_db=float(p["high_db"]), q=0.707),
        ]
    )

    def _run_eq3(buf: AudioBuffer) -> AudioBuffer:
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        out = board(buf.data, SAMPLE_RATE).astype(np.float32)
        return AudioBuffer(out).pad_or_trim(buf.num_samples)

    return _run_eq3, False


def _make_tempo_delay_processor(p: dict[str, Any]) -> tuple[Any, bool]:
    sec = _ext_fx.note_value_to_seconds(str(p["note"]), float(p["bpm"]))
    fb = float(p["feedback"])
    mix_val = float(p["mix"])
    if bool(p["ping_pong"]):
        return (
            lambda b: ping_pong_delay(b, delay_seconds=sec, feedback=fb, mix=mix_val),
            False,
        )
    return Delay(delay_seconds=sec, feedback=fb, mix=mix_val), True


def _make_transient_shaper_processor(p: dict[str, Any]) -> tuple[Callable[[AudioBuffer], AudioBuffer], bool]:
    from vibewhl.fx.studio_chains import transient_shaper as _transient_shaper

    return (
        lambda b: _transient_shaper(
            b,
            attack=float(p["attack"]),
            sustain=float(p["sustain"]),
            ceiling_db=p["ceiling_db"],
        ),
        False,
    )


def _make_console_strip_processor(p: dict[str, Any]) -> tuple[Callable[[AudioBuffer], AudioBuffer], bool]:
    from vibewhl.fx.console import console_strip as _console_strip

    return (
        lambda b: _console_strip(
            b,
            hpf_hz=float(p["hpf_hz"]),
            lpf_hz=float(p["lpf_hz"]),
            low_db=float(p["low_db"]),
            low_mid_db=float(p["low_mid_db"]),
            high_mid_db=float(p["high_mid_db"]),
            high_db=float(p["high_db"]),
            low_hz=float(p["low_hz"]),
            low_mid_hz=float(p["low_mid_hz"]),
            high_mid_hz=float(p["high_mid_hz"]),
            high_hz=float(p["high_hz"]),
            low_mid_q=float(p["low_mid_q"]),
            high_mid_q=float(p["high_mid_q"]),
            threshold_db=float(p["threshold_db"]),
            ratio=float(p["ratio"]),
            attack_ms=float(p["attack_ms"]),
            release_ms=float(p["release_ms"]),
            knee_db=float(p["knee_db"]),
            makeup_db=float(p["makeup_db"]),
            warmth=float(p["warmth"]),
            mix=float(p["mix"]),
        ),
        False,
    )


def _make_optical_leveler_processor(p: dict[str, Any]) -> tuple[Callable[[AudioBuffer], AudioBuffer], bool]:
    from vibewhl.fx.dynamics import optical_leveler as _optical_leveler

    return (
        lambda b: _optical_leveler(
            b,
            threshold_db=float(p["threshold_db"]),
            ratio=float(p["ratio"]),
            attack_ms=float(p["attack_ms"]),
            release_ms=float(p["release_ms"]),
            slow_release_ms=float(p["slow_release_ms"]),
            makeup_db=float(p["makeup_db"]),
            mode=p["mode"],
            mix=float(p["mix"]),
            harmonics=float(p["harmonics"]),
        ),
        False,
    )


def _make_multiband_saturator_processor(p: dict[str, Any]) -> tuple[Callable[[AudioBuffer], AudioBuffer], bool]:
    from vibewhl.fx.saturation import multiband_saturator as _multiband_saturator

    return (
        lambda b: _multiband_saturator(
            b,
            crossover_hz=p["crossover_hz"],
            style=p["style"],
            drive_db=float(p["drive_db"]),
            mix=float(p["mix"]),
            oversample=int(p["oversample"]),
            auto_gain=bool(p["auto_gain"]),
        ),
        False,
    )


def _make_shimmer_reverb_processor(p: dict[str, Any]) -> tuple[Callable[[AudioBuffer], AudioBuffer], bool]:
    from vibewhl.fx.reverb import shimmer_reverb as _shimmer_reverb

    return (
        lambda b: _shimmer_reverb(
            b,
            preset=str(p["preset"]),
            wet=float(p["wet"]),
            dry=float(p["dry"]),
            rt60_sec=float(p["rt60_sec"]),
            shift_semitones=float(p["shift_semitones"]),
            feedback=float(p["feedback"]),
            hp_hz=float(p["hp_hz"]),
            lp_hz=float(p["lp_hz"]),
        ),
        False,
    )


def _make_supermassive_reverb_processor(p: dict[str, Any]) -> tuple[Callable[[AudioBuffer], AudioBuffer], bool]:
    from vibewhl.fx.reverb import supermassive_reverb as _supermassive_reverb

    return (
        lambda b: _supermassive_reverb(
            b,
            preset=str(p["preset"]),
            wet=float(p["wet"]),
            dry=float(p["dry"]),
            rt60_sec=float(p["rt60_sec"]),
            shift_semitones=float(p["shift_semitones"]),
            feedback=float(p["feedback"]),
            hp_hz=float(p["hp_hz"]),
            lp_hz=float(p["lp_hz"]),
        ),
        False,
    )


def _make_sidechain_duck_processor(p: dict[str, Any]) -> tuple[Callable[[AudioBuffer], AudioBuffer], bool]:
    from vibewhl.fx.routing import sidechain_duck as _sidechain_duck

    def _run(buf: AudioBuffer) -> AudioBuffer:
        trig = p.get("trigger")
        if trig is None:
            return AudioBuffer(buf.data.copy())
        return _sidechain_duck(
            buf,
            trig,
            threshold_db=float(p["threshold_db"]),
            ratio=float(p["ratio"]),
            attack_ms=float(p["attack_ms"]),
            release_ms=float(p["release_ms"]),
        )

    return _run, False


def _make_parallel_saturate_processor(p: dict[str, Any]) -> tuple[Callable[[AudioBuffer], AudioBuffer], bool]:
    from vibewhl.fx.routing import parallel_saturate as _parallel_saturate

    return (
        lambda b: _parallel_saturate(b, drive_db=float(p["drive_db"]), mix=float(p["mix"])),
        False,
    )


def _make_dynamic_vocal_pocket_processor(p: dict[str, Any]) -> tuple[Callable[[AudioBuffer], AudioBuffer], bool]:
    from vibewhl.fx.routing import dynamic_vocal_pocket as _dynamic_vocal_pocket

    def _run(buf: AudioBuffer) -> AudioBuffer:
        vocal = p.get("vocal")
        if vocal is None:
            return AudioBuffer(buf.data.copy())
        return _dynamic_vocal_pocket(
            buf,
            vocal,
            threshold_db=float(p["threshold_db"]),
            ratio=float(p["ratio"]),
            attack_ms=float(p["attack_ms"]),
            release_ms=float(p["release_ms"]),
        )

    return _run, False


def _make_multiband_sidechain_duck_processor(
    p: dict[str, Any],
) -> tuple[Callable[[AudioBuffer], AudioBuffer], bool]:
    from vibewhl.fx.routing import multiband_sidechain_duck as _multiband_sidechain_duck

    def _run(buf: AudioBuffer) -> AudioBuffer:
        trig = p.get("trigger")
        if trig is None:
            return AudioBuffer(buf.data.copy())
        return _multiband_sidechain_duck(
            buf,
            trig,
            threshold_db=float(p["threshold_db"]),
            ratio=float(p["ratio"]),
            max_depth_db=float(p["max_depth_db"]),
            attack_ms=float(p["attack_ms"]),
            release_ms=float(p["release_ms"]),
            low_hz=p["low_hz"],
            high_hz=p["high_hz"],
            key_hp_hz=p["key_hp_hz"],
            key_lp_hz=p["key_lp_hz"],
        )

    return _run, False


def _make_master_bus_processor(p: dict[str, Any]) -> tuple[Callable[[AudioBuffer], AudioBuffer], bool]:
    from vibewhl.fx.master import master_bus as _master_bus

    return (
        lambda b: _master_bus(
            b,
            target_lufs=float(p["target_lufs"]),
            ceiling_dbtp=float(p["ceiling_dbtp"]),
            tolerance_lufs=float(p["tolerance_lufs"]),
            max_iters=int(p["max_iters"]),
            look=p["look"],
        ),
        False,
    )


def _make_ducked_dark_echo_processor(p: dict[str, Any]) -> tuple[Callable[[AudioBuffer], AudioBuffer], bool]:
    from vibewhl.fx.studio_chains import ducked_dark_echo as _ducked_dark_echo

    return (
        lambda b: _ducked_dark_echo(
            b,
            bpm=float(p["bpm"]),
            note=str(p["note"]),
            feedback=float(p["feedback"]),
            mix=float(p["mix"]),
            hp_hz=float(p["hp_hz"]),
            lp_hz=float(p["lp_hz"]),
            duck_amount=float(p["duck_amount"]),
            wet_only=bool(p["wet_only"]),
        ),
        False,
    )


def _make_de_harsh_eq_processor(p: dict[str, Any]) -> tuple[Callable[[AudioBuffer], AudioBuffer], bool]:
    from vibewhl.fx.studio_chains import de_harsh_eq as _de_harsh_eq

    return (
        lambda b: _de_harsh_eq(
            b,
            harsh_cut_db=float(p["harsh_cut_db"]),
            mud_cut_db=float(p["mud_cut_db"]),
            cymbal_tame_db=float(p["cymbal_tame_db"]),
        ),
        False,
    )


def _register_builtin_stages() -> None:
    _cutoff_aliases = {
        "cutoff": "cutoff_hz",
        "freq": "cutoff_hz",
        "frequency": "cutoff_hz",
        "cutoff_frequency_hz": "cutoff_hz",
    }
    _eq_aliases = {**_cutoff_aliases, "gain": "gain_db"}

    descriptors: list[FXStageDescriptor] = [
        FXStageDescriptor(
            name="highpass",
            factory=lambda p: (HighpassFilter(cutoff_frequency_hz=float(p["cutoff_hz"])), True),
            defaults={"cutoff_hz": 80.0},
            param_ranges={"cutoff_hz": (10.0, 20000.0)},
            param_aliases=_cutoff_aliases,
            category="filter",
            tags=("eq", "filter"),
            description="High-pass filter removing sub-bass rumble below cutoff_hz.",
        ),
        FXStageDescriptor(
            name="lowpass",
            factory=lambda p: (LowpassFilter(cutoff_frequency_hz=float(p["cutoff_hz"])), True),
            defaults={"cutoff_hz": 16000.0},
            param_ranges={"cutoff_hz": (20.0, 22000.0)},
            param_aliases=_cutoff_aliases,
            category="filter",
            tags=("eq", "filter"),
            description="Low-pass filter rolling off highs above cutoff_hz.",
        ),
        FXStageDescriptor(
            name="peak_eq",
            factory=lambda p: (
                PeakFilter(
                    cutoff_frequency_hz=float(p["cutoff_hz"]),
                    gain_db=float(p["gain_db"]),
                    q=float(p["q"]),
                ),
                True,
            ),
            defaults={"q": 1.0},
            param_ranges={"cutoff_hz": (20.0, 20000.0), "gain_db": (-24.0, 24.0), "q": (0.1, 20.0)},
            param_aliases=_eq_aliases,
            category="eq",
            tags=("eq",),
            description="Parametric peaking EQ bell filter.",
        ),
        FXStageDescriptor(
            name="low_shelf",
            factory=lambda p: (
                LowShelfFilter(
                    cutoff_frequency_hz=float(p["cutoff_hz"]),
                    gain_db=float(p["gain_db"]),
                    q=float(p["q"]),
                ),
                True,
            ),
            defaults={"q": 0.707},
            param_ranges={"cutoff_hz": (20.0, 20000.0), "gain_db": (-24.0, 24.0), "q": (0.1, 10.0)},
            param_aliases=_eq_aliases,
            category="eq",
            tags=("eq",),
            description="Low-shelving EQ filter.",
        ),
        FXStageDescriptor(
            name="high_shelf",
            factory=lambda p: (
                HighShelfFilter(
                    cutoff_frequency_hz=float(p["cutoff_hz"]),
                    gain_db=float(p["gain_db"]),
                    q=float(p["q"]),
                ),
                True,
            ),
            defaults={"q": 0.707},
            param_ranges={"cutoff_hz": (20.0, 20000.0), "gain_db": (-24.0, 24.0), "q": (0.1, 10.0)},
            param_aliases=_eq_aliases,
            category="eq",
            tags=("eq",),
            description="High-shelving EQ filter.",
        ),
        FXStageDescriptor(
            name="eq3",
            factory=_make_eq3_processor,
            defaults={
                "low_db": 0.0,
                "mid_db": 0.0,
                "high_db": 0.0,
                "low_hz": 250.0,
                "high_hz": 3500.0,
            },
            param_ranges={
                "low_db": (-24.0, 24.0),
                "mid_db": (-24.0, 24.0),
                "high_db": (-24.0, 24.0),
                "low_hz": (20.0, 2000.0),
                "high_hz": (1000.0, 16000.0),
            },
            param_aliases={"low": "low_db", "mid": "mid_db", "high": "high_db"},
            category="eq",
            tags=("eq",),
            description="3-band EQ with adjustable crossover points.",
        ),
        FXStageDescriptor(
            name="compressor",
            factory=lambda p: (
                Compressor(
                    threshold_db=float(p["threshold_db"]),
                    ratio=float(p["ratio"]),
                    attack_ms=float(p["attack_ms"]),
                    release_ms=float(p["release_ms"]),
                ),
                True,
            ),
            defaults={"threshold_db": -18.0, "ratio": 3.5, "attack_ms": 8.0, "release_ms": 90.0},
            param_ranges={
                "threshold_db": (-60.0, 0.0),
                "ratio": (1.0, 20.0),
                "attack_ms": (0.1, 200.0),
                "release_ms": (5.0, 2000.0),
            },
            param_aliases={
                "threshold": "threshold_db",
                "ratio": "ratio",
                "attack": "attack_ms",
                "release": "release_ms",
            },
            category="dynamics",
            tags=("dynamics", "compressor"),
            description="Dynamic range compressor.",
        ),
        FXStageDescriptor(
            name="chorus",
            factory=lambda p: (
                Chorus(rate_hz=float(p["rate_hz"]), depth=float(p["depth"]), mix=float(p["mix"])),
                True,
            ),
            defaults={"rate_hz": 1.0, "depth": 0.2, "mix": 0.2},
            param_ranges={"rate_hz": (0.05, 10.0), "depth": (0.0, 1.0), "mix": (0.0, 1.0)},
            category="modulation",
            tags=("modulation",),
            description="Stereo modulated chorus.",
            has_internal_mix=True,
        ),
        FXStageDescriptor(
            name="delay",
            factory=lambda p: (
                Delay(
                    delay_seconds=float(p["delay_seconds"]),
                    feedback=float(p["feedback"]),
                    mix=float(p["mix"]),
                ),
                True,
            ),
            defaults={"delay_seconds": 0.25, "feedback": 0.25, "mix": 0.15},
            param_ranges={"delay_seconds": (0.0, 10.0), "feedback": (0.0, 0.99), "mix": (0.0, 1.0)},
            param_aliases={"time": "delay_seconds", "delay": "delay_seconds", "wet": "mix"},
            category="delay",
            tags=("delay", "echo"),
            description="Stereo feedback delay.",
            has_internal_mix=True,
        ),
        FXStageDescriptor(
            name="reverb",
            factory=lambda p: (
                Reverb(
                    room_size=float(p["room_size"]),
                    damping=float(p["damping"]),
                    wet_level=float(p["wet_level"]),
                    dry_level=float(p["dry_level"]),
                    width=float(p["width"]),
                ),
                True,
            ),
            defaults={"room_size": 0.5, "damping": 0.5, "wet_level": 0.25, "dry_level": 0.85, "width": 1.0},
            param_ranges={
                "room_size": (0.0, 1.0),
                "damping": (0.0, 1.0),
                "wet_level": (0.0, 1.0),
                "dry_level": (0.0, 1.0),
                "width": (0.0, 1.0),
            },
            param_aliases={
                "wet": "wet_level",
                "dry": "dry_level",
                "room": "room_size",
                "size": "room_size",
                "damp": "damping",
                "width": "width",
            },
            category="reverb",
            tags=("reverb", "space"),
            description="Algorithmic Freeverb-style stereo reverb.",
        ),
        FXStageDescriptor(
            name="distortion",
            factory=lambda p: (Distortion(drive_db=float(p["drive_db"])), True),
            defaults={"drive_db": 12.0},
            param_ranges={"drive_db": (0.0, 60.0)},
            param_aliases={"drive": "drive_db", "gain": "drive_db"},
            category="distortion",
            tags=("distortion",),
            description="Hyperbolic tangent overdrive distortion.",
        ),
        FXStageDescriptor(
            name="gain",
            factory=lambda p: (Gain(gain_db=float(p["gain_db"])), True),
            defaults={"gain_db": 0.0},
            param_ranges={"gain_db": (-60.0, 36.0)},
            param_aliases={"gain": "gain_db"},
            category="utility",
            tags=("level",),
            description="Linear output gain trim in dB.",
        ),
        FXStageDescriptor(
            name="pitch_shift",
            factory=lambda p: (PitchShift(semitones=float(p["semitones"])), True),
            defaults={"semitones": 0.0},
            param_ranges={"semitones": (-24.0, 24.0)},
            param_aliases={"pitch": "semitones"},
            category="pitch",
            tags=("pitch",),
            description="Pitch shifter in semitones.",
        ),
        FXStageDescriptor(
            name="de_esser",
            factory=lambda p: (
                lambda b: _run_faust_de_esser(
                    b,
                    freq_hz=float(p["freq_hz"]),
                    threshold_db=float(p["threshold_db"]),
                    ratio=float(p["ratio"]),
                    attack_ms=float(p["attack_ms"]),
                    release_ms=float(p["release_ms"]),
                ),
                False,
            ),
            defaults={
                "freq_hz": 6500.0,
                "threshold_db": -24.0,
                "ratio": 6.0,
                "attack_ms": 2.0,
                "release_ms": 40.0,
            },
            param_ranges={
                "freq_hz": (2000.0, 12000.0),
                "threshold_db": (-60.0, 0.0),
                "ratio": (1.0, 20.0),
                "attack_ms": (0.5, 50.0),
                "release_ms": (5.0, 250.0),
            },
            param_aliases={"freq": "freq_hz", "threshold": "threshold_db"},
            category="dynamics",
            tags=("dynamics", "de-esser"),
            description="Split-band Faust de-esser attenuating sibilance while preserving low/mid body.",
        ),
        FXStageDescriptor(
            name="convolution_reverb",
            factory=lambda p: (
                lambda b: convolve_reverb(
                    b,
                    preset=str(p["preset"]),
                    wet=float(p["wet"]),
                    dry=float(p["dry"]),
                    rt60_sec=p["rt60_sec"],
                    pre_delay_ms=p["pre_delay_ms"],
                    hp_hz=float(p["hp_hz"]),
                    lp_hz=float(p["lp_hz"]),
                    ir_path=p["ir_path"],
                    ir_name=p["ir_name"],
                    true_stereo=bool(p["true_stereo"]),
                ),
                False,
            ),
            defaults={
                "preset": "concert_hall",
                "wet": 0.28,
                "dry": 1.0,
                "rt60_sec": None,
                "pre_delay_ms": None,
                "hp_hz": 250.0,
                "lp_hz": 7500.0,
                "ir_path": None,
                "ir_name": None,
                "true_stereo": True,
            },
            param_ranges={
                "wet": (0.0, 2.0),
                "dry": (0.0, 2.0),
                "rt60_sec": (0.1, 20.0),
                "pre_delay_ms": (0.0, 250.0),
                "hp_hz": (20.0, 20000.0),
                "lp_hz": (100.0, 22000.0),
            },
            param_aliases={
                "rt60": "rt60_sec",
                "pre_delay": "pre_delay_ms",
                "highpass": "hp_hz",
                "lowpass": "lp_hz",
                "ir": "ir_path",
            },
            category="reverb",
            tags=("reverb", "space", "convolution"),
            description="True stereo convolution reverb with Abbey Road wet-return filtering.",
        ),
        FXStageDescriptor(
            name="mono_below",
            factory=lambda p: (lambda b: mono_below_hz(b, cutoff_hz=float(p["cutoff_hz"])), False),
            defaults={"cutoff_hz": 120.0},
            param_ranges={"cutoff_hz": (20.0, 500.0)},
            param_aliases=_cutoff_aliases,
            category="stereo",
            tags=("mono", "bass"),
            description="Collapse low frequencies below cutoff_hz to mono for tight sub phase coherence.",
        ),
        FXStageDescriptor(
            name="stereo_width",
            factory=lambda p: (lambda b: b.apply_width(float(p["width"])), False),
            defaults={"width": 1.2},
            param_ranges={"width": (0.0, 2.5)},
            category="stereo",
            tags=("width",),
            description="Adjust Mid/Side stereo width (0.0=mono, 1.0=original, 1.5=wide).",
        ),
        FXStageDescriptor(
            name="saturate",
            factory=lambda p: (
                lambda b: analog_saturate(b, drive_db=float(p["drive_db"]), mix=float(p["mix"])),
                False,
            ),
            defaults={"drive_db": 6.0, "mix": 0.35},
            param_ranges={"drive_db": (0.0, 36.0), "mix": (0.0, 1.0)},
            param_aliases={"drive": "drive_db"},
            category="distortion",
            tags=("saturation",),
            description="Warm analog soft-clipping saturation with dry/wet blend.",
            has_internal_mix=True,
        ),
        FXStageDescriptor(
            name="ping_pong_delay",
            factory=lambda p: (
                lambda b: ping_pong_delay(
                    b,
                    delay_seconds=float(p["delay_seconds"]),
                    feedback=float(p["feedback"]),
                    mix=float(p["mix"]),
                    hp_hz=float(p["hp_hz"]),
                    lp_hz=float(p["lp_hz"]),
                ),
                False,
            ),
            defaults={
                "delay_seconds": 0.375,
                "feedback": 0.32,
                "mix": 0.22,
                "hp_hz": 300.0,
                "lp_hz": 5500.0,
            },
            param_ranges={
                "delay_seconds": (0.01, 4.0),
                "feedback": (0.0, 0.95),
                "mix": (0.0, 1.0),
                "hp_hz": (20.0, 10000.0),
                "lp_hz": (200.0, 22000.0),
            },
            param_aliases={"fb": "feedback", "time": "delay_seconds"},
            category="delay",
            tags=("delay", "echo"),
            description="Filtered stereo ping-pong delay.",
            has_internal_mix=True,
        ),
        FXStageDescriptor(
            name="tempo_delay",
            factory=_make_tempo_delay_processor,
            defaults={"note": "8n.", "bpm": 120.0, "feedback": 0.35, "ping_pong": True, "mix": 0.25},
            param_ranges={"bpm": (20.0, 300.0), "feedback": (0.0, 0.95), "mix": (0.0, 1.0)},
            param_aliases={"fb": "feedback"},
            category="delay",
            tags=("delay", "echo", "tempo-synced"),
            description="Tempo-synced delay using vibewhl note notation.",
            has_internal_mix=True,
        ),
        FXStageDescriptor(
            name="phaser",
            factory=lambda p: (
                Phaser(
                    rate_hz=float(p["rate_hz"]),
                    depth=float(p["depth"]),
                    feedback=float(p["feedback"]),
                    mix=float(p["mix"]),
                ),
                True,
            ),
            defaults={"rate_hz": 0.5, "depth": 0.6, "feedback": 0.35, "mix": 0.5},
            param_ranges={
                "rate_hz": (0.05, 10.0),
                "depth": (0.0, 1.0),
                "feedback": (-0.95, 0.95),
                "mix": (0.0, 1.0),
            },
            param_aliases={"rate": "rate_hz"},
            category="modulation",
            tags=("modulation",),
            description="Sweeping notch phaser.",
            has_internal_mix=True,
        ),
        FXStageDescriptor(
            name="bitcrusher",
            factory=lambda p: (
                lambda b: _ext_fx.bitcrusher(
                    b,
                    bits=float(p["bits"]),
                    sample_rate_div=max(1, round(float(p["sample_rate_div"]))),
                    mix=float(p["mix"]),
                ),
                False,
            ),
            defaults={"bits": 8.0, "sample_rate_div": 1, "mix": 0.5},
            param_ranges={"bits": (1.0, 24.0), "sample_rate_div": (1.0, 64.0), "mix": (0.0, 1.0)},
            param_aliases={"bit_depth": "bits", "sample_rate": "sample_rate_div"},
            category="distortion",
            tags=("lofi", "bitcrush"),
            description="Bit-depth and sample-rate crusher.",
            has_internal_mix=True,
        ),
        FXStageDescriptor(
            name="tremolo",
            factory=lambda p: (
                lambda b: _ext_fx.tremolo(
                    b,
                    rate_hz=float(p["rate_hz"]),
                    depth=float(p["depth"]),
                    stereo_phase_deg=float(p["stereo_phase_deg"]),
                ),
                False,
            ),
            defaults={"rate_hz": 4.0, "depth": 0.5, "stereo_phase_deg": 0.0},
            param_ranges={"rate_hz": (0.1, 30.0), "depth": (0.0, 1.0), "stereo_phase_deg": (0.0, 360.0)},
            param_aliases={"rate": "rate_hz"},
            category="modulation",
            tags=("modulation", "tremolo"),
            description="Amplitude tremolo.",
        ),
        FXStageDescriptor(
            name="flanger",
            factory=lambda p: (
                lambda b: _ext_fx.flanger(
                    b,
                    rate_hz=float(p["rate_hz"]),
                    depth_ms=float(p["depth_ms"]),
                    delay_ms=float(p["delay_ms"]),
                    feedback=float(p["feedback"]),
                    mix=float(p["mix"]),
                ),
                False,
            ),
            defaults={"rate_hz": 0.4, "depth_ms": 3.0, "delay_ms": 2.0, "feedback": 0.35, "mix": 0.5},
            param_ranges={
                "rate_hz": (0.05, 10.0),
                "depth_ms": (0.1, 15.0),
                "delay_ms": (0.1, 20.0),
                "feedback": (-0.95, 0.95),
                "mix": (0.0, 1.0),
            },
            param_aliases={"rate": "rate_hz"},
            category="modulation",
            tags=("modulation",),
            description="Stereo flanger.",
            has_internal_mix=True,
        ),
        FXStageDescriptor(
            name="lofi",
            factory=lambda p: (
                lambda b: _ext_fx.lofi(
                    b,
                    wow=float(p["wow"]),
                    tone=float(p["tone"]),
                    noise=float(p["noise"]),
                    mix=float(p["mix"]),
                    seed=int(p["seed"]),
                ),
                False,
            ),
            defaults={"wow": 0.35, "tone": 0.45, "noise": 0.15, "mix": 1.0, "seed": 0x5EED},
            param_ranges={"wow": (0.0, 1.0), "tone": (0.0, 1.0), "noise": (0.0, 1.0), "mix": (0.0, 1.0)},
            category="distortion",
            tags=("lofi",),
            description="Vintage tape wobble, band-limiting, and vinyl noise.",
            has_internal_mix=True,
        ),
        FXStageDescriptor(
            name="resonant_filter",
            factory=lambda p: (
                lambda b: _ext_fx.resonant_filter(
                    b,
                    mode=p["mode"],
                    cutoff_hz=float(p["cutoff_hz"]),
                    q=float(p["q"]),
                ),
                False,
            ),
            defaults={"mode": "lowpass", "cutoff_hz": 1200.0, "q": 1.5},
            param_ranges={"cutoff_hz": (20.0, 20000.0), "q": (0.2, 20.0)},
            param_aliases=_cutoff_aliases,
            category="filter",
            tags=("filter",),
            description="Resonant LP/HP/BP filter.",
        ),
        FXStageDescriptor(
            name="bass_booster",
            factory=lambda p: (
                lambda b: _ext_fx.bass_booster(
                    b,
                    freq_hz=float(p["freq_hz"]),
                    gain_db=float(p["gain_db"]),
                    ratio=float(p["ratio"]),
                ),
                False,
            ),
            defaults={"freq_hz": 100.0, "gain_db": 6.0, "ratio": 2.0},
            param_ranges={"freq_hz": (30.0, 300.0), "gain_db": (0.0, 18.0), "ratio": (1.0, 10.0)},
            param_aliases={"freq": "freq_hz", "gain": "gain_db"},
            category="eq",
            tags=("eq", "bass"),
            description="Low-band harmonic bass booster.",
        ),
        FXStageDescriptor(
            name="waveshaper",
            factory=lambda p: (
                lambda b: _ext_fx.waveshaper(
                    b, drive=float(p["drive"]), mode=p["mode"], mix=float(p["mix"])
                ),
                False,
            ),
            defaults={"drive": 0.5, "mode": "tanh", "mix": 1.0},
            param_ranges={"drive": (0.0, 10.0), "mix": (0.0, 1.0)},
            category="distortion",
            tags=("waveshaping",),
            description="Non-linear waveshaper distortion.",
            has_internal_mix=True,
        ),
        FXStageDescriptor(
            name="slew_distortion",
            factory=lambda p: (
                lambda b: _ext_fx.slew_distortion(
                    b,
                    max_slew=float(p["max_slew"]),
                    drive=float(p["drive"]),
                    mix=float(p["mix"]),
                ),
                False,
            ),
            defaults={"max_slew": 0.15, "drive": 1.5, "mix": 1.0},
            param_ranges={"max_slew": (0.005, 1.0), "drive": (0.1, 10.0), "mix": (0.0, 1.0)},
            category="distortion",
            tags=("slew",),
            description="Slew-rate limiter distortion.",
            has_internal_mix=True,
        ),
        FXStageDescriptor(
            name="lomm",
            factory=lambda p: (
                lambda b: _ext_fx.lomm(
                    b,
                    depth=float(p["depth"]),
                    low_hz=float(p["low_hz"]),
                    high_hz=float(p["high_hz"]),
                    up_ratio=float(p["up_ratio"]),
                    down_ratio=float(p["down_ratio"]),
                ),
                False,
            ),
            defaults={
                "depth": 0.5,
                "low_hz": 200.0,
                "high_hz": 2500.0,
                "up_ratio": 4.0,
                "down_ratio": 4.0,
            },
            param_ranges={
                "depth": (0.0, 1.0),
                "low_hz": (40.0, 1000.0),
                "high_hz": (800.0, 12000.0),
                "up_ratio": (1.0, 12.0),
                "down_ratio": (1.0, 12.0),
            },
            category="dynamics",
            tags=("loudness", "multiband"),
            description="3-band upward/downward multiband dynamics (OTT-style).",
        ),
        FXStageDescriptor(
            name="dispersion",
            factory=lambda p: (
                lambda b: _ext_fx.dispersion(
                    b,
                    freq_hz=float(p["freq_hz"]),
                    stages=max(1, round(float(p["stages"]))),
                    amount=float(p["amount"]),
                ),
                False,
            ),
            defaults={"freq_hz": 800.0, "stages": 8, "amount": 0.7},
            param_ranges={"freq_hz": (40.0, 12000.0), "stages": (1.0, 32.0), "amount": (0.0, 1.0)},
            category="filter",
            tags=("allpass",),
            description="Cascaded allpass phase disperser.",
        ),
        FXStageDescriptor(
            name="frequency_shifter",
            factory=lambda p: (
                lambda b: _ext_fx.frequency_shifter(
                    b, shift_hz=float(p["shift_hz"]), mix=float(p["mix"])
                ),
                False,
            ),
            defaults={"shift_hz": 5.0, "mix": 0.5},
            param_ranges={"shift_hz": (-2000.0, 2000.0), "mix": (0.0, 1.0)},
            category="pitch",
            tags=("pitch",),
            description="Single-sideband Hilbert frequency shifter.",
            has_internal_mix=True,
        ),
        FXStageDescriptor(
            name="stereo_matrix",
            factory=lambda p: (
                lambda b: _ext_fx.stereo_matrix(
                    b,
                    ll=float(p["ll"]),
                    lr=float(p["lr"]),
                    rl=float(p["rl"]),
                    rr=float(p["rr"]),
                ),
                False,
            ),
            defaults={"ll": 1.0, "lr": 0.0, "rl": 0.0, "rr": 1.0},
            param_ranges={"ll": (-2.0, 2.0), "lr": (-2.0, 2.0), "rl": (-2.0, 2.0), "rr": (-2.0, 2.0)},
            category="stereo",
            tags=("matrix",),
            description="2x2 stereo channel routing matrix.",
        ),
        FXStageDescriptor(
            name="multitap_echo",
            factory=lambda p: (
                lambda b: _ext_fx.multitap_echo(
                    b, taps_ms=p["taps_ms"], gains=p["gains"], mix=float(p["mix"])
                ),
                False,
            ),
            defaults={"taps_ms": (120.0, 240.0, 360.0), "gains": (0.5, 0.35, 0.2), "mix": 0.3},
            param_ranges={"mix": (0.0, 1.0)},
            category="delay",
            tags=("delay", "echo"),
            description="Multi-tap stereo delay.",
            has_internal_mix=True,
        ),
        FXStageDescriptor(
            name="auto_pan",
            factory=lambda p: (
                lambda b: _ext_fx.auto_pan(
                    b,
                    bpm=p["bpm"],
                    note=str(p["note"]),
                    rate_hz=p["rate_hz"],
                    depth=float(p["depth"]),
                    phase_deg=float(p["phase_deg"]),
                ),
                False,
            ),
            defaults={"bpm": None, "note": "2n", "rate_hz": None, "depth": 0.85, "phase_deg": 0.0},
            param_ranges={
                "bpm": (20.0, 300.0),
                "rate_hz": (0.05, 20.0),
                "depth": (0.0, 1.0),
                "phase_deg": (0.0, 360.0),
            },
            category="modulation",
            tags=("pan", "automation"),
            description="Tempo-synced stereo pendulum auto-panner.",
        ),
        FXStageDescriptor(
            name="tape_stop",
            factory=lambda p: (
                lambda b: _ext_fx.tape_stop(
                    b,
                    start_sec=p["start_sec"],
                    duration_sec=p["duration_sec"],
                    start_beat=p["start_beat"],
                    duration_beats=p["duration_beats"],
                    timeline=p["timeline"],
                    curve=float(p["curve"]),
                    mute_after=bool(p["mute_after"]),
                    silence_after_beats=float(p["silence_after_beats"]),
                    silence_after_sec=float(p["silence_after_sec"]),
                ),
                False,
            ),
            defaults={
                "start_sec": None,
                "duration_sec": None,
                "start_beat": None,
                "duration_beats": None,
                "timeline": None,
                "curve": 2.0,
                "mute_after": False,
                "silence_after_beats": 0.0,
                "silence_after_sec": 0.0,
            },
            param_ranges={"curve": (0.25, 8.0)},
            category="timing",
            tags=("tape", "pitch"),
            description="Vinyl brake / tape power-off pitch-down halt.",
        ),
        FXStageDescriptor(
            name="stutter_glitch",
            factory=lambda p: (
                lambda b: _ext_fx.stutter_glitch(
                    b,
                    start_beat=float(p["start_beat"]),
                    duration_beats=float(p["duration_beats"]),
                    timeline=p["timeline"],
                    slice_note=str(p["slice_note"]),
                    accelerate=bool(p["accelerate"]),
                    bits=float(p["bits"]),
                    sample_rate_div=max(1, round(float(p["sample_rate_div"]))),
                    mix=float(p["mix"]),
                ),
                False,
            ),
            defaults={
                "slice_note": "16n",
                "accelerate": False,
                "bits": 6.0,
                "sample_rate_div": 4,
                "mix": 1.0,
            },
            param_ranges={"bits": (1.0, 24.0), "sample_rate_div": (1.0, 64.0), "mix": (0.0, 1.0)},
            category="timing",
            tags=("glitch", "stutter"),
            description="Glitch / bitcrush stutter fill within a beat window.",
            has_internal_mix=True,
        ),
        FXStageDescriptor(
            name="trance_gate",
            factory=lambda p: (
                lambda b: _ext_fx.trance_gate(
                    b,
                    bpm=float(p["bpm"]),
                    note=str(p["note"]),
                    duty=float(p["duty"]),
                    depth=float(p["depth"]),
                    attack_ms=float(p["attack_ms"]),
                    release_ms=float(p["release_ms"]),
                    pattern=p["pattern"],
                ),
                False,
            ),
            defaults={
                "note": "16n",
                "duty": 0.55,
                "depth": 1.0,
                "attack_ms": 1.5,
                "release_ms": 3.5,
                "pattern": None,
            },
            param_ranges={
                "bpm": (20.0, 300.0),
                "duty": (0.05, 1.0),
                "depth": (0.0, 1.0),
                "attack_ms": (0.1, 50.0),
                "release_ms": (0.1, 100.0),
            },
            category="timing",
            tags=("gate", "tempo-synced"),
            description="Tempo-synced rhythmic gate/chopper.",
        ),
        FXStageDescriptor(
            name="automated_filter",
            factory=lambda p: (
                lambda b: _ext_fx.automated_filter(
                    b,
                    mode=p["mode"],
                    cutoff_lane=p["cutoff_lane"],
                    timeline=p["timeline"],
                    high_cutoff_lane=p["high_cutoff_lane"],
                    mix_lane=p["mix_lane"],
                    q=float(p["q"]),
                    order=int(p["order"]),
                    hop=int(p["hop"]),
                ),
                False,
            ),
            defaults={
                "mode": "highpass",
                "high_cutoff_lane": None,
                "mix_lane": None,
                "q": 1.6,
                "order": 2,
                "hop": 512,
            },
            param_ranges={"q": (0.2, 20.0), "order": (1.0, 8.0), "hop": (32.0, 4096.0)},
            category="filter",
            tags=("filter", "automation"),
            description="Click-free time-varying LP/HP/BP filter sweep driven by AutomationLane(s).",
        ),
        FXStageDescriptor(
            name="hard_cut",
            factory=lambda p: (
                lambda b: _ext_fx.hard_cut(
                    b,
                    cut_sec=p["cut_sec"],
                    cut_beat=p["cut_beat"],
                    timeline=p["timeline"],
                    fade_ms=float(p["fade_ms"]),
                ),
                False,
            ),
            defaults={"cut_sec": None, "cut_beat": None, "timeline": None, "fade_ms": 15.0},
            param_ranges={"fade_ms": (0.0, 500.0)},
            category="timing",
            tags=("gate", "silence"),
            description="Abruptly mute audio (including all reverb/delay tails) to exact digital silence.",
        ),
        FXStageDescriptor(
            name="windowed",
            factory=lambda p: (
                lambda b: _ext_fx.windowed_fx(
                    b,
                    start_beat=float(p["start_beat"]),
                    end_beat=float(p["end_beat"]),
                    timeline=p["timeline"],
                    fn=p["fn"],
                    fade_ms=float(p["fade_ms"]),
                ),
                False,
            ),
            defaults={"fade_ms": 10.0},
            param_ranges={"fade_ms": (0.0, 500.0)},
            category="utility",
            tags=("window", "timing"),
            description="Apply an FXChain or callable only within [start_beat, end_beat).",
        ),
        FXStageDescriptor(
            name="dynamic_eq",
            factory=lambda p: (
                lambda b: _ext_fx.dynamic_eq(
                    b,
                    freq_hz=float(p["freq_hz"]),
                    q=float(p["q"]),
                    threshold_db=float(p["threshold_db"]),
                    max_cut_db=float(p["max_cut_db"]),
                    ratio=float(p["ratio"]),
                    attack_ms=float(p["attack_ms"]),
                    release_ms=float(p["release_ms"]),
                    trigger=p["trigger"],
                ),
                False,
            ),
            defaults={
                "freq_hz": 3200.0,
                "q": 1.4,
                "threshold_db": -24.0,
                "max_cut_db": 5.0,
                "ratio": 3.0,
                "attack_ms": 8.0,
                "release_ms": 90.0,
                "trigger": None,
            },
            param_ranges={
                "freq_hz": (20.0, 20000.0),
                "q": (0.2, 16.0),
                "threshold_db": (-60.0, 0.0),
                "max_cut_db": (0.0, 24.0),
                "ratio": (1.0, 20.0),
                "attack_ms": (0.5, 200.0),
                "release_ms": (5.0, 2000.0),
            },
            param_aliases={
                "freq": "freq_hz",
                "cutoff": "freq_hz",
                "frequency": "freq_hz",
                "threshold": "threshold_db",
                "attack": "attack_ms",
                "release": "release_ms",
                "max_cut": "max_cut_db",
            },
            category="eq",
            tags=("eq", "dynamics"),
            description="Dynamic EQ attenuating a target band when energy exceeds threshold_db.",
            supports_sidechain_context=True,
            sidechain_param="trigger",
        ),
        FXStageDescriptor(
            name="transient_shaper",
            factory=_make_transient_shaper_processor,
            defaults={"attack": 0.35, "sustain": 0.0, "ceiling_db": None},
            param_ranges={"attack": (-1.0, 1.0), "sustain": (-1.0, 1.0), "ceiling_db": (-24.0, 0.0)},
            category="dynamics",
            tags=("transient", "attack", "sustain"),
            description="Level-independent differential-envelope transient shaper.",
        ),
        FXStageDescriptor(
            name="console_strip",
            factory=_make_console_strip_processor,
            defaults={
                "hpf_hz": 20.0,
                "lpf_hz": 20000.0,
                "low_db": 0.0,
                "low_mid_db": 0.0,
                "high_mid_db": 0.0,
                "high_db": 0.0,
                "low_hz": 80.0,
                "low_mid_hz": 250.0,
                "high_mid_hz": 2500.0,
                "high_hz": 10000.0,
                "low_mid_q": 0.9,
                "high_mid_q": 1.1,
                "threshold_db": -18.0,
                "ratio": 2.0,
                "attack_ms": 10.0,
                "release_ms": 100.0,
                "knee_db": 6.0,
                "makeup_db": 0.0,
                "warmth": 0.0,
                "mix": 1.0,
            },
            param_ranges={
                "hpf_hz": (20.0, 2000.0),
                "lpf_hz": (1000.0, 20000.0),
                "low_db": (-18.0, 18.0),
                "low_mid_db": (-18.0, 18.0),
                "high_mid_db": (-18.0, 18.0),
                "high_db": (-18.0, 18.0),
                "threshold_db": (-60.0, 0.0),
                "ratio": (1.0, 20.0),
                "attack_ms": (0.1, 200.0),
                "release_ms": (10.0, 2000.0),
                "knee_db": (0.0, 24.0),
                "makeup_db": (-12.0, 24.0),
                "warmth": (-1.0, 1.0),
                "mix": (0.0, 1.0),
            },
            param_aliases={"hpf": "hpf_hz", "lpf": "lpf_hz", "threshold": "threshold_db", "ratio": "ratio"},
            category="channel-strip",
            tags=("console", "eq", "compressor", "warmth"),
            description="Clean-room SSL/Harrison-style channel/bus strip.",
            has_internal_mix=True,
        ),
        FXStageDescriptor(
            name="optical_leveler",
            factory=_make_optical_leveler_processor,
            defaults={
                "threshold_db": -18.0,
                "ratio": 3.0,
                "attack_ms": 10.0,
                "release_ms": 120.0,
                "slow_release_ms": 1500.0,
                "makeup_db": 0.0,
                "mode": "compress",
                "mix": 1.0,
                "harmonics": 0.15,
            },
            param_ranges={
                "threshold_db": (-60.0, 0.0),
                "ratio": (1.0, 20.0),
                "attack_ms": (1.0, 100.0),
                "release_ms": (20.0, 1000.0),
                "slow_release_ms": (200.0, 5000.0),
                "makeup_db": (-12.0, 24.0),
                "mix": (0.0, 1.0),
                "harmonics": (0.0, 1.0),
            },
            param_aliases={"threshold": "threshold_db", "attack": "attack_ms", "release": "release_ms"},
            category="dynamics",
            tags=("compressor", "limiter", "optical", "program-dependent"),
            description="Program-dependent LA-2A-style optical leveler.",
            has_internal_mix=True,
        ),
        FXStageDescriptor(
            name="multiband_saturator",
            factory=_make_multiband_saturator_processor,
            defaults={
                "crossover_hz": (120.0, 800.0, 4000.0),
                "style": "tube",
                "drive_db": 6.0,
                "mix": 1.0,
                "oversample": 2,
                "auto_gain": True,
            },
            param_ranges={"drive_db": (0.0, 36.0), "mix": (0.0, 1.0), "oversample": (1.0, 4.0)},
            param_aliases={"drive": "drive_db", "mode": "style"},
            category="distortion",
            tags=("multiband", "saturation", "crossover", "oversampling"),
            description="4-band Linkwitz-Riley crossover saturator with soxr oversampling.",
            has_internal_mix=True,
        ),
        FXStageDescriptor(
            name="shimmer_reverb",
            factory=_make_shimmer_reverb_processor,
            defaults={
                "preset": "shimmer",
                "wet": 0.35,
                "dry": 1.0,
                "rt60_sec": 4.0,
                "shift_semitones": 12.0,
                "feedback": 0.55,
                "hp_hz": 180.0,
                "lp_hz": 8500.0,
            },
            param_ranges={
                "wet": (0.0, 2.0),
                "dry": (0.0, 2.0),
                "rt60_sec": (0.5, 20.0),
                "shift_semitones": (-24.0, 24.0),
                "feedback": (0.0, 0.95),
                "hp_hz": (20.0, 10000.0),
                "lp_hz": (200.0, 22000.0),
            },
            param_aliases={
                "wet": "wet",
                "dry": "dry",
                "rt60": "rt60_sec",
                "shift": "shift_semitones",
                "fb": "feedback",
            },
            category="reverb",
            tags=("reverb", "shimmer", "supermassive", "pitch-shifted"),
            description="Shimmer / supermassive lush pitch-shifted feedback reverb.",
        ),
        FXStageDescriptor(
            name="supermassive_reverb",
            factory=_make_supermassive_reverb_processor,
            defaults={
                "preset": "supermassive",
                "wet": 0.35,
                "dry": 1.0,
                "rt60_sec": 8.0,
                "shift_semitones": 12.0,
                "feedback": 0.55,
                "hp_hz": 180.0,
                "lp_hz": 8500.0,
            },
            param_ranges={
                "wet": (0.0, 2.0),
                "dry": (0.0, 2.0),
                "rt60_sec": (0.5, 30.0),
                "shift_semitones": (-24.0, 24.0),
                "feedback": (0.0, 0.95),
                "hp_hz": (20.0, 10000.0),
                "lp_hz": (200.0, 22000.0),
            },
            param_aliases={
                "wet": "wet",
                "dry": "dry",
                "rt60": "rt60_sec",
                "shift": "shift_semitones",
                "fb": "feedback",
            },
            category="reverb",
            tags=("reverb", "supermassive", "shimmer"),
            description="Supermassive wall-of-sound shimmer reverb.",
        ),
        FXStageDescriptor(
            name="future_bass_wobble",
            factory=lambda p: (
                lambda b: _ext_fx.future_bass_wobble(
                    b,
                    segments=p["segments"],
                    timeline=p["timeline"],
                    q=float(p["q"]),
                    hop=int(p["hop"]),
                ),
                False,
            ),
            defaults={"q": 1.1, "hop": 64},
            param_ranges={"q": (0.2, 20.0), "hop": (16.0, 1024.0)},
            category="filter",
            tags=("filter", "wobble", "lfo", "future-bass"),
            description="Tempo-synced future-bass LFO lowpass wobble filter.",
        ),
        FXStageDescriptor(
            name="sidechain_duck",
            factory=_make_sidechain_duck_processor,
            defaults={
                "trigger": None,
                "threshold_db": -24.0,
                "ratio": 6.0,
                "attack_ms": 5.0,
                "release_ms": 120.0,
            },
            param_ranges={
                "threshold_db": (-60.0, 0.0),
                "ratio": (1.0, 20.0),
                "attack_ms": (0.5, 200.0),
                "release_ms": (10.0, 1000.0),
            },
            param_aliases={"threshold": "threshold_db", "attack": "attack_ms", "release": "release_ms"},
            category="routing",
            tags=("routing", "sidechain", "ducking", "dynamics"),
            description="Duck audio using an explicit trigger or sidechain_trigger context.",
            supports_sidechain_context=True,
            sidechain_param="trigger",
        ),
        FXStageDescriptor(
            name="parallel_saturate",
            factory=_make_parallel_saturate_processor,
            defaults={"drive_db": 14.0, "mix": 0.25},
            param_ranges={"drive_db": (0.0, 60.0), "mix": (0.0, 1.0)},
            param_aliases={"drive": "drive_db"},
            category="routing",
            tags=("routing", "parallel", "saturation"),
            description="Blend unity-RMS soft-clipped parallel saturation back into the signal.",
            has_internal_mix=True,
        ),
        FXStageDescriptor(
            name="dynamic_vocal_pocket",
            factory=_make_dynamic_vocal_pocket_processor,
            defaults={
                "vocal": None,
                "threshold_db": -24.0,
                "ratio": 3.0,
                "attack_ms": 10.0,
                "release_ms": 140.0,
            },
            param_ranges={
                "threshold_db": (-60.0, 0.0),
                "ratio": (1.0, 20.0),
                "attack_ms": (0.5, 200.0),
                "release_ms": (10.0, 1000.0),
            },
            param_aliases={"threshold": "threshold_db", "attack": "attack_ms", "release": "release_ms"},
            category="routing",
            tags=("routing", "sidechain", "vocal", "ducking"),
            description="Gently duck an instrumental bus whenever a vocal key buffer is active.",
            supports_sidechain_context=True,
            sidechain_param="vocal",
        ),
        FXStageDescriptor(
            name="multiband_sidechain_duck",
            factory=_make_multiband_sidechain_duck_processor,
            defaults={
                "trigger": None,
                "threshold_db": -24.0,
                "ratio": 4.0,
                "max_depth_db": 9.0,
                "attack_ms": 3.0,
                "release_ms": 95.0,
                "low_hz": None,
                "high_hz": None,
                "key_hp_hz": None,
                "key_lp_hz": None,
            },
            param_ranges={
                "threshold_db": (-60.0, 0.0),
                "ratio": (1.0, 20.0),
                "max_depth_db": (0.0, 36.0),
                "attack_ms": (0.5, 200.0),
                "release_ms": (10.0, 1000.0),
                "low_hz": (20.0, 20000.0),
                "high_hz": (20.0, 20000.0),
                "key_hp_hz": (20.0, 20000.0),
                "key_lp_hz": (20.0, 20000.0),
            },
            param_aliases={"threshold": "threshold_db", "attack": "attack_ms", "release": "release_ms"},
            category="routing",
            tags=("routing", "sidechain", "multiband", "ducking"),
            description="Full-band or multiband envelope-follower sidechain ducker.",
            supports_sidechain_context=True,
            sidechain_param="trigger",
        ),
        FXStageDescriptor(
            name="master_bus",
            factory=_make_master_bus_processor,
            defaults={
                "target_lufs": -10.5,
                "ceiling_dbtp": -1.0,
                "tolerance_lufs": 0.15,
                "max_iters": 16,
                "look": None,
            },
            param_ranges={
                "target_lufs": (-24.0, -3.0),
                "ceiling_dbtp": (-6.0, 0.0),
                "tolerance_lufs": (0.05, 1.0),
                "max_iters": (1.0, 64.0),
            },
            category="mastering",
            tags=("mastering", "loudness", "limiter"),
            description="Iterative LUFS + 4x oversampled true-peak mastering bus.",
        ),
        FXStageDescriptor(
            name="ducked_dark_echo",
            factory=_make_ducked_dark_echo_processor,
            defaults={
                "bpm": 120.0,
                "note": "4n",
                "feedback": 0.35,
                "mix": 0.25,
                "hp_hz": 280.0,
                "lp_hz": 6000.0,
                "duck_amount": 0.40,
                "wet_only": False,
            },
            param_ranges={
                "bpm": (20.0, 300.0),
                "feedback": (0.0, 0.95),
                "mix": (0.0, 1.0),
                "hp_hz": (20.0, 10000.0),
                "lp_hz": (200.0, 22000.0),
                "duck_amount": (0.0, 0.85),
            },
            param_aliases={"fb": "feedback", "duck": "duck_amount"},
            category="delay",
            tags=("delay", "echo", "ducked", "tempo-synced"),
            description="Tempo-synced dark filtered ping-pong echo that ducks cleanly under the dry signal.",
            has_internal_mix=True,
        ),
        FXStageDescriptor(
            name="de_harsh_eq",
            factory=_make_de_harsh_eq_processor,
            defaults={"harsh_cut_db": -3.0, "mud_cut_db": -1.8, "cymbal_tame_db": -2.0},
            param_ranges={
                "harsh_cut_db": (-18.0, 6.0),
                "mud_cut_db": (-18.0, 6.0),
                "cymbal_tame_db": (-18.0, 6.0),
            },
            category="eq",
            tags=("eq", "anti-harshness", "de-harsh"),
            description="Studio anti-harshness EQ carving 300 Hz mud, 2.8 kHz fatigue, and 9.5 kHz fizz.",
        ),
        FXStageDescriptor(
            name="parallel",
            factory=lambda p: (
                ParallelFX(p.get("chains") or [], p.get("weights"), enabled=True, mix=1.0),
                False,
            ),
            defaults={"chains": (), "weights": None},
            category="routing",
            tags=("parallel", "split", "patcher"),
            description="Parallel multi-chain FX container with linear branch weights.",
        ),
    ]
    for desc in descriptors:
        register_fx_stage(desc)


_register_builtin_stages()
