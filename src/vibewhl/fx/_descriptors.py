"""Declarative FX stage descriptors, registry, and dynamic method wrapping."""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Annotated, Any

import numpy as np

from vibewhl.core.catalog import Param

if TYPE_CHECKING:
    from vibewhl.fx.chain import FXChain

_CHAIN_CLS: type[Any] | None = None


def _get_fx_chain_cls() -> type[Any]:
    if _CHAIN_CLS is not None:
        return _CHAIN_CLS
    from vibewhl.fx.chain import FXChain

    return FXChain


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



class _ParallelDescriptor:
    """Allow both ``chain.parallel([...])`` and ``FXChain.parallel([...])``."""

    def __get__(self, obj: Any, owner: type[FXChain] | None = None) -> Callable[..., Any]:
        cls = owner or _get_fx_chain_cls()

        if obj is None:
            def class_parallel(
                chains: Sequence[Any] | None = None,
                weights: Sequence[float] | None = None,
                *,
                enabled: bool = True,
                mix: Annotated[float, Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet mix for parallel container")] = 1.0,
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



class _FrequencySplitDescriptor:
    """Allow both ``chain.frequency_split(...)`` and ``FXChain.frequency_split(...)``."""

    def __get__(self, obj: Any, owner: type[FXChain] | None = None) -> Callable[..., Any]:
        cls = owner or _get_fx_chain_cls()

        if obj is None:
            def class_frequency_split(
                crossovers: Sequence[float],
                chains: Sequence[Any] | None = None,
                *,
                weights: Sequence[float] | None = None,
                mutes: Sequence[bool] | None = None,
                solos: Sequence[bool] | None = None,
                linear_phase: bool = False,
                width_oct: float = 0.22,
                enabled: bool = True,
                mix: float = 1.0,
                stage_mix: float | None = None,
            ) -> FXChain:
                """Create a new FXChain containing a multiband frequency-split rack."""
                return cls()._add_frequency_split_stage(
                    crossovers,
                    chains,
                    weights=weights,
                    mutes=mutes,
                    solos=solos,
                    linear_phase=linear_phase,
                    width_oct=width_oct,
                    enabled=enabled,
                    mix=mix,
                    stage_mix=stage_mix,
                )

            return class_frequency_split

        def instance_frequency_split(
            crossovers: Sequence[float],
            chains: Sequence[Any] | None = None,
            *,
            weights: Sequence[float] | None = None,
            mutes: Sequence[bool] | None = None,
            solos: Sequence[bool] | None = None,
            linear_phase: bool = False,
            width_oct: float = 0.22,
            enabled: bool = True,
            mix: float = 1.0,
            stage_mix: float | None = None,
        ) -> FXChain:
            """Append a multiband frequency-split rack to this FXChain."""
            return obj._add_frequency_split_stage(
                crossovers,
                chains,
                weights=weights,
                mutes=mutes,
                solos=solos,
                linear_phase=linear_phase,
                width_oct=width_oct,
                enabled=enabled,
                mix=mix,
                stage_mix=stage_mix,
            )

        return instance_frequency_split

    def __set__(self, obj: Any, value: Any) -> None:  # pragma: no cover
        raise AttributeError("FXChain.frequency_split is read-only")


class _MidSideDescriptor:
    """Allow both ``chain.mid_side(...)`` and ``FXChain.mid_side(...)``."""

    def __get__(self, obj: Any, owner: type[FXChain] | None = None) -> Callable[..., Any]:
        cls = owner or _get_fx_chain_cls()

        if obj is None:
            def class_mid_side(
                mid_chain: Any = None,
                side_chain: Any = None,
                *,
                mid_gain_db: float = 0.0,
                side_gain_db: float = 0.0,
                enabled: bool = True,
                mix: float = 1.0,
                stage_mix: float | None = None,
            ) -> FXChain:
                """Create a new FXChain containing a Mid/Side stereo routing rack."""
                return cls()._add_mid_side_stage(
                    mid_chain,
                    side_chain,
                    mid_gain_db=mid_gain_db,
                    side_gain_db=side_gain_db,
                    enabled=enabled,
                    mix=mix,
                    stage_mix=stage_mix,
                )

            return class_mid_side

        def instance_mid_side(
            mid_chain: Any = None,
            side_chain: Any = None,
            *,
            mid_gain_db: float = 0.0,
            side_gain_db: float = 0.0,
            enabled: bool = True,
            mix: float = 1.0,
            stage_mix: float | None = None,
        ) -> FXChain:
            """Append a Mid/Side stereo routing rack to this FXChain."""
            return obj._add_mid_side_stage(
                mid_chain,
                side_chain,
                mid_gain_db=mid_gain_db,
                side_gain_db=side_gain_db,
                enabled=enabled,
                mix=mix,
                stage_mix=stage_mix,
            )

        return instance_mid_side

    def __set__(self, obj: Any, value: Any) -> None:  # pragma: no cover
        raise AttributeError("FXChain.mid_side is read-only")



# Keep original unwrapped stage methods for rebuilding parameterized stage processors.
_ORIGINAL_METHODS: dict[str, Callable[..., Any]] = {}


def _build_method_processor(method_name: str, params: dict[str, Any]) -> Any:
    fresh = _get_fx_chain_cls()()
    if method_name == "parallel":
        fresh._add_parallel_stage(
            params.get("chains"),
            params.get("weights"),
        )
        return fresh._stages[0].processor
    if method_name == "frequency_split":
        fresh._add_frequency_split_stage(
            params["crossovers"],
            params.get("chains"),
            weights=params.get("weights"),
            mutes=params.get("mutes"),
            solos=params.get("solos"),
            linear_phase=bool(params.get("linear_phase", False)),
            width_oct=float(params.get("width_oct", 0.22)),
        )
        return fresh._stages[0].processor
    if method_name == "mid_side":
        fresh._add_mid_side_stage(
            params.get("mid_chain"),
            params.get("side_chain"),
            mid_gain_db=float(params.get("mid_gain_db", 0.0)),
            side_gain_db=float(params.get("side_gain_db", 0.0)),
        )
        return fresh._stages[0].processor
    orig = _ORIGINAL_METHODS[method_name]
    orig(fresh, **params)
    if not fresh._stages:
        raise RuntimeError(f"FXChain.{method_name} did not create a stage")
    return fresh._stages[0].processor


_NON_STAGE_METHODS = {
    "add_plugin",
    "add_stage",
    "process",
    "get_stage",
    "set_stage",
    "set_enabled",
    "set_mix",
    "set_stage_param",
    "remove_stage",
    "replace_stage",
    "insert_stage",
    "move_stage",
    "clear_stages",
    "remove_modulation",
    "_coerce_stage",
    "reorder_stage",
    "bypass_stage",
    "set_stage_enabled",
    "set_stage_mix",
    "configure_stage",
    "modulate_param",
    "modulate",
    "add_param_modulation",
    "automate_param",
    "parallel",
    "add_parallel",
    "split_parallel",
    "stage_method_names",
    "_parallel",
    "_add_parallel_stage",
    "frequency_split",
    "_add_frequency_split_stage",
    "mid_side",
    "_add_mid_side_stage",
    "stages",
    "_resolve_stage_index",
    "_infer_name",
    "_process_stage",
    "_process_stage_modulated",
    "_compile_param_curves",
}


def _wrap_stage_methods(chain_cls: type[Any]) -> None:
    global _CHAIN_CLS
    _CHAIN_CLS = chain_cls
    seen: set[str] = set()
    for base in chain_cls.__mro__:
        if base is object:
            continue
        for name, attr in list(base.__dict__.items()):
            if name in seen:
                continue
            seen.add(name)
            if name.startswith("_") or name in _NON_STAGE_METHODS:
                continue
            if not inspect.isfunction(attr):
                continue
            _ORIGINAL_METHODS[name] = attr
            sig = inspect.signature(attr)
            has_internal_mix = "mix" in sig.parameters

            def make_wrapper(
                method_name: str,
                original: Callable[..., Any],
                signature: inspect.Signature,
                has_mix: bool,
            ):
                @functools.wraps(original)
                def wrapped(self: FXChain, *args: Any, **kwargs: Any) -> Any:
                    enabled = bool(kwargs.pop("enabled", True))
                    stage_mix = kwargs.pop("stage_mix", None)
                    if "mix" in kwargs and not has_mix and stage_mix is None:
                        stage_mix = kwargs.pop("mix")
                    try:
                        bound = signature.bind(self, *args, **kwargs)
                        bound.apply_defaults()
                        params = dict(bound.arguments)
                        params.pop("self", None)
                    except TypeError:
                        params = {}
                    before = len(self._stages)
                    result = original(self, *args, **kwargs)
                    for slot in self._stages[before:]:
                        if slot.method_name is None:
                            slot.method_name = method_name
                            slot.name = method_name
                            slot.params = dict(params)
                        if not enabled:
                            slot.enabled = False
                        if stage_mix is not None:
                            slot.mix = float(np.clip(float(stage_mix), 0.0, 1.0))
                    return result

                return wrapped

            setattr(chain_cls, name, make_wrapper(name, attr, sig, has_internal_mix))


# Read-only allowlist of public fluent FX stage method names safe for preset dispatch.


def _build_method_processor_and_flag(method_name: str, params: dict[str, Any]) -> tuple[Any, bool]:
    fresh = _get_fx_chain_cls()()
    if method_name == "parallel":
        fresh._add_parallel_stage(
            params.get("chains"),
            params.get("weights"),
        )
        slot = fresh._stages[0]
        return slot.processor, slot.is_plugin
    if method_name == "frequency_split":
        fresh._add_frequency_split_stage(
            params["crossovers"],
            params.get("chains"),
            weights=params.get("weights"),
            mutes=params.get("mutes"),
            solos=params.get("solos"),
            linear_phase=bool(params.get("linear_phase", False)),
            width_oct=float(params.get("width_oct", 0.22)),
        )
        slot = fresh._stages[0]
        return slot.processor, slot.is_plugin
    if method_name == "mid_side":
        fresh._add_mid_side_stage(
            params.get("mid_chain"),
            params.get("side_chain"),
            mid_gain_db=float(params.get("mid_gain_db", 0.0)),
            side_gain_db=float(params.get("side_gain_db", 0.0)),
        )
        slot = fresh._stages[0]
        return slot.processor, slot.is_plugin
    orig = _ORIGINAL_METHODS[method_name]
    orig(fresh, **params)
    if not fresh._stages:
        raise RuntimeError(f"FXChain.{method_name} did not create a stage")
    slot = fresh._stages[0]
    return slot.processor, slot.is_plugin


def _make_stage_factory(stage_name: str) -> Callable[[dict[str, Any]], tuple[Any, bool]]:
    def _factory(params: dict[str, Any]) -> tuple[Any, bool]:
        return _build_method_processor_and_flag(stage_name, params)

    return _factory


_BUILTIN_STAGE_SPECS: tuple[dict[str, Any], ...] = (
    {'name': 'highpass', 'defaults': {'cutoff_hz': 80.0}, 'param_ranges': {'cutoff_hz': (10.0, 20000.0)}, 'param_aliases': {'cutoff': 'cutoff_hz', 'freq': 'cutoff_hz', 'frequency': 'cutoff_hz', 'cutoff_frequency_hz': 'cutoff_hz'}, 'category': 'filter', 'tags': ('eq', 'filter'), 'description': 'High-pass filter removing sub-bass rumble below cutoff_hz.'},
    {'name': 'lowpass', 'defaults': {'cutoff_hz': 16000.0}, 'param_ranges': {'cutoff_hz': (20.0, 22000.0)}, 'param_aliases': {'cutoff': 'cutoff_hz', 'freq': 'cutoff_hz', 'frequency': 'cutoff_hz', 'cutoff_frequency_hz': 'cutoff_hz'}, 'category': 'filter', 'tags': ('eq', 'filter'), 'description': 'Low-pass filter rolling off highs above cutoff_hz.'},
    {'name': 'peak_eq', 'defaults': {'q': 1.0}, 'param_ranges': {'cutoff_hz': (20.0, 20000.0), 'gain_db': (-24.0, 24.0), 'q': (0.1, 20.0)}, 'param_aliases': {'cutoff': 'cutoff_hz', 'freq': 'cutoff_hz', 'frequency': 'cutoff_hz', 'cutoff_frequency_hz': 'cutoff_hz', 'gain': 'gain_db'}, 'category': 'eq', 'tags': ('eq',), 'description': 'Parametric peaking EQ bell filter.'},
    {'name': 'low_shelf', 'defaults': {'q': 0.707}, 'param_ranges': {'cutoff_hz': (20.0, 20000.0), 'gain_db': (-24.0, 24.0), 'q': (0.1, 10.0)}, 'param_aliases': {'cutoff': 'cutoff_hz', 'freq': 'cutoff_hz', 'frequency': 'cutoff_hz', 'cutoff_frequency_hz': 'cutoff_hz', 'gain': 'gain_db'}, 'category': 'eq', 'tags': ('eq',), 'description': 'Low-shelving EQ filter.'},
    {'name': 'high_shelf', 'defaults': {'q': 0.707}, 'param_ranges': {'cutoff_hz': (20.0, 20000.0), 'gain_db': (-24.0, 24.0), 'q': (0.1, 10.0)}, 'param_aliases': {'cutoff': 'cutoff_hz', 'freq': 'cutoff_hz', 'frequency': 'cutoff_hz', 'cutoff_frequency_hz': 'cutoff_hz', 'gain': 'gain_db'}, 'category': 'eq', 'tags': ('eq',), 'description': 'High-shelving EQ filter.'},
    {'name': 'eq3', 'defaults': {'low_db': 0.0, 'mid_db': 0.0, 'high_db': 0.0, 'low_hz': 250.0, 'high_hz': 3500.0}, 'param_ranges': {'low_db': (-24.0, 24.0), 'mid_db': (-24.0, 24.0), 'high_db': (-24.0, 24.0), 'low_hz': (20.0, 2000.0), 'high_hz': (1000.0, 16000.0)}, 'param_aliases': {'low': 'low_db', 'mid': 'mid_db', 'high': 'high_db'}, 'category': 'eq', 'tags': ('eq',), 'description': '3-band EQ with adjustable crossover points.'},
    {'name': 'compressor', 'defaults': {'threshold_db': -18.0, 'ratio': 3.5, 'attack_ms': 8.0, 'release_ms': 90.0}, 'param_ranges': {'threshold_db': (-60.0, 0.0), 'ratio': (1.0, 20.0), 'attack_ms': (0.1, 200.0), 'release_ms': (5.0, 2000.0)}, 'param_aliases': {'threshold': 'threshold_db', 'ratio': 'ratio', 'attack': 'attack_ms', 'release': 'release_ms'}, 'category': 'dynamics', 'tags': ('dynamics', 'compressor'), 'description': 'Dynamic range compressor.'},
    {'name': 'chorus', 'defaults': {'rate_hz': 1.0, 'depth': 0.2, 'mix': 0.2}, 'param_ranges': {'rate_hz': (0.05, 10.0), 'depth': (0.0, 1.0), 'mix': (0.0, 1.0)}, 'category': 'modulation', 'tags': ('modulation',), 'description': 'Stereo modulated chorus.', 'has_internal_mix': True},
    {'name': 'delay', 'defaults': {'delay_seconds': 0.25, 'feedback': 0.25, 'mix': 0.15}, 'param_ranges': {'delay_seconds': (0.0, 10.0), 'feedback': (0.0, 0.99), 'mix': (0.0, 1.0)}, 'param_aliases': {'time': 'delay_seconds', 'delay': 'delay_seconds', 'wet': 'mix'}, 'category': 'delay', 'tags': ('delay', 'echo'), 'description': 'Stereo feedback delay.', 'has_internal_mix': True},
    {'name': 'reverb', 'defaults': {'room_size': 0.5, 'damping': 0.5, 'wet_level': 0.25, 'dry_level': 0.85, 'width': 1.0}, 'param_ranges': {'room_size': (0.0, 1.0), 'damping': (0.0, 1.0), 'wet_level': (0.0, 1.0), 'dry_level': (0.0, 1.0), 'width': (0.0, 1.0)}, 'param_aliases': {'wet': 'wet_level', 'dry': 'dry_level', 'room': 'room_size', 'size': 'room_size', 'damp': 'damping', 'width': 'width'}, 'category': 'reverb', 'tags': ('reverb', 'space'), 'description': 'Algorithmic Freeverb-style stereo reverb.'},
    {'name': 'distortion', 'defaults': {'drive_db': 12.0}, 'param_ranges': {'drive_db': (0.0, 60.0)}, 'param_aliases': {'drive': 'drive_db', 'gain': 'drive_db'}, 'category': 'distortion', 'tags': ('distortion',), 'description': 'Hyperbolic tangent overdrive distortion.'},
    {'name': 'gain', 'defaults': {'gain_db': 0.0}, 'param_ranges': {'gain_db': (-60.0, 36.0)}, 'param_aliases': {'gain': 'gain_db'}, 'category': 'utility', 'tags': ('level',), 'description': 'Linear output gain trim in dB.'},
    {'name': 'pitch_shift', 'defaults': {'semitones': 0.0}, 'param_ranges': {'semitones': (-24.0, 24.0)}, 'param_aliases': {'pitch': 'semitones'}, 'category': 'pitch', 'tags': ('pitch',), 'description': 'Pitch shifter in semitones.'},
    {'name': 'de_esser', 'defaults': {'freq_hz': 6500.0, 'threshold_db': -24.0, 'ratio': 6.0, 'attack_ms': 2.0, 'release_ms': 40.0}, 'param_ranges': {'freq_hz': (2000.0, 12000.0), 'threshold_db': (-60.0, 0.0), 'ratio': (1.0, 20.0), 'attack_ms': (0.5, 50.0), 'release_ms': (5.0, 250.0)}, 'param_aliases': {'freq': 'freq_hz', 'threshold': 'threshold_db'}, 'category': 'dynamics', 'tags': ('dynamics', 'de-esser'), 'description': 'Split-band Faust de-esser attenuating sibilance while preserving low/mid body.'},
    {'name': 'convolution_reverb', 'defaults': {'preset': 'concert_hall', 'wet': 0.28, 'dry': 1.0, 'rt60_sec': None, 'pre_delay_ms': None, 'hp_hz': 250.0, 'lp_hz': 7500.0, 'ir_path': None, 'ir_name': None, 'true_stereo': True}, 'param_ranges': {'wet': (0.0, 2.0), 'dry': (0.0, 2.0), 'rt60_sec': (0.1, 20.0), 'pre_delay_ms': (0.0, 250.0), 'hp_hz': (20.0, 20000.0), 'lp_hz': (100.0, 22000.0)}, 'param_aliases': {'rt60': 'rt60_sec', 'pre_delay': 'pre_delay_ms', 'highpass': 'hp_hz', 'lowpass': 'lp_hz', 'ir': 'ir_path'}, 'category': 'reverb', 'tags': ('reverb', 'space', 'convolution'), 'description': 'True stereo convolution reverb with Abbey Road wet-return filtering.'},
    {'name': 'mono_below', 'defaults': {'cutoff_hz': 120.0}, 'param_ranges': {'cutoff_hz': (20.0, 500.0)}, 'param_aliases': {'cutoff': 'cutoff_hz', 'freq': 'cutoff_hz', 'frequency': 'cutoff_hz', 'cutoff_frequency_hz': 'cutoff_hz'}, 'category': 'stereo', 'tags': ('mono', 'bass'), 'description': 'Collapse low frequencies below cutoff_hz to mono for tight sub phase coherence.'},
    {'name': 'stereo_width', 'defaults': {'width': 1.2}, 'param_ranges': {'width': (0.0, 2.5)}, 'category': 'stereo', 'tags': ('width',), 'description': 'Adjust Mid/Side stereo width (0.0=mono, 1.0=original, 1.5=wide).'},
    {'name': 'saturate', 'defaults': {'drive_db': 6.0, 'mix': 0.35}, 'param_ranges': {'drive_db': (0.0, 36.0), 'mix': (0.0, 1.0)}, 'param_aliases': {'drive': 'drive_db'}, 'category': 'distortion', 'tags': ('saturation',), 'description': 'Warm analog soft-clipping saturation with dry/wet blend.', 'has_internal_mix': True},
    {'name': 'ping_pong_delay', 'defaults': {'delay_seconds': 0.375, 'feedback': 0.32, 'mix': 0.22, 'hp_hz': 300.0, 'lp_hz': 5500.0}, 'param_ranges': {'delay_seconds': (0.01, 4.0), 'feedback': (0.0, 0.95), 'mix': (0.0, 1.0), 'hp_hz': (20.0, 10000.0), 'lp_hz': (200.0, 22000.0)}, 'param_aliases': {'fb': 'feedback', 'time': 'delay_seconds'}, 'category': 'delay', 'tags': ('delay', 'echo'), 'description': 'Filtered stereo ping-pong delay.', 'has_internal_mix': True},
    {'name': 'tempo_delay', 'defaults': {'note': '8n.', 'bpm': 120.0, 'feedback': 0.35, 'ping_pong': True, 'mix': 0.25}, 'param_ranges': {'bpm': (20.0, 300.0), 'feedback': (0.0, 0.95), 'mix': (0.0, 1.0)}, 'param_aliases': {'fb': 'feedback'}, 'category': 'delay', 'tags': ('delay', 'echo', 'tempo-synced'), 'description': 'Tempo-synced delay using vibewhl note notation.', 'has_internal_mix': True},
    {'name': 'phaser', 'defaults': {'rate_hz': 0.5, 'depth': 0.6, 'feedback': 0.35, 'mix': 0.5}, 'param_ranges': {'rate_hz': (0.05, 10.0), 'depth': (0.0, 1.0), 'feedback': (-0.95, 0.95), 'mix': (0.0, 1.0)}, 'param_aliases': {'rate': 'rate_hz'}, 'category': 'modulation', 'tags': ('modulation',), 'description': 'Sweeping notch phaser.', 'has_internal_mix': True},
    {'name': 'bitcrusher', 'defaults': {'bits': 8.0, 'sample_rate_div': 1, 'mix': 0.5}, 'param_ranges': {'bits': (1.0, 24.0), 'sample_rate_div': (1.0, 64.0), 'mix': (0.0, 1.0)}, 'param_aliases': {'bit_depth': 'bits', 'sample_rate': 'sample_rate_div'}, 'category': 'distortion', 'tags': ('lofi', 'bitcrush'), 'description': 'Bit-depth and sample-rate crusher.', 'has_internal_mix': True},
    {'name': 'tremolo', 'defaults': {'rate_hz': 4.0, 'depth': 0.5, 'stereo_phase_deg': 0.0}, 'param_ranges': {'rate_hz': (0.1, 30.0), 'depth': (0.0, 1.0), 'stereo_phase_deg': (0.0, 360.0)}, 'param_aliases': {'rate': 'rate_hz'}, 'category': 'modulation', 'tags': ('modulation', 'tremolo'), 'description': 'Amplitude tremolo.'},
    {'name': 'flanger', 'defaults': {'rate_hz': 0.4, 'depth_ms': 3.0, 'delay_ms': 2.0, 'feedback': 0.35, 'mix': 0.5}, 'param_ranges': {'rate_hz': (0.05, 10.0), 'depth_ms': (0.1, 15.0), 'delay_ms': (0.1, 20.0), 'feedback': (-0.95, 0.95), 'mix': (0.0, 1.0)}, 'param_aliases': {'rate': 'rate_hz'}, 'category': 'modulation', 'tags': ('modulation',), 'description': 'Stereo flanger.', 'has_internal_mix': True},
    {'name': 'lofi', 'defaults': {'wow': 0.35, 'tone': 0.45, 'noise': 0.15, 'mix': 1.0, 'seed': 24301}, 'param_ranges': {'wow': (0.0, 1.0), 'tone': (0.0, 1.0), 'noise': (0.0, 1.0), 'mix': (0.0, 1.0)}, 'category': 'distortion', 'tags': ('lofi',), 'description': 'Vintage tape wobble, band-limiting, and vinyl noise.', 'has_internal_mix': True},
    {'name': 'resonant_filter', 'defaults': {'mode': 'lowpass', 'cutoff_hz': 1200.0, 'q': 1.5}, 'param_ranges': {'cutoff_hz': (20.0, 20000.0), 'q': (0.2, 20.0)}, 'param_aliases': {'cutoff': 'cutoff_hz', 'freq': 'cutoff_hz', 'frequency': 'cutoff_hz', 'cutoff_frequency_hz': 'cutoff_hz'}, 'category': 'filter', 'tags': ('filter',), 'description': 'Resonant LP/HP/BP filter.'},
    {'name': 'bass_booster', 'defaults': {'freq_hz': 100.0, 'gain_db': 6.0, 'ratio': 2.0}, 'param_ranges': {'freq_hz': (30.0, 300.0), 'gain_db': (0.0, 18.0), 'ratio': (1.0, 10.0)}, 'param_aliases': {'freq': 'freq_hz', 'gain': 'gain_db'}, 'category': 'eq', 'tags': ('eq', 'bass'), 'description': 'Low-band harmonic bass booster.'},
    {'name': 'waveshaper', 'defaults': {'drive': 0.5, 'mode': 'tanh', 'mix': 1.0}, 'param_ranges': {'drive': (0.0, 10.0), 'mix': (0.0, 1.0)}, 'category': 'distortion', 'tags': ('waveshaping',), 'description': 'Non-linear waveshaper distortion.', 'has_internal_mix': True},
    {'name': 'slew_distortion', 'defaults': {'max_slew': 0.15, 'drive': 1.5, 'mix': 1.0}, 'param_ranges': {'max_slew': (0.005, 1.0), 'drive': (0.1, 10.0), 'mix': (0.0, 1.0)}, 'category': 'distortion', 'tags': ('slew',), 'description': 'Slew-rate limiter distortion.', 'has_internal_mix': True},
    {'name': 'lomm', 'defaults': {'depth': 0.5, 'low_hz': 200.0, 'high_hz': 2500.0, 'up_ratio': 4.0, 'down_ratio': 4.0}, 'param_ranges': {'depth': (0.0, 1.0), 'low_hz': (40.0, 1000.0), 'high_hz': (800.0, 12000.0), 'up_ratio': (1.0, 12.0), 'down_ratio': (1.0, 12.0)}, 'category': 'dynamics', 'tags': ('loudness', 'multiband'), 'description': '3-band upward/downward multiband dynamics (OTT-style).'},
    {'name': 'dispersion', 'defaults': {'freq_hz': 800.0, 'stages': 8, 'amount': 0.7}, 'param_ranges': {'freq_hz': (40.0, 12000.0), 'stages': (1.0, 32.0), 'amount': (0.0, 1.0)}, 'category': 'filter', 'tags': ('allpass',), 'description': 'Cascaded allpass phase disperser.'},
    {'name': 'frequency_shifter', 'defaults': {'shift_hz': 5.0, 'mix': 0.5}, 'param_ranges': {'shift_hz': (-2000.0, 2000.0), 'mix': (0.0, 1.0)}, 'category': 'pitch', 'tags': ('pitch',), 'description': 'Single-sideband Hilbert frequency shifter.', 'has_internal_mix': True},
    {'name': 'stereo_matrix', 'defaults': {'ll': 1.0, 'lr': 0.0, 'rl': 0.0, 'rr': 1.0}, 'param_ranges': {'ll': (-2.0, 2.0), 'lr': (-2.0, 2.0), 'rl': (-2.0, 2.0), 'rr': (-2.0, 2.0)}, 'category': 'stereo', 'tags': ('matrix',), 'description': '2x2 stereo channel routing matrix.'},
    {'name': 'multitap_echo', 'defaults': {'taps_ms': (120.0, 240.0, 360.0), 'gains': (0.5, 0.35, 0.2), 'mix': 0.3}, 'param_ranges': {'mix': (0.0, 1.0)}, 'category': 'delay', 'tags': ('delay', 'echo'), 'description': 'Multi-tap stereo delay.', 'has_internal_mix': True},
    {'name': 'auto_pan', 'defaults': {'bpm': None, 'note': '2n', 'rate_hz': None, 'depth': 0.85, 'phase_deg': 0.0}, 'param_ranges': {'bpm': (20.0, 300.0), 'rate_hz': (0.05, 20.0), 'depth': (0.0, 1.0), 'phase_deg': (0.0, 360.0)}, 'category': 'modulation', 'tags': ('pan', 'automation'), 'description': 'Tempo-synced stereo pendulum auto-panner.'},
    {'name': 'tape_stop', 'defaults': {'start_sec': None, 'duration_sec': None, 'start_beat': None, 'duration_beats': None, 'timeline': None, 'curve': 2.0, 'mute_after': False, 'silence_after_beats': 0.0, 'silence_after_sec': 0.0}, 'param_ranges': {'curve': (0.25, 8.0)}, 'category': 'timing', 'tags': ('tape', 'pitch'), 'description': 'Vinyl brake / tape power-off pitch-down halt.'},
    {'name': 'stutter_glitch', 'defaults': {'slice_note': '16n', 'accelerate': False, 'bits': 6.0, 'sample_rate_div': 4, 'mix': 1.0}, 'param_ranges': {'bits': (1.0, 24.0), 'sample_rate_div': (1.0, 64.0), 'mix': (0.0, 1.0)}, 'category': 'timing', 'tags': ('glitch', 'stutter'), 'description': 'Glitch / bitcrush stutter fill within a beat window.', 'has_internal_mix': True},
    {'name': 'trance_gate', 'defaults': {'note': '16n', 'duty': 0.55, 'depth': 1.0, 'attack_ms': 1.5, 'release_ms': 3.5, 'pattern': None}, 'param_ranges': {'bpm': (20.0, 300.0), 'duty': (0.05, 1.0), 'depth': (0.0, 1.0), 'attack_ms': (0.1, 50.0), 'release_ms': (0.1, 100.0)}, 'category': 'timing', 'tags': ('gate', 'tempo-synced'), 'description': 'Tempo-synced rhythmic gate/chopper.'},
    {'name': 'automated_filter', 'defaults': {'mode': 'highpass', 'high_cutoff_lane': None, 'mix_lane': None, 'q': 1.6, 'order': 2, 'hop': 512}, 'param_ranges': {'q': (0.2, 20.0), 'order': (1.0, 8.0), 'hop': (32.0, 4096.0)}, 'category': 'filter', 'tags': ('filter', 'automation'), 'description': 'Click-free time-varying LP/HP/BP filter sweep driven by AutomationLane(s).'},
    {'name': 'hard_cut', 'defaults': {'cut_sec': None, 'cut_beat': None, 'timeline': None, 'fade_ms': 15.0}, 'param_ranges': {'fade_ms': (0.0, 500.0)}, 'category': 'timing', 'tags': ('gate', 'silence'), 'description': 'Abruptly mute audio (including all reverb/delay tails) to exact digital silence.'},
    {'name': 'windowed', 'defaults': {'fade_ms': 10.0}, 'param_ranges': {'fade_ms': (0.0, 500.0)}, 'category': 'utility', 'tags': ('window', 'timing'), 'description': 'Apply an FXChain or callable only within [start_beat, end_beat).'},
    {'name': 'dynamic_eq', 'defaults': {'freq_hz': 3200.0, 'q': 1.4, 'threshold_db': -24.0, 'max_cut_db': 5.0, 'ratio': 3.0, 'attack_ms': 8.0, 'release_ms': 90.0, 'trigger': None}, 'param_ranges': {'freq_hz': (20.0, 20000.0), 'q': (0.2, 16.0), 'threshold_db': (-60.0, 0.0), 'max_cut_db': (0.0, 24.0), 'ratio': (1.0, 20.0), 'attack_ms': (0.5, 200.0), 'release_ms': (5.0, 2000.0)}, 'param_aliases': {'freq': 'freq_hz', 'cutoff': 'freq_hz', 'frequency': 'freq_hz', 'threshold': 'threshold_db', 'attack': 'attack_ms', 'release': 'release_ms', 'max_cut': 'max_cut_db'}, 'category': 'eq', 'tags': ('eq', 'dynamics'), 'description': 'Dynamic EQ attenuating a target band when energy exceeds threshold_db.', 'supports_sidechain_context': True, 'sidechain_param': 'trigger'},
    {'name': 'transient_shaper', 'defaults': {'attack': 0.35, 'sustain': 0.0, 'ceiling_db': None}, 'param_ranges': {'attack': (-1.0, 1.0), 'sustain': (-1.0, 1.0), 'ceiling_db': (-24.0, 0.0)}, 'category': 'dynamics', 'tags': ('transient', 'attack', 'sustain'), 'description': 'Level-independent differential-envelope transient shaper.'},
    {'name': 'console_strip', 'defaults': {'hpf_hz': 20.0, 'lpf_hz': 20000.0, 'low_db': 0.0, 'low_mid_db': 0.0, 'high_mid_db': 0.0, 'high_db': 0.0, 'low_hz': 80.0, 'low_mid_hz': 250.0, 'high_mid_hz': 2500.0, 'high_hz': 10000.0, 'low_mid_q': 0.9, 'high_mid_q': 1.1, 'threshold_db': -18.0, 'ratio': 2.0, 'attack_ms': 10.0, 'release_ms': 100.0, 'knee_db': 6.0, 'makeup_db': 0.0, 'warmth': 0.0, 'mix': 1.0}, 'param_ranges': {'hpf_hz': (20.0, 2000.0), 'lpf_hz': (1000.0, 20000.0), 'low_db': (-18.0, 18.0), 'low_mid_db': (-18.0, 18.0), 'high_mid_db': (-18.0, 18.0), 'high_db': (-18.0, 18.0), 'threshold_db': (-60.0, 0.0), 'ratio': (1.0, 20.0), 'attack_ms': (0.1, 200.0), 'release_ms': (10.0, 2000.0), 'knee_db': (0.0, 24.0), 'makeup_db': (-12.0, 24.0), 'warmth': (-1.0, 1.0), 'mix': (0.0, 1.0)}, 'param_aliases': {'hpf': 'hpf_hz', 'lpf': 'lpf_hz', 'threshold': 'threshold_db', 'ratio': 'ratio'}, 'category': 'channel-strip', 'tags': ('console', 'eq', 'compressor', 'warmth'), 'description': 'Clean-room SSL/Harrison-style channel/bus strip.', 'has_internal_mix': True},
    {'name': 'optical_leveler', 'defaults': {'threshold_db': -18.0, 'ratio': 3.0, 'attack_ms': 10.0, 'release_ms': 120.0, 'slow_release_ms': 1500.0, 'makeup_db': 0.0, 'mode': 'compress', 'mix': 1.0, 'harmonics': 0.15}, 'param_ranges': {'threshold_db': (-60.0, 0.0), 'ratio': (1.0, 20.0), 'attack_ms': (1.0, 100.0), 'release_ms': (20.0, 1000.0), 'slow_release_ms': (200.0, 5000.0), 'makeup_db': (-12.0, 24.0), 'mix': (0.0, 1.0), 'harmonics': (0.0, 1.0)}, 'param_aliases': {'threshold': 'threshold_db', 'attack': 'attack_ms', 'release': 'release_ms'}, 'category': 'dynamics', 'tags': ('compressor', 'limiter', 'optical', 'program-dependent'), 'description': 'Program-dependent LA-2A-style optical leveler.', 'has_internal_mix': True},
    {'name': 'multiband_saturator', 'defaults': {'crossover_hz': (120.0, 800.0, 4000.0), 'style': 'tube', 'drive_db': 6.0, 'mix': 1.0, 'oversample': 2, 'auto_gain': True}, 'param_ranges': {'drive_db': (0.0, 36.0), 'mix': (0.0, 1.0), 'oversample': (1.0, 4.0)}, 'param_aliases': {'drive': 'drive_db', 'mode': 'style'}, 'category': 'distortion', 'tags': ('multiband', 'saturation', 'crossover', 'oversampling'), 'description': '4-band Linkwitz-Riley crossover saturator with soxr oversampling.', 'has_internal_mix': True},
    {'name': 'shimmer_reverb', 'defaults': {'preset': 'shimmer', 'wet': 0.35, 'dry': 1.0, 'rt60_sec': 4.0, 'shift_semitones': 12.0, 'feedback': 0.55, 'hp_hz': 180.0, 'lp_hz': 8500.0}, 'param_ranges': {'wet': (0.0, 2.0), 'dry': (0.0, 2.0), 'rt60_sec': (0.5, 20.0), 'shift_semitones': (-24.0, 24.0), 'feedback': (0.0, 0.95), 'hp_hz': (20.0, 10000.0), 'lp_hz': (200.0, 22000.0)}, 'param_aliases': {'wet': 'wet', 'dry': 'dry', 'rt60': 'rt60_sec', 'shift': 'shift_semitones', 'fb': 'feedback'}, 'category': 'reverb', 'tags': ('reverb', 'shimmer', 'supermassive', 'pitch-shifted'), 'description': 'Shimmer / supermassive lush pitch-shifted feedback reverb.'},
    {'name': 'supermassive_reverb', 'defaults': {'preset': 'supermassive', 'wet': 0.35, 'dry': 1.0, 'rt60_sec': 8.0, 'shift_semitones': 12.0, 'feedback': 0.55, 'hp_hz': 180.0, 'lp_hz': 8500.0}, 'param_ranges': {'wet': (0.0, 2.0), 'dry': (0.0, 2.0), 'rt60_sec': (0.5, 30.0), 'shift_semitones': (-24.0, 24.0), 'feedback': (0.0, 0.95), 'hp_hz': (20.0, 10000.0), 'lp_hz': (200.0, 22000.0)}, 'param_aliases': {'wet': 'wet', 'dry': 'dry', 'rt60': 'rt60_sec', 'shift': 'shift_semitones', 'fb': 'feedback'}, 'category': 'reverb', 'tags': ('reverb', 'supermassive', 'shimmer'), 'description': 'Supermassive wall-of-sound shimmer reverb.'},
    {'name': 'future_bass_wobble', 'defaults': {'q': 1.1, 'hop': 64}, 'param_ranges': {'q': (0.2, 20.0), 'hop': (16.0, 1024.0)}, 'category': 'filter', 'tags': ('filter', 'wobble', 'lfo', 'future-bass'), 'description': 'Tempo-synced future-bass LFO lowpass wobble filter.'},
    {'name': 'sidechain_duck', 'defaults': {'trigger': None, 'threshold_db': -24.0, 'ratio': 6.0, 'attack_ms': 5.0, 'release_ms': 120.0}, 'param_ranges': {'threshold_db': (-60.0, 0.0), 'ratio': (1.0, 20.0), 'attack_ms': (0.5, 200.0), 'release_ms': (10.0, 1000.0)}, 'param_aliases': {'threshold': 'threshold_db', 'attack': 'attack_ms', 'release': 'release_ms'}, 'category': 'routing', 'tags': ('routing', 'sidechain', 'ducking', 'dynamics'), 'description': 'Duck audio using an explicit trigger or sidechain_trigger context.', 'supports_sidechain_context': True, 'sidechain_param': 'trigger'},
    {'name': 'parallel_saturate', 'defaults': {'drive_db': 14.0, 'mix': 0.25}, 'param_ranges': {'drive_db': (0.0, 60.0), 'mix': (0.0, 1.0)}, 'param_aliases': {'drive': 'drive_db'}, 'category': 'routing', 'tags': ('routing', 'parallel', 'saturation'), 'description': 'Blend unity-RMS soft-clipped parallel saturation back into the signal.', 'has_internal_mix': True},
    {'name': 'dynamic_vocal_pocket', 'defaults': {'vocal': None, 'threshold_db': -24.0, 'ratio': 3.0, 'attack_ms': 10.0, 'release_ms': 140.0}, 'param_ranges': {'threshold_db': (-60.0, 0.0), 'ratio': (1.0, 20.0), 'attack_ms': (0.5, 200.0), 'release_ms': (10.0, 1000.0)}, 'param_aliases': {'threshold': 'threshold_db', 'attack': 'attack_ms', 'release': 'release_ms'}, 'category': 'routing', 'tags': ('routing', 'sidechain', 'vocal', 'ducking'), 'description': 'Gently duck an instrumental bus whenever a vocal key buffer is active.', 'supports_sidechain_context': True, 'sidechain_param': 'vocal'},
    {'name': 'multiband_sidechain_duck', 'defaults': {'trigger': None, 'threshold_db': -24.0, 'ratio': 4.0, 'max_depth_db': 9.0, 'attack_ms': 3.0, 'release_ms': 95.0, 'low_hz': None, 'high_hz': None, 'key_hp_hz': None, 'key_lp_hz': None}, 'param_ranges': {'threshold_db': (-60.0, 0.0), 'ratio': (1.0, 20.0), 'max_depth_db': (0.0, 36.0), 'attack_ms': (0.5, 200.0), 'release_ms': (10.0, 1000.0), 'low_hz': (20.0, 20000.0), 'high_hz': (20.0, 20000.0), 'key_hp_hz': (20.0, 20000.0), 'key_lp_hz': (20.0, 20000.0)}, 'param_aliases': {'threshold': 'threshold_db', 'attack': 'attack_ms', 'release': 'release_ms'}, 'category': 'routing', 'tags': ('routing', 'sidechain', 'multiband', 'ducking'), 'description': 'Full-band or multiband envelope-follower sidechain ducker.', 'supports_sidechain_context': True, 'sidechain_param': 'trigger'},
    {'name': 'master_bus', 'defaults': {'target_lufs': -10.5, 'ceiling_dbtp': -1.0, 'tolerance_lufs': 0.15, 'max_iters': 16, 'look': None}, 'param_ranges': {'target_lufs': (-24.0, -3.0), 'ceiling_dbtp': (-6.0, 0.0), 'tolerance_lufs': (0.05, 1.0), 'max_iters': (1.0, 64.0)}, 'category': 'mastering', 'tags': ('mastering', 'loudness', 'limiter'), 'description': 'Iterative LUFS + 4x oversampled true-peak mastering bus.'},
    {'name': 'ducked_dark_echo', 'defaults': {'bpm': 120.0, 'note': '4n', 'feedback': 0.35, 'mix': 0.25, 'hp_hz': 280.0, 'lp_hz': 6000.0, 'duck_amount': 0.4, 'wet_only': False}, 'param_ranges': {'bpm': (20.0, 300.0), 'feedback': (0.0, 0.95), 'mix': (0.0, 1.0), 'hp_hz': (20.0, 10000.0), 'lp_hz': (200.0, 22000.0), 'duck_amount': (0.0, 0.85)}, 'param_aliases': {'fb': 'feedback', 'duck': 'duck_amount'}, 'category': 'delay', 'tags': ('delay', 'echo', 'ducked', 'tempo-synced'), 'description': 'Tempo-synced dark filtered ping-pong echo that ducks cleanly under the dry signal.', 'has_internal_mix': True},
    {'name': 'de_harsh_eq', 'defaults': {'harsh_cut_db': -3.0, 'mud_cut_db': -1.8, 'cymbal_tame_db': -2.0}, 'param_ranges': {'harsh_cut_db': (-18.0, 6.0), 'mud_cut_db': (-18.0, 6.0), 'cymbal_tame_db': (-18.0, 6.0)}, 'category': 'eq', 'tags': ('eq', 'anti-harshness', 'de-harsh'), 'description': 'Studio anti-harshness EQ carving 300 Hz mud, 2.8 kHz fatigue, and 9.5 kHz fizz.'},
    {'name': 'parallel', 'defaults': {'chains': (), 'weights': None}, 'category': 'routing', 'tags': ('parallel', 'split', 'patcher'), 'description': 'Parallel multi-chain FX container with linear branch weights.'},
    {'name': 'frequency_split', 'defaults': {'crossovers_hz': (200.0, 4000.0), 'bands': (), 'phase': 'minimum', 'taps': 1025}, 'category': 'routing', 'tags': ('multiband', 'crossover', 'split', 'lr4', 'linear-phase'), 'description': 'Multiband frequency-split FX rack with LR4 or linear-phase crossovers.'},
    {'name': 'mid_side', 'defaults': {'mid': None, 'side': None}, 'category': 'routing', 'tags': ('mid-side', 'stereo', 'split'), 'description': 'Mid/Side stereo matrix FX rack with independent mid and side chains.'},
)


def _register_builtin_stages() -> None:
    from vibewhl.fx._stage import _PARAM_ALIASES

    for spec in _BUILTIN_STAGE_SPECS:
        name = str(spec["name"])
        register_fx_stage(
            FXStageDescriptor(
                name=name,
                factory=_make_stage_factory(name),
                defaults=dict(spec.get("defaults", {})),
                param_ranges=dict(spec.get("param_ranges", {})),
                param_aliases=dict(spec.get("param_aliases", {})),
                category=str(spec.get("category", "utility")),
                tags=tuple(spec.get("tags", ())),
                description=str(spec.get("description", "")),
                presets=tuple(spec.get("presets", ())),
                has_internal_mix=bool(spec.get("has_internal_mix", False)),
                supports_sidechain_context=bool(spec.get("supports_sidechain_context", False)),
                sidechain_param=spec.get("sidechain_param"),
            )
        )
    # Auto-register any additional FXChain stage methods (e.g. amp/cab, vocal DSP,
    # tape_warmth, multiband_imager, etc.) so FX_STAGE_REGISTRY is 100% complete.
    for name in sorted(_ORIGINAL_METHODS):
        if name in FX_STAGE_REGISTRY:
            continue
        orig = _ORIGINAL_METHODS[name]
        sig = inspect.signature(orig)
        defaults: dict[str, Any] = {}
        has_mix = False
        for pname, param in sig.parameters.items():
            if pname == "self":
                continue
            if pname == "mix":
                has_mix = True
            if param.default is not inspect.Parameter.empty:
                defaults[pname] = param.default
        doc_lines = (inspect.getdoc(orig) or "").splitlines()
        desc_text = doc_lines[0].strip() if doc_lines else f"FXChain.{name} stage."
        aliases = dict(_PARAM_ALIASES.get(name, {}))
        register_fx_stage(
            FXStageDescriptor(
                name=name,
                factory=_make_stage_factory(name),
                defaults=defaults,
                param_aliases=aliases,
                category="utility",
                tags=(name,),
                description=desc_text,
                has_internal_mix=has_mix,
            )
        )


