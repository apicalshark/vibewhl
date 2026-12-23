"""Studio FX chains, sidechain routing, and mastering."""

from __future__ import annotations

import importlib
import warnings
from typing import TYPE_CHECKING, Any

from vibewhl.fx._descriptors import (
    register_fx_chain_factory as _register_fx_chain_factory,
)
from vibewhl.fx._master_dsp import register_master_bus as _register_master_bus


def _lazy_master_bus(*args: Any, **kwargs: Any) -> Any:
    from vibewhl.fx.master import master_bus

    return master_bus(*args, **kwargs)


def _lazy_fx_chain_cls() -> Any:
    from vibewhl.fx.chain import FXChain

    return FXChain


_register_master_bus(_lazy_master_bus)
_register_fx_chain_factory(_lazy_fx_chain_cls)

if TYPE_CHECKING:
    from vibewhl.fx.amp_cab import (
        AMP_MODELS,
        CABINET_PRESETS,
        cabinet_ir,
        generate_cabinet_ir,
        guitar_amp,
    )
    from vibewhl.fx.chain import (
        ALLOWED_PRESET_STAGES,
        FX_STAGE_REGISTRY,
        SUPPORTED_FX_STAGES,
        FXChain,
        FXStage,
        FXStageDescriptor,
        ParallelFX,
        register_fx_stage,
    )
    from vibewhl.fx.console import console_strip
    from vibewhl.fx.dynamics import optical_leveler
    from vibewhl.fx.effects import (
        MultibandBand,
        auto_pan,
        automated_filter,
        dynamic_eq,
        future_bass_wobble,
        hard_cut,
        multiband_compressor,
        rotary_speaker,
        soft_clipper,
        stutter_glitch,
        tape_delay,
        tape_stop,
        trance_gate,
        vibrato,
        windowed_fx,
    )
    from vibewhl.fx.linear_eq import linear_phase_eq, match_eq
    from vibewhl.fx.master import (
        DELIVERY_PRESETS,
        MASTER_LOOKS,
        DeliveryPreset,
        MasterLook,
        MasterPipeline,
        build_master_chain,
        build_master_look_chain,
        master_bus,
        measure_true_peak_dbtp,
        resolve_delivery_preset,
    )
    from vibewhl.fx.modular import (
        FrequencySplitFX,
        MidSideFX,
        haas_delay,
        mid_side_eq,
        multiband_imager,
        track_utility,
    )
    from vibewhl.fx.oversample import oversampled_process
    from vibewhl.fx.restoration import (
        de_click,
        de_hum,
        de_plosive,
        de_reverb,
        spectral_denoise,
    )
    from vibewhl.fx.reverb import (
        analog_saturate,
        convolve_reverb,
        generate_ir,
        mono_below_hz,
        ping_pong_delay,
        shimmer_reverb,
        supermassive_reverb,
    )
    from vibewhl.fx.routing import (
        dynamic_vocal_pocket,
        multiband_sidechain_duck,
        parallel_saturate,
        sidechain_duck,
    )
    from vibewhl.fx.saturation import multiband_saturator
    from vibewhl.fx.studio_chains import (
        GOAL_KNOB_NAMES,
        TRACK_CHAIN_PRESETS,
        de_harsh_eq,
        ducked_dark_echo,
        get_track_chain,
        goal_knob,
        transient_shaper,
    )
    from vibewhl.fx.vocal_dsp import (
        formant_shift,
        pitch_correct,
        vocoder,
    )

_LAZY_IMPORTS: dict[str, str] = {
    "AMP_MODELS": "vibewhl.fx.amp_cab",
    "CABINET_PRESETS": "vibewhl.fx.amp_cab",
    "cabinet_ir": "vibewhl.fx.amp_cab",
    "generate_cabinet_ir": "vibewhl.fx.amp_cab",
    "guitar_amp": "vibewhl.fx.amp_cab",
    "ALLOWED_PRESET_STAGES": "vibewhl.fx.chain",
    "FX_STAGE_REGISTRY": "vibewhl.fx.chain",
    "SUPPORTED_FX_STAGES": "vibewhl.fx.chain",
    "FXStageDescriptor": "vibewhl.fx.chain",
    "GOAL_KNOB_NAMES": "vibewhl.fx.studio_chains",
    "register_fx_stage": "vibewhl.fx.chain",
    "FXChain": "vibewhl.fx.chain",
    "FXStage": "vibewhl.fx.chain",
    "ParallelFX": "vibewhl.fx.chain",
    "console_strip": "vibewhl.fx.console",
    "optical_leveler": "vibewhl.fx.dynamics",
    "MultibandBand": "vibewhl.fx.effects",
    "auto_pan": "vibewhl.fx.effects",
    "automated_filter": "vibewhl.fx.effects",
    "dynamic_eq": "vibewhl.fx.effects",
    "future_bass_wobble": "vibewhl.fx.effects",
    "hard_cut": "vibewhl.fx.effects",
    "multiband_compressor": "vibewhl.fx.effects",
    "rotary_speaker": "vibewhl.fx.effects",
    "soft_clipper": "vibewhl.fx.effects",
    "stutter_glitch": "vibewhl.fx.effects",
    "tape_delay": "vibewhl.fx.effects",
    "tape_stop": "vibewhl.fx.effects",
    "trance_gate": "vibewhl.fx.effects",
    "vibrato": "vibewhl.fx.effects",
    "windowed_fx": "vibewhl.fx.effects",
    "DELIVERY_PRESETS": "vibewhl.fx.master",
    "DeliveryPreset": "vibewhl.fx.master",
    "MASTER_LOOKS": "vibewhl.fx.master",
    "MasterLook": "vibewhl.fx.master",
    "MasterPipeline": "vibewhl.fx.master",
    "build_master_chain": "vibewhl.fx.master",
    "build_master_look_chain": "vibewhl.fx.master",
    "resolve_delivery_preset": "vibewhl.fx.master",
    "master_bus": "vibewhl.fx.master",
    "measure_true_peak_dbtp": "vibewhl.fx.master",
    "oversampled_process": "vibewhl.fx.oversample",
    "FrequencySplitFX": "vibewhl.fx.modular",
    "MidSideFX": "vibewhl.fx.modular",
    "haas_delay": "vibewhl.fx.modular",
    "mid_side_eq": "vibewhl.fx.modular",
    "multiband_imager": "vibewhl.fx.modular",
    "track_utility": "vibewhl.fx.modular",
    "de_click": "vibewhl.fx.restoration",
    "linear_phase_eq": "vibewhl.fx.linear_eq",
    "match_eq": "vibewhl.fx.linear_eq",
    "de_hum": "vibewhl.fx.restoration",
    "de_plosive": "vibewhl.fx.restoration",
    "de_reverb": "vibewhl.fx.restoration",
    "spectral_denoise": "vibewhl.fx.restoration",
    "analog_saturate": "vibewhl.fx.reverb",
    "convolve_reverb": "vibewhl.fx.reverb",
    "generate_ir": "vibewhl.fx.reverb",
    "mono_below_hz": "vibewhl.fx.reverb",
    "ping_pong_delay": "vibewhl.fx.reverb",
    "shimmer_reverb": "vibewhl.fx.reverb",
    "supermassive_reverb": "vibewhl.fx.reverb",
    "dynamic_vocal_pocket": "vibewhl.fx.routing",
    "multiband_sidechain_duck": "vibewhl.fx.routing",
    "parallel_saturate": "vibewhl.fx.routing",
    "sidechain_duck": "vibewhl.fx.routing",
    "multiband_saturator": "vibewhl.fx.saturation",
    "TRACK_CHAIN_PRESETS": "vibewhl.fx.studio_chains",
    "de_harsh_eq": "vibewhl.fx.studio_chains",
    "ducked_dark_echo": "vibewhl.fx.studio_chains",
    "get_track_chain": "vibewhl.fx.studio_chains",
    "goal_knob": "vibewhl.fx.studio_chains",
    "transient_shaper": "vibewhl.fx.studio_chains",
    "formant_shift": "vibewhl.fx.vocal_dsp",
    "pitch_correct": "vibewhl.fx.vocal_dsp",
    "vocoder": "vibewhl.fx.vocal_dsp",
}

__all__ = [
    "ALLOWED_PRESET_STAGES",
    "AMP_MODELS",
    "CABINET_PRESETS",
    "DELIVERY_PRESETS",
    "FX_STAGE_REGISTRY",
    "GOAL_KNOB_NAMES",
    "MASTER_LOOKS",
    "SUPPORTED_FX_STAGES",
    "TRACK_CHAIN_PRESETS",
    "DeliveryPreset",
    "FXChain",
    "FXStage",
    "FXStageDescriptor",
    "FrequencySplitFX",
    "MasterLook",
    "MasterPipeline",
    "MidSideFX",
    "MultibandBand",
    "ParallelFX",
    "analog_saturate",
    "auto_pan",
    "automated_filter",
    "build_master_chain",
    "build_master_look_chain",
    "cabinet_ir",
    "console_strip",
    "convolve_reverb",
    "de_click",
    "de_harsh_eq",
    "de_hum",
    "de_plosive",
    "de_reverb",
    "ducked_dark_echo",
    "dynamic_eq",
    "dynamic_vocal_pocket",
    "formant_shift",
    "future_bass_wobble",
    "generate_cabinet_ir",
    "generate_ir",
    "get_track_chain",
    "goal_knob",
    "guitar_amp",
    "haas_delay",
    "hard_cut",
    "linear_phase_eq",
    "master_bus",
    "match_eq",
    "measure_true_peak_dbtp",
    "mid_side_eq",
    "mono_below_hz",
    "multiband_compressor",
    "multiband_imager",
    "multiband_saturator",
    "multiband_sidechain_duck",
    "optical_leveler",
    "oversampled_process",
    "parallel_saturate",
    "ping_pong_delay",
    "pitch_correct",
    "register_fx_stage",
    "resolve_delivery_preset",
    "rotary_speaker",
    "shimmer_reverb",
    "sidechain_duck",
    "soft_clipper",
    "spectral_denoise",
    "stutter_glitch",
    "supermassive_reverb",
    "tape_delay",
    "tape_stop",
    "track_utility",
    "trance_gate",
    "transient_shaper",
    "vibrato",
    "vocoder",
    "windowed_fx",
]


_DEPRECATED_ALIASES: dict[str, str] = {
    "CHANNEL_CHAIN_PRESETS": "vibewhl.fx.studio_chains",
    "channel_utility": "vibewhl.fx.modular",
    "get_channel_chain": "vibewhl.fx.studio_chains",
}

_DEPRECATED_EXPORTS: dict[str, str] = {
    "MidiFXChain": "vibewhl.core",
    "MidiFXStage": "vibewhl.core",
}


def __getattr__(name: str) -> Any:
    module_name = _LAZY_IMPORTS.get(name)
    if module_name is not None:
        module = importlib.import_module(module_name)
        value = getattr(module, name)
        globals()[name] = value
        return value
    alias_module = _DEPRECATED_ALIASES.get(name)
    if alias_module is not None:
        module = importlib.import_module(alias_module)
        return getattr(module, name)
    target_module = _DEPRECATED_EXPORTS.get(name)
    if target_module is not None:
        warnings.warn(
            f"Importing {name!r} from 'vibewhl.fx' is deprecated and will be "
            f"removed in v0.4.0; import it from {target_module!r} instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        module = importlib.import_module(target_module)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
