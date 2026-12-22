"""Studio FX chains, sidechain routing, and mastering."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from vibewhl.fx.chain import FXChain, FXStage, ParallelFX
    from vibewhl.fx.console import console_strip
    from vibewhl.fx.dynamics import optical_leveler
    from vibewhl.fx.effects import (
        auto_pan,
        automated_filter,
        dynamic_eq,
        future_bass_wobble,
        hard_cut,
        stutter_glitch,
        tape_stop,
        trance_gate,
        windowed_fx,
    )
    from vibewhl.fx.master import (
        MASTER_LOOKS,
        MasterLook,
        master_bus,
        measure_true_peak_dbtp,
    )
    from vibewhl.fx.reverb import (
        convolve_reverb,
        generate_ir,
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
        CHANNEL_CHAIN_PRESETS,
        de_harsh_eq,
        ducked_dark_echo,
        get_channel_chain,
        goal_knob,
        transient_shaper,
    )

_LAZY_IMPORTS: dict[str, str] = {
    "FXChain": "vibewhl.fx.chain",
    "FXStage": "vibewhl.fx.chain",
    "ParallelFX": "vibewhl.fx.chain",
    "console_strip": "vibewhl.fx.console",
    "optical_leveler": "vibewhl.fx.dynamics",
    "auto_pan": "vibewhl.fx.effects",
    "automated_filter": "vibewhl.fx.effects",
    "dynamic_eq": "vibewhl.fx.effects",
    "future_bass_wobble": "vibewhl.fx.effects",
    "hard_cut": "vibewhl.fx.effects",
    "stutter_glitch": "vibewhl.fx.effects",
    "tape_stop": "vibewhl.fx.effects",
    "trance_gate": "vibewhl.fx.effects",
    "windowed_fx": "vibewhl.fx.effects",
    "MASTER_LOOKS": "vibewhl.fx.master",
    "MasterLook": "vibewhl.fx.master",
    "master_bus": "vibewhl.fx.master",
    "measure_true_peak_dbtp": "vibewhl.fx.master",
    "convolve_reverb": "vibewhl.fx.reverb",
    "generate_ir": "vibewhl.fx.reverb",
    "shimmer_reverb": "vibewhl.fx.reverb",
    "supermassive_reverb": "vibewhl.fx.reverb",
    "dynamic_vocal_pocket": "vibewhl.fx.routing",
    "multiband_sidechain_duck": "vibewhl.fx.routing",
    "parallel_saturate": "vibewhl.fx.routing",
    "sidechain_duck": "vibewhl.fx.routing",
    "multiband_saturator": "vibewhl.fx.saturation",
    "CHANNEL_CHAIN_PRESETS": "vibewhl.fx.studio_chains",
    "de_harsh_eq": "vibewhl.fx.studio_chains",
    "ducked_dark_echo": "vibewhl.fx.studio_chains",
    "get_channel_chain": "vibewhl.fx.studio_chains",
    "goal_knob": "vibewhl.fx.studio_chains",
    "transient_shaper": "vibewhl.fx.studio_chains",
}


def __getattr__(name: str) -> Any:
    module_name = _LAZY_IMPORTS.get(name)
    if module_name is None:
        msg = f"module {__name__!r} has no attribute {name!r}"
        raise AttributeError(msg)
    module = import_module(module_name)
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))

__all__ = [
    "CHANNEL_CHAIN_PRESETS",
    "MASTER_LOOKS",
    "FXChain",
    "FXStage",
    "MasterLook",
    "ParallelFX",
    "auto_pan",
    "automated_filter",
    "console_strip",
    "convolve_reverb",
    "de_harsh_eq",
    "ducked_dark_echo",
    "dynamic_eq",
    "dynamic_vocal_pocket",
    "future_bass_wobble",
    "generate_ir",
    "get_channel_chain",
    "goal_knob",
    "hard_cut",
    "master_bus",
    "measure_true_peak_dbtp",
    "multiband_saturator",
    "multiband_sidechain_duck",
    "optical_leveler",
    "parallel_saturate",
    "shimmer_reverb",
    "sidechain_duck",
    "stutter_glitch",
    "supermassive_reverb",
    "tape_stop",
    "trance_gate",
    "transient_shaper",
    "windowed_fx",
]
