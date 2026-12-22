"""Studio FX chains, sidechain routing, and mastering."""

from vibewhl.fx.chain import (
    FX_STAGE_REGISTRY,
    FXChain,
    FXStage,
    FXStageDescriptor,
    ParallelFX,
    register_fx_stage,
)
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
    GOAL_KNOB_NAMES,
    de_harsh_eq,
    ducked_dark_echo,
    get_channel_chain,
    goal_knob,
    transient_shaper,
)

__all__ = [
    "CHANNEL_CHAIN_PRESETS",
    "FX_STAGE_REGISTRY",
    "GOAL_KNOB_NAMES",
    "MASTER_LOOKS",
    "FXChain",
    "FXStage",
    "FXStageDescriptor",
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
    "register_fx_stage",
    "shimmer_reverb",
    "sidechain_duck",
    "stutter_glitch",
    "supermassive_reverb",
    "tape_stop",
    "trance_gate",
    "transient_shaper",
    "windowed_fx",
]
