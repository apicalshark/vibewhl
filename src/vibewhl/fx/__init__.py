"""Studio FX chains, sidechain routing, and mastering."""

from vibewhl.fx.chain import FXChain, FXStage, ParallelFX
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
    soft_clipper,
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

__all__ = [
    "CHANNEL_CHAIN_PRESETS",
    "MASTER_LOOKS",
    "FXChain",
    "FXStage",
    "MasterLook",
    "MultibandBand",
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
    "multiband_compressor",
    "multiband_saturator",
    "multiband_sidechain_duck",
    "optical_leveler",
    "parallel_saturate",
    "shimmer_reverb",
    "sidechain_duck",
    "soft_clipper",
    "stutter_glitch",
    "supermassive_reverb",
    "tape_stop",
    "trance_gate",
    "transient_shaper",
    "windowed_fx",
]
