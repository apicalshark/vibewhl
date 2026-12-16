"""Studio FX chains, sidechain routing, and mastering."""

from vibewhl.fx.chain import FXChain
from vibewhl.fx.effects import (
    auto_pan,
    automated_filter,
    dynamic_eq,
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
from vibewhl.fx.routing import dynamic_vocal_pocket, parallel_saturate, sidechain_duck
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
    "MasterLook",
    "auto_pan",
    "automated_filter",
    "de_harsh_eq",
    "ducked_dark_echo",
    "dynamic_eq",
    "dynamic_vocal_pocket",
    "get_channel_chain",
    "goal_knob",
    "hard_cut",
    "master_bus",
    "measure_true_peak_dbtp",
    "parallel_saturate",
    "sidechain_duck",
    "stutter_glitch",
    "tape_stop",
    "trance_gate",
    "transient_shaper",
    "windowed_fx",
]
