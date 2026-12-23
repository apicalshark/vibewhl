"""Studio FX chains, sidechain routing, and mastering."""

from vibewhl.core.midi_fx import MidiFXChain, MidiFXStage
from vibewhl.fx.chain import ALLOWED_PRESET_STAGES, FXChain, FXStage, ParallelFX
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
    CHANNEL_CHAIN_PRESETS,
    de_harsh_eq,
    ducked_dark_echo,
    get_channel_chain,
    goal_knob,
    transient_shaper,
)

__all__ = [
    "ALLOWED_PRESET_STAGES",
    "CHANNEL_CHAIN_PRESETS",
    "MASTER_LOOKS",
    "FXChain",
    "FXStage",
    "MasterLook",
    "MidiFXChain",
    "MidiFXStage",
    "MultibandBand",
    "ParallelFX",
    "analog_saturate",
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
    "mono_below_hz",
    "multiband_compressor",
    "multiband_saturator",
    "multiband_sidechain_duck",
    "optical_leveler",
    "parallel_saturate",
    "ping_pong_delay",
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
