"""Studio FX chains, sidechain routing, and mastering."""

from vibewhl.fx.amp_cab import (
    AMP_MODELS,
    CABINET_PRESETS,
    cabinet_ir,
    generate_cabinet_ir,
    guitar_amp,
)
from vibewhl.fx.chain import FXChain, FXStage, ParallelFX
from vibewhl.fx.console import console_strip
from vibewhl.fx.dynamics import optical_leveler
from vibewhl.fx.effects import (
    auto_pan,
    automated_filter,
    dynamic_eq,
    future_bass_wobble,
    hard_cut,
    rotary_speaker,
    stutter_glitch,
    tape_delay,
    tape_stop,
    trance_gate,
    vibrato,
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
from vibewhl.fx.vocal_dsp import formant_shift, pitch_correct, vocoder

__all__ = [
    "AMP_MODELS",
    "CABINET_PRESETS",
    "CHANNEL_CHAIN_PRESETS",
    "MASTER_LOOKS",
    "FXChain",
    "FXStage",
    "MasterLook",
    "ParallelFX",
    "auto_pan",
    "automated_filter",
    "cabinet_ir",
    "console_strip",
    "convolve_reverb",
    "de_harsh_eq",
    "ducked_dark_echo",
    "dynamic_eq",
    "dynamic_vocal_pocket",
    "formant_shift",
    "future_bass_wobble",
    "generate_cabinet_ir",
    "generate_ir",
    "get_channel_chain",
    "goal_knob",
    "guitar_amp",
    "hard_cut",
    "master_bus",
    "measure_true_peak_dbtp",
    "multiband_saturator",
    "multiband_sidechain_duck",
    "optical_leveler",
    "parallel_saturate",
    "pitch_correct",
    "rotary_speaker",
    "shimmer_reverb",
    "sidechain_duck",
    "stutter_glitch",
    "supermassive_reverb",
    "tape_delay",
    "tape_stop",
    "trance_gate",
    "transient_shaper",
    "vibrato",
    "vocoder",
    "windowed_fx",
]
