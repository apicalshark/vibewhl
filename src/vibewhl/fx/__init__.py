"""Studio FX chains, sidechain routing, and mastering."""

from __future__ import annotations

import importlib
import warnings
from typing import TYPE_CHECKING, Any

from vibewhl.fx._descriptors import (
    register_fx_chain_factory as _register_fx_chain_factory,
)
from vibewhl.fx._master_dsp import register_master_bus as _register_master_bus
from vibewhl.fx._preset_hooks import (
    register_fx_preset_handlers as _register_fx_preset_handlers,
)


def _lazy_master_bus(*args: Any, **kwargs: Any) -> Any:
    from vibewhl.fx.master import master_bus

    return master_bus(*args, **kwargs)


def _lazy_fx_chain_cls() -> Any:
    from vibewhl.fx.chain import FXChain

    return FXChain


def _lazy_serialize_fx_chain(branch: Any, label: str) -> Any:
    from vibewhl.fx.presets import preset_from_fx_chain

    return preset_from_fx_chain(branch, name=label)


def _lazy_deserialize_fx_branch(data: Any) -> Any:
    from vibewhl.core.presets import Preset
    from vibewhl.fx.effect_rack import AudioEffectRack
    from vibewhl.fx.modular import FrequencySplitFX, MidSideFX
    from vibewhl.fx.presets import build_fx_chain_from_preset

    preset = Preset.model_validate(data)
    if preset.kind == "fx_chain":
        return build_fx_chain_from_preset(preset)
    if preset.kind == "audio_effect_rack":
        rack_type = str(preset.params.get("rack_type", "audio_effect_rack"))
        if rack_type == "frequency_split":
            return FrequencySplitFX.from_preset(preset)
        if rack_type == "mid_side":
            return MidSideFX.from_preset(preset)
        return AudioEffectRack.from_preset(preset)
    raise ValueError(f"Unsupported nested FX preset kind '{preset.kind}'")


def _lazy_wrap_effect_rack(rack: Any) -> Any:
    from vibewhl.fx.chain import FXChain

    return FXChain().effect_rack(rack)


_register_master_bus(_lazy_master_bus)
_register_fx_chain_factory(_lazy_fx_chain_cls)
_register_fx_preset_handlers(
    _lazy_serialize_fx_chain,
    _lazy_deserialize_fx_branch,
    _lazy_wrap_effect_rack,
)

if TYPE_CHECKING:
    from vibewhl.core.dsp import oversampled_process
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
    from vibewhl.fx.creative_media import (
        auto_wah,
        bbd_delay,
        granular_delay,
        octaver,
        reverse_delay,
        step_filter,
        stompbox_drive,
        tape_machine,
        vinyl_emulator,
        wah_wah,
    )
    from vibewhl.fx.dynamics import (
        adaptive_maximizer,
        optical_leveler,
        upward_compressor,
    )
    from vibewhl.fx.effect_rack import (
        MACRO_NAMES,
        AudioEffectRack,
        ContainerStageProtocol,
        EffectChain,
        MacroBinding,
        normalize_fx_chain,
    )
    from vibewhl.fx.effects import (
        MultibandBand,
        auto_pan,
        automated_filter,
        bass_booster,
        bitcrusher,
        dispersion,
        dynamic_eq,
        flanger,
        frequency_shifter,
        future_bass_wobble,
        hard_cut,
        lofi,
        lomm,
        multiband_compressor,
        multitap_echo,
        resonant_filter,
        rotary_speaker,
        slew_distortion,
        soft_clipper,
        stereo_matrix,
        stutter_glitch,
        tape_delay,
        tape_stop,
        trance_gate,
        tremolo,
        vibrato,
        waveshaper,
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
        FXContainerContextProtocol,
        MidSideFX,
        haas_delay,
        mid_side_eq,
        multiband_imager,
        phase_align,
        track_utility,
    )
    from vibewhl.fx.parametric_eq import (
        ParametricEQBand,
        parametric_eq,
    )
    from vibewhl.fx.presets import (
        build_fx_chain_from_preset,
        preset_from_fx_chain,
    )
    from vibewhl.fx.restoration import (
        de_breath,
        de_click,
        de_clip,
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
    from vibewhl.fx.spatial import binaural_orbit, binaural_pan, spatial_room
    from vibewhl.fx.spectral import (
        ring_modulator,
        spectral_blur,
        spectral_freeze,
        spectral_gate,
        spectral_resonator,
    )
    from vibewhl.fx.studio_chains import (
        GOAL_KNOB_NAMES,
        TRACK_CHAIN_PRESETS,
        de_harsh_eq,
        ducked_dark_echo,
        get_track_chain,
        goal_knob,
        transient_shaper,
    )
    from vibewhl.fx.studio_reverb import (
        gated_reverb,
        spring_reverb,
        studio_reverb,
    )
    from vibewhl.fx.vocal_dsp import (
        formant_shift,
        pitch_correct,
        vocal_doubler,
        vocal_harmonizer,
        vocoder,
    )

_LAZY_IMPORTS: dict[str, str] = {
    "MACRO_NAMES": "vibewhl.fx.effect_rack",
    "MacroBinding": "vibewhl.fx.effect_rack",
    "AudioEffectRack": "vibewhl.fx.effect_rack",
    "ContainerStageProtocol": "vibewhl.fx.effect_rack",
    "EffectChain": "vibewhl.fx.effect_rack",
    "normalize_fx_chain": "vibewhl.fx.effect_rack",
    "binaural_orbit": "vibewhl.fx.spatial",
    "binaural_pan": "vibewhl.fx.spatial",
    "spatial_room": "vibewhl.fx.spatial",
    "ring_modulator": "vibewhl.fx.spectral",
    "spectral_blur": "vibewhl.fx.spectral",
    "spectral_freeze": "vibewhl.fx.spectral",
    "spectral_gate": "vibewhl.fx.spectral",
    "spectral_resonator": "vibewhl.fx.spectral",
    "vocal_doubler": "vibewhl.fx.vocal_dsp",
    "vocal_harmonizer": "vibewhl.fx.vocal_dsp",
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
    "auto_wah": "vibewhl.fx.creative_media",
    "bbd_delay": "vibewhl.fx.creative_media",
    "granular_delay": "vibewhl.fx.creative_media",
    "octaver": "vibewhl.fx.creative_media",
    "reverse_delay": "vibewhl.fx.creative_media",
    "step_filter": "vibewhl.fx.creative_media",
    "stompbox_drive": "vibewhl.fx.creative_media",
    "tape_machine": "vibewhl.fx.creative_media",
    "vinyl_emulator": "vibewhl.fx.creative_media",
    "wah_wah": "vibewhl.fx.creative_media",
    "gated_reverb": "vibewhl.fx.studio_reverb",
    "spring_reverb": "vibewhl.fx.studio_reverb",
    "studio_reverb": "vibewhl.fx.studio_reverb",
    "optical_leveler": "vibewhl.fx.dynamics",
    "upward_compressor": "vibewhl.fx.dynamics",
    "adaptive_maximizer": "vibewhl.fx.dynamics",
    "MultibandBand": "vibewhl.fx.effects",
    "auto_pan": "vibewhl.fx.effects",
    "automated_filter": "vibewhl.fx.effects",
    "bass_booster": "vibewhl.fx.effects",
    "bitcrusher": "vibewhl.fx.effects",
    "build_fx_chain_from_preset": "vibewhl.fx.presets",
    "dispersion": "vibewhl.fx.effects",
    "dynamic_eq": "vibewhl.fx.effects",
    "flanger": "vibewhl.fx.effects",
    "frequency_shifter": "vibewhl.fx.effects",
    "future_bass_wobble": "vibewhl.fx.effects",
    "hard_cut": "vibewhl.fx.effects",
    "lofi": "vibewhl.fx.effects",
    "lomm": "vibewhl.fx.effects",
    "multiband_compressor": "vibewhl.fx.effects",
    "multitap_echo": "vibewhl.fx.effects",
    "preset_from_fx_chain": "vibewhl.fx.presets",
    "resonant_filter": "vibewhl.fx.effects",
    "rotary_speaker": "vibewhl.fx.effects",
    "slew_distortion": "vibewhl.fx.effects",
    "soft_clipper": "vibewhl.fx.effects",
    "stereo_matrix": "vibewhl.fx.effects",
    "stutter_glitch": "vibewhl.fx.effects",
    "tape_delay": "vibewhl.fx.effects",
    "tape_stop": "vibewhl.fx.effects",
    "trance_gate": "vibewhl.fx.effects",
    "tremolo": "vibewhl.fx.effects",
    "vibrato": "vibewhl.fx.effects",
    "waveshaper": "vibewhl.fx.effects",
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
    "oversampled_process": "vibewhl.core.dsp",
    "FrequencySplitFX": "vibewhl.fx.modular",
    "FXContainerContextProtocol": "vibewhl.fx.modular",
    "MidSideFX": "vibewhl.fx.modular",
    "ParametricEQBand": "vibewhl.fx.parametric_eq",
    "parametric_eq": "vibewhl.fx.parametric_eq",
    "haas_delay": "vibewhl.fx.modular",
    "mid_side_eq": "vibewhl.fx.modular",
    "multiband_imager": "vibewhl.fx.modular",
    "phase_align": "vibewhl.fx.modular",
    "track_utility": "vibewhl.fx.modular",
    "de_breath": "vibewhl.fx.restoration",
    "de_click": "vibewhl.fx.restoration",
    "de_clip": "vibewhl.fx.restoration",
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
    "MACRO_NAMES",
    "MASTER_LOOKS",
    "SUPPORTED_FX_STAGES",
    "TRACK_CHAIN_PRESETS",
    "AudioEffectRack",
    "ContainerStageProtocol",
    "DeliveryPreset",
    "EffectChain",
    "FXChain",
    "FXContainerContextProtocol",
    "FXStage",
    "FXStageDescriptor",
    "FrequencySplitFX",
    "MacroBinding",
    "MasterLook",
    "MasterPipeline",
    "MidSideFX",
    "MultibandBand",
    "ParallelFX",
    "ParametricEQBand",
    "adaptive_maximizer",
    "analog_saturate",
    "auto_pan",
    "auto_wah",
    "automated_filter",
    "bass_booster",
    "bbd_delay",
    "binaural_orbit",
    "binaural_pan",
    "bitcrusher",
    "build_fx_chain_from_preset",
    "build_master_chain",
    "build_master_look_chain",
    "cabinet_ir",
    "console_strip",
    "convolve_reverb",
    "de_breath",
    "de_click",
    "de_clip",
    "de_harsh_eq",
    "de_hum",
    "de_plosive",
    "de_reverb",
    "dispersion",
    "ducked_dark_echo",
    "dynamic_eq",
    "dynamic_vocal_pocket",
    "flanger",
    "formant_shift",
    "frequency_shifter",
    "future_bass_wobble",
    "gated_reverb",
    "generate_cabinet_ir",
    "generate_ir",
    "get_track_chain",
    "goal_knob",
    "granular_delay",
    "guitar_amp",
    "haas_delay",
    "hard_cut",
    "linear_phase_eq",
    "lofi",
    "lomm",
    "master_bus",
    "match_eq",
    "measure_true_peak_dbtp",
    "mid_side_eq",
    "mono_below_hz",
    "multiband_compressor",
    "multiband_imager",
    "multiband_saturator",
    "multiband_sidechain_duck",
    "multitap_echo",
    "normalize_fx_chain",
    "octaver",
    "optical_leveler",
    "oversampled_process",
    "parallel_saturate",
    "parametric_eq",
    "phase_align",
    "ping_pong_delay",
    "pitch_correct",
    "preset_from_fx_chain",
    "register_fx_stage",
    "resolve_delivery_preset",
    "resonant_filter",
    "reverse_delay",
    "ring_modulator",
    "rotary_speaker",
    "shimmer_reverb",
    "sidechain_duck",
    "slew_distortion",
    "soft_clipper",
    "spatial_room",
    "spectral_blur",
    "spectral_denoise",
    "spectral_freeze",
    "spectral_gate",
    "spectral_resonator",
    "spring_reverb",
    "step_filter",
    "stereo_matrix",
    "stompbox_drive",
    "studio_reverb",
    "stutter_glitch",
    "supermassive_reverb",
    "tape_delay",
    "tape_machine",
    "tape_stop",
    "track_utility",
    "trance_gate",
    "transient_shaper",
    "tremolo",
    "upward_compressor",
    "vibrato",
    "vinyl_emulator",
    "vocal_doubler",
    "vocal_harmonizer",
    "vocoder",
    "wah_wah",
    "waveshaper",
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
        sub_short = module_name.rsplit(".", 1)[-1]
        if sub_short in _LAZY_IMPORTS and _LAZY_IMPORTS[sub_short] == module_name:
            globals()[sub_short] = getattr(module, sub_short)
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
