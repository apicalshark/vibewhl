"""Agent-facing discovery catalogs: `instrument_catalog()`, `effect_catalog()`, `midi_fx_catalog()`, `export_catalog()`.

Read-only introspection (ADR 0008): structured metadata derived from the live
registries, ``typing.Annotated[..., Param(...)]`` Python signatures, and static
Faust ``hslider`` parsing. Parameter *ranges* are emitted as ``None`` where
upstream code does not declare them -- never invented.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any, ClassVar, get_args

from vibewhl.core.catalog import (
    _param_meta,
    param_meta,
    parse_faust_hsliders,  # noqa: F401
)

CATALOG_EFFECT_KINDS: tuple[str, ...] = (
    "fx_chain_stage",
    "standalone",
    "studio_chain_builder",
    "channel_chain_preset",
    "track_chain_preset",
    "mastering_preset",
)


def _matches(entry: dict[str, Any], query: str) -> bool:
    q = query.lower()
    preset_tag_tokens = [
        str(t) for tags in (entry.get("preset_tags") or {}).values() for t in tags
    ]
    hay = " ".join(
        [
            str(entry.get("name", "")),
            " ".join(str(a) for a in entry.get("aliases", [])),
            " ".join(str(t) for t in entry.get("tags", [])),
            " ".join(preset_tag_tokens),
            " ".join(str(p) for p in entry.get("presets", [])),
            str(entry.get("category", "")),
            str(entry.get("description", "")),
        ]
    ).lower()
    return q in hay


def instrument_catalog(query: str | None = None) -> dict[str, dict[str, Any]]:
    """Return structured metadata for every built-in instrument engine, keyed by engine name.

    Thin projection over :meth:`InstrumentRegistry.to_catalog` so all instrument
    and generator metadata has a single canonical owner.
    """
    from vibewhl.assembly.registry import get_instrument_registry

    return get_instrument_registry().to_catalog(query=query)


def soundbank_catalog(
    query: str | None = None,
    *,
    tier: str | None = None,
    kind: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Return structured fidelity & licensing metadata for registered SFZ banks, SoundFonts, starter SFZs, and OpenAIR IRs."""
    from vibewhl.assets import list_soundbanks

    entries = list_soundbanks(tier=tier, kind=kind)  # type: ignore[arg-type]
    if query:
        q = query.strip().lower()
        entries = {
            k: v
            for k, v in entries.items()
            if q
            in " ".join(
                [
                    k,
                    str(v.get("category", "")),
                    str(v.get("tier", "")),
                    str(v.get("description", "")),
                    str(v.get("license", "")),
                    str(v.get("attribution", "")),
                ]
            ).lower()
        }
    return entries


_EFFECT_TAGS: dict[str, tuple[str, list[str]]] = {
    "highpass": ("filter", ["eq", "filter"]),
    "lowpass": ("filter", ["eq", "filter"]),
    "peak_eq": ("eq", ["eq"]),
    "low_shelf": ("eq", ["eq"]),
    "high_shelf": ("eq", ["eq"]),
    "eq3": ("eq", ["eq"]),
    "resonant_filter": ("filter", ["filter"]),
    "automated_filter": ("filter", ["filter", "automation"]),
    "de_esser": ("dynamics", ["dynamics", "de-esser"]),
    "dynamic_eq": ("eq", ["eq", "dynamics"]),
    "compressor": ("dynamics", ["dynamics", "compressor"]),
    "noise_gate": ("dynamics", ["dynamics", "gate", "noise-gate"]),
    "limiter": ("dynamics", ["dynamics", "limiter", "brickwall", "true-peak"]),
    "clipper": ("dynamics", ["dynamics", "clipper", "soft-clipper", "oversampling"]),
    "multiband_compressor": (
        "dynamics",
        ["dynamics", "multiband", "compressor", "crossover"],
    ),
    "gain": ("utility", ["level"]),
    "saturate": ("distortion", ["saturation"]),
    "distortion": ("distortion", ["distortion"]),
    "bitcrusher": ("distortion", ["lofi", "bitcrush"]),
    "waveshaper": ("distortion", ["waveshaping"]),
    "slew_distortion": ("distortion", ["slew"]),
    "bass_booster": ("eq", ["eq", "bass"]),
    "lofi": ("distortion", ["lofi"]),
    "lomm": ("dynamics", ["loudness", "multiband"]),
    "chorus": ("modulation", ["modulation"]),
    "phaser": ("modulation", ["modulation"]),
    "flanger": ("modulation", ["modulation"]),
    "tremolo": ("modulation", ["modulation", "tremolo"]),
    "auto_pan": ("modulation", ["pan", "automation"]),
    "pitch_shift": ("pitch", ["pitch"]),
    "frequency_shifter": ("pitch", ["pitch"]),
    "dispersion": ("filter", ["allpass"]),
    "delay": ("delay", ["delay", "echo"]),
    "ping_pong_delay": ("delay", ["delay", "echo"]),
    "tempo_delay": ("delay", ["delay", "echo", "tempo-synced"]),
    "multitap_echo": ("delay", ["delay", "echo"]),
    "reverb": ("reverb", ["reverb", "space"]),
    "convolution_reverb": ("reverb", ["reverb", "space", "convolution"]),
    "mono_below": ("stereo", ["mono", "bass"]),
    "stereo_width": ("stereo", ["width"]),
    "stereo_matrix": ("stereo", ["matrix"]),
    "tape_stop": ("timing", ["tape", "pitch"]),
    "stutter_glitch": ("timing", ["glitch", "stutter"]),
    "trance_gate": ("timing", ["gate", "tempo-synced"]),
    "hard_cut": ("timing", ["gate", "silence"]),
    "windowed": ("utility", ["window", "timing"]),
    "console_strip": ("channel-strip", ["console", "eq", "compressor", "warmth"]),
    "optical_leveler": (
        "dynamics",
        ["compressor", "limiter", "optical", "program-dependent"],
    ),
    "multiband_saturator": (
        "distortion",
        ["multiband", "saturation", "crossover", "oversampling"],
    ),
    "shimmer_reverb": (
        "reverb",
        ["reverb", "shimmer", "supermassive", "pitch-shifted"],
    ),
    "supermassive_reverb": ("reverb", ["reverb", "supermassive", "shimmer"]),
    "transient_shaper": ("dynamics", ["transient", "attack", "sustain"]),
    "parallel": ("routing", ["parallel", "split", "patcher"]),
    "frequency_split": (
        "routing",
        ["multiband", "crossover", "split", "lr4", "linear-phase"],
    ),
    "mid_side": ("routing", ["mid-side", "stereo", "split"]),
    "mid_side_eq": ("eq", ["eq", "mid-side", "stereo", "mastering"]),
    "multiband_imager": ("stereo", ["multiband", "width", "stereo", "imager"]),
    "haas_delay": ("stereo", ["haas", "delay", "width", "stereo"]),
    "channel_utility": (
        "utility",
        ["dc-block", "phase", "mono", "swap", "gain", "utility"],
    ),
    "track_utility": (
        "utility",
        ["dc-block", "phase", "mono", "swap", "gain", "utility"],
    ),
    "guitar_amp": ("amp", ["amp", "guitar", "tube", "distortion", "oversampling"]),
    "cabinet_ir": ("amp", ["cabinet", "ir", "convolution", "guitar", "speaker"]),
    "vocoder": ("vocal", ["vocoder", "vocal", "filterbank", "carrier"]),
    "pitch_correct": ("vocal", ["pitch", "vocal", "autotune", "scale"]),
    "formant_shift": ("vocal", ["formant", "vocal", "cepstral", "timbre"]),
    "tape_delay": ("delay", ["delay", "tape", "echo", "wow", "flutter", "saturation"]),
    "rotary_speaker": ("modulation", ["rotary", "leslie", "doppler", "modulation"]),
    "vibrato": ("modulation", ["vibrato", "pitch", "modulation", "lfo"]),
    "spectral_denoise": (
        "restoration",
        ["restoration", "denoise", "noise-reduction", "spectral"],
    ),
    "de_hum": ("restoration", ["restoration", "hum", "notch", "mains"]),
    "de_click": ("restoration", ["restoration", "de-click", "impulse", "vinyl"]),
    "de_reverb": ("restoration", ["restoration", "de-reverb", "room", "tail"]),
    "de_plosive": ("restoration", ["restoration", "de-plosive", "vocal", "pop"]),
}


def _stage_param_meta(fn: Any, desc: Any) -> list[dict[str, Any]]:
    raw = _param_meta(fn)
    alias_by_canonical: dict[str, list[str]] = {}
    for alias, canonical in sorted(getattr(desc, "param_aliases", {}).items()):
        alias_by_canonical.setdefault(canonical, []).append(alias)
    out: list[dict[str, Any]] = []
    for item in raw:
        pname = item["name"]
        if pname in ("enabled", "stage_mix") and desc.name not in (
            "frequency_split",
            "mid_side",
        ):
            continue
        if pname == "stage_mix" and item.get("range") is None:
            item["range"] = [0.0, 1.0]
        if (
            pname == "mix"
            and not desc.has_internal_mix
            and desc.name not in ("parallel", "frequency_split", "mid_side")
        ):
            continue
        if pname in desc.param_ranges:
            item["range"] = list(desc.param_ranges[pname])
        item["aliases"] = list(alias_by_canonical.get(pname, []))
        out.append(item)
    return out


def effect_catalog(
    query: str | None = None,
    *,
    include_standalone: bool = False,
    include_deprecated: bool = False,
) -> dict[str, dict[str, Any]]:
    """Return structured metadata for every registered FXChain stage, studio chain builder, and standalone processor."""
    from vibewhl.fx._stage_meta import ParallelFX
    from vibewhl.fx.amp_cab import cabinet_ir, guitar_amp
    from vibewhl.fx.chain import FX_STAGE_REGISTRY, FXChain
    from vibewhl.fx.console import console_strip
    from vibewhl.fx.dynamics import optical_leveler
    from vibewhl.fx.effect_rack import AudioEffectRack
    from vibewhl.fx.effects import (
        future_bass_wobble,
        multiband_compressor,
        rotary_speaker,
        soft_clipper,
        tape_delay,
        vibrato,
        windowed_fx,
    )
    from vibewhl.fx.master import (
        MASTER_LOOKS,
        MasterLook,
        MasterPipeline,
        apply_3band_mbc,
        apply_soft_clipper,
        apply_tape_warmth,
        apply_ultrasonic_lowpass,
        build_master_chain,
        build_master_look_chain,
        master_bus,
        measure_true_peak_dbtp,
    )
    from vibewhl.fx.modular import FrequencySplitFX, MidSideFX
    from vibewhl.fx.restoration import (
        de_click,
        de_hum,
        de_plosive,
        de_reverb,
        spectral_denoise,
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
        GOAL_KNOB_NAMES,
        TRACK_CHAIN_PRESETS,
        de_harsh_eq,
        ducked_dark_echo,
        get_track_chain,
        goal_knob,
        transient_shaper,
    )
    from vibewhl.fx.vocal_dsp import formant_shift, pitch_correct, vocoder

    entries: dict[str, dict[str, Any]] = {}
    for name in sorted(FX_STAGE_REGISTRY):
        desc = FX_STAGE_REGISTRY[name]
        fn = getattr(FXChain, name, None)
        params = _stage_param_meta(fn, desc) if callable(fn) else []
        presets = list(desc.presets)
        if name == "master_bus" and not presets:
            presets = sorted(MASTER_LOOKS)
        category = desc.category
        tags = list(desc.tags)
        if category == "utility" and name in _EFFECT_TAGS:
            category, tags = _EFFECT_TAGS[name]
        entries[name] = {
            "name": name,
            "kind": "fx_chain_stage",
            "category": category,
            "tags": list(tags),
            "presets": presets,
            "parameters": params,
            "render_parameters": [],
            "capabilities": {
                "stream_safe": bool(desc.stream_safe),
                "supports_sidechain_context": bool(desc.supports_sidechain_context),
                "sidechain_param": desc.sidechain_param,
                "has_internal_mix": bool(desc.has_internal_mix),
            },
            "param_aliases": dict(desc.param_aliases),
            "description": desc.description,
        }
    extras: list[tuple[str, str, Any, list[str]]] = [
        ("master_bus", "mastering", master_bus, []),
        ("transient_shaper", "dynamics", transient_shaper, []),
        ("sidechain_duck", "routing", sidechain_duck, []),
        ("multiband_sidechain_duck", "routing", multiband_sidechain_duck, []),
        ("parallel_saturate", "routing", parallel_saturate, []),
        ("dynamic_vocal_pocket", "routing", dynamic_vocal_pocket, []),
        ("console_strip", "channel-strip", console_strip, []),
        ("optical_leveler", "dynamics", optical_leveler, []),
        ("soft_clipper", "dynamics", soft_clipper, []),
        ("multiband_compressor", "dynamics", multiband_compressor, []),
        ("multiband_saturator", "distortion", multiband_saturator, []),
        ("convolve_reverb", "reverb", convolve_reverb, []),
        ("generate_ir", "reverb", generate_ir, []),
        ("shimmer_reverb", "reverb", shimmer_reverb, []),
        ("supermassive_reverb", "reverb", supermassive_reverb, []),
        ("guitar_amp", "amp", guitar_amp, []),
        ("cabinet_ir", "amp", cabinet_ir, []),
        ("vocoder", "vocal", vocoder, []),
        ("pitch_correct", "vocal", pitch_correct, []),
        ("formant_shift", "vocal", formant_shift, []),
        ("spectral_denoise", "restoration", spectral_denoise, []),
        ("de_hum", "restoration", de_hum, []),
        ("de_click", "restoration", de_click, []),
        ("de_reverb", "restoration", de_reverb, []),
        ("de_plosive", "restoration", de_plosive, []),
        ("tape_delay", "delay", tape_delay, []),
        ("rotary_speaker", "modulation", rotary_speaker, []),
        ("vibrato", "modulation", vibrato, []),
        ("de_harsh_eq", "eq", de_harsh_eq, []),
        ("ducked_dark_echo", "delay", ducked_dark_echo, []),
        ("future_bass_wobble", "filter", future_bass_wobble, []),
        ("windowed_fx", "utility", windowed_fx, []),
        ("FrequencySplitFX", "routing", FrequencySplitFX, []),
        ("MidSideFX", "routing", MidSideFX, []),
        ("ParallelFX", "routing", ParallelFX, []),
        ("AudioEffectRack", "routing", AudioEffectRack, []),
        ("MasterPipeline", "mastering", MasterPipeline, sorted(MASTER_LOOKS)),
        ("build_master_chain", "mastering", build_master_chain, sorted(MASTER_LOOKS)),
        (
            "build_master_look_chain",
            "mastering",
            build_master_look_chain,
            sorted(MASTER_LOOKS),
        ),
        ("apply_3band_mbc", "mastering", apply_3band_mbc, []),
        ("apply_soft_clipper", "mastering", apply_soft_clipper, []),
        ("apply_tape_warmth", "mastering", apply_tape_warmth, []),
        ("apply_ultrasonic_lowpass", "mastering", apply_ultrasonic_lowpass, []),
        ("measure_true_peak_dbtp", "mastering", measure_true_peak_dbtp, []),
    ]
    for name, category, fn, presets in extras:
        doc = (inspect.getdoc(fn) or "").splitlines()
        is_duplicate_stage = name in entries
        if is_duplicate_stage:
            entries[name]["standalone_callable"] = f"{fn.__module__}.{fn.__name__}"
            if not include_standalone:
                continue
        key = f"standalone:{name}" if is_duplicate_stage else name
        stage_desc = FX_STAGE_REGISTRY.get(name)
        stage_ranges = dict(stage_desc.param_ranges) if stage_desc is not None else {}
        if name == "soft_clipper" and "mix" not in stage_ranges:
            clipper_desc = FX_STAGE_REGISTRY.get("clipper")
            if clipper_desc is not None and "mix" in clipper_desc.param_ranges:
                stage_ranges["mix"] = clipper_desc.param_ranges["mix"]
        params = param_meta(fn, extra_ranges=stage_ranges or None)
        if name in entries:
            stage_param_by_name = {
                p["name"]: p for p in entries[name].get("parameters", [])
            }
            for item in params:
                stage_p = stage_param_by_name.get(item["name"])
                if stage_p is None:
                    continue
                if item.get("range") is None and stage_p.get("range") is not None:
                    item["range"] = list(stage_p["range"])
                if item.get("choices") is None and stage_p.get("choices") is not None:
                    item["choices"] = list(stage_p["choices"])
                if item.get("unit") is None and stage_p.get("unit") is not None:
                    item["unit"] = stage_p["unit"]
                if item.get("step") is None and stage_p.get("step") is not None:
                    item["step"] = stage_p["step"]
                if (
                    item.get("description") is None
                    and stage_p.get("description") is not None
                ):
                    item["description"] = stage_p["description"]
        entries[key] = {
            "name": key,
            "kind": "standalone",
            "category": category,
            "tags": [category],
            "presets": presets,
            "parameters": params,
            "render_parameters": [],
            "description": doc[0] if doc else "",
        }
    entries["goal_knob"] = {
        "name": "goal_knob",
        "kind": "studio_chain_builder",
        "category": "macro",
        "tags": ["macro", "goal-knob", "studio-chain"],
        "presets": list(GOAL_KNOB_NAMES),
        "parameters": _param_meta(goal_knob),
        "render_parameters": [],
        "description": "One-knob LYNX-inspired mixing macro returning a declarative FXChain.",
    }
    entries["get_track_chain"] = {
        "name": "get_track_chain",
        "kind": "studio_chain_builder",
        "category": "track-strip",
        "tags": ["track-strip", "preset", "studio-chain"],
        "presets": sorted(TRACK_CHAIN_PRESETS),
        "parameters": _param_meta(get_track_chain),
        "render_parameters": [],
        "description": "Named anti-harshness Track/Bus FXChain preset builder.",
    }
    entries["TRACK_CHAIN_PRESETS"] = {
        "name": "TRACK_CHAIN_PRESETS",
        "kind": "track_chain_preset",
        "category": "track-strip",
        "tags": ["track-strip", "preset", "mixing"],
        "presets": sorted(TRACK_CHAIN_PRESETS),
        "parameters": _param_meta(get_track_chain),
        "render_parameters": [],
        "description": "Named anti-harshness Track/Bus FX chain presets for get_track_chain(name, bpm=...).",
    }
    if include_deprecated:
        entries["get_channel_chain"] = {
            "name": "get_channel_chain",
            "kind": "studio_chain_builder",
            "category": "channel-strip",
            "tags": ["channel-strip", "preset", "studio-chain"],
            "presets": sorted(TRACK_CHAIN_PRESETS),
            "parameters": _param_meta(get_track_chain),
            "render_parameters": [],
            "deprecated": True,
            "description": "Deprecated alias for get_track_chain(name, bpm=...).",
        }
        entries["CHANNEL_CHAIN_PRESETS"] = {
            "name": "CHANNEL_CHAIN_PRESETS",
            "kind": "channel_chain_preset",
            "category": "channel-strip",
            "tags": ["channel-strip", "preset", "mixing"],
            "presets": sorted(TRACK_CHAIN_PRESETS),
            "parameters": _param_meta(get_track_chain),
            "render_parameters": [],
            "deprecated": True,
            "description": "Deprecated alias for TRACK_CHAIN_PRESETS.",
        }
    entries["master_looks"] = {
        "name": "master_looks",
        "kind": "mastering_preset",
        "category": "mastering",
        "tags": ["mastering", "loudness"],
        "presets": sorted(MASTER_LOOKS),
        "parameters": _param_meta(MasterLook),
        "render_parameters": [],
        "description": "Named mastering looks for Session.render(master_look=...).",
    }
    if query:
        entries = {k: v for k, v in entries.items() if _matches(v, query)}
    return entries


def midi_fx_catalog(query: str | None = None) -> dict[str, dict[str, Any]]:
    """Return structured metadata for every built-in fluent ``MidiFXChain`` stage builder."""
    from vibewhl.core.midi_fx import (
        ALLOWED_MIDI_FX_STAGES,
        ArpMode,
        MidiFXChain,
        OutOfRangeMode,
        QuantizeDirection,
    )
    from vibewhl.theory.harmony import CHORD_INTERVALS

    arp_modes = list(get_args(ArpMode))
    quantize_directions = list(get_args(QuantizeDirection))
    out_of_range_modes = list(get_args(OutOfRangeMode))
    chord_qualities = sorted(CHORD_INTERVALS)

    meta_by_name: dict[str, tuple[str, list[str], list[str], list[str]]] = {
        "arpeggiator": (
            "rhythm",
            ["midi", "midi_fx", "arpeggiator", "arp", "rhythm"],
            ["arp"],
            arp_modes,
        ),
        "chord_generator": (
            "harmony",
            ["midi", "midi_fx", "chord", "harmony"],
            ["chord"],
            chord_qualities,
        ),
        "scale_quantizer": (
            "pitch",
            ["midi", "midi_fx", "scale", "quantize", "pitch"],
            ["scale"],
            quantize_directions,
        ),
        "velocity_processor": (
            "dynamics",
            ["midi", "midi_fx", "velocity", "dynamics"],
            ["velocity"],
            [],
        ),
        "note_length": (
            "timing",
            ["midi", "midi_fx", "duration", "length", "timing"],
            [],
            [],
        ),
        "random_probability": (
            "generative",
            ["midi", "midi_fx", "probability", "random", "generative"],
            ["probability"],
            [],
        ),
        "humanizer": (
            "groove",
            ["midi", "midi_fx", "humanize", "timing", "groove"],
            ["humanize"],
            [],
        ),
        "note_chop": (
            "rhythm",
            ["midi", "midi_fx", "chop", "slice", "rhythm"],
            ["chop"],
            [],
        ),
        "note_flam": (
            "articulation",
            ["midi", "midi_fx", "flam", "grace", "articulation"],
            ["flam"],
            [],
        ),
        "note_echo": (
            "rhythm",
            ["midi", "midi_fx", "echo", "delay", "rhythm"],
            ["echo"],
            [],
        ),
        "pitch_transpose": (
            "pitch",
            ["midi", "midi_fx", "transpose", "pitch", "octave"],
            ["transpose"],
            out_of_range_modes,
        ),
        "note_filter": (
            "utility",
            ["midi", "midi_fx", "filter", "range", "channel"],
            ["filter_notes"],
            [],
        ),
        "cc_mapper": (
            "modulation",
            ["midi", "midi_fx", "cc", "controller", "modulation"],
            ["cc_map"],
            [],
        ),
        "euclidean_generator": (
            "generative",
            ["midi", "midi_fx", "euclidean", "rhythm", "generative"],
            ["euclidean"],
            [],
        ),
        "strum": (
            "articulation",
            ["midi", "midi_fx", "strum", "guitar", "chord"],
            [],
            [],
        ),
        "melody_generator": (
            "generative",
            ["midi", "midi_fx", "melody", "generative"],
            [],
            [],
        ),
        "chord_stacks": (
            "harmony",
            ["midi", "midi_fx", "chord", "stacks", "harmony"],
            [],
            [],
        ),
        "rhythm_generator": (
            "generative",
            ["midi", "midi_fx", "rhythm", "generative"],
            [],
            [],
        ),
        "cc_modulator": (
            "modulation",
            ["midi", "midi_fx", "cc", "lfo", "modulation"],
            [],
            [],
        ),
        "quantize": (
            "timing",
            ["midi", "midi_fx", "quantize", "swing", "timing"],
            [],
            [],
        ),
        "groove": ("groove", ["midi", "midi_fx", "groove", "swing", "timing"], [], []),
        "mpe_expression": (
            "expression",
            ["midi", "midi_fx", "mpe", "expression"],
            [],
            [],
        ),
        "note_adder": (
            "harmony",
            ["midi", "midi_fx", "chord", "cluster", "harmony", "aquanode"],
            [],
            ["scale", "manual", "cluster"],
        ),
        "midi_bloom": (
            "generative",
            ["midi", "midi_fx", "bloom", "harmony", "arpeggio", "aquanode"],
            [],
            [],
        ),
        "midi_rain": (
            "generative",
            ["midi", "midi_fx", "rain", "stochastic", "scale", "aquanode"],
            [],
            [],
        ),
        "midi_stamp": (
            "rhythm",
            ["midi", "midi_fx", "stamp", "pattern", "rhythm", "aquanode"],
            [],
            [],
        ),
        "note_random": (
            "generative",
            ["midi", "midi_fx", "random", "mutation", "probability", "aquanode"],
            [],
            [],
        ),
        "super_midi": (
            "harmony",
            ["midi", "midi_fx", "chord", "strum", "echo", "arp", "aquanode"],
            [],
            [],
        ),
        "euclid_seq": (
            "sequencer",
            ["midi", "midi_fx", "euclidean", "sequencer", "rhythm", "aquanode"],
            [],
            [],
        ),
        "step_seq": (
            "sequencer",
            ["midi", "midi_fx", "step", "sequencer", "melody", "aquanode"],
            [],
            [],
        ),
    }

    entries: dict[str, dict[str, Any]] = {}
    for name in sorted(ALLOWED_MIDI_FX_STAGES):
        fn = getattr(MidiFXChain, name, None)
        if fn is None:
            continue
        category, tags, aliases, presets = meta_by_name.get(
            name, ("utility", ["midi", "midi_fx", name], [], [])
        )
        doc = (inspect.getdoc(fn) or "").splitlines()
        entries[name] = {
            "name": name,
            "kind": "midi_fx_stage",
            "category": category,
            "tags": list(tags),
            "aliases": list(aliases),
            "presets": list(presets),
            "parameters": _param_meta(fn),
            "description": doc[0] if doc else "",
        }

    if query:
        entries = {k: v for k, v in entries.items() if _matches(v, query)}
    return entries


def modulator_catalog(query: str | None = None) -> dict[str, dict[str, Any]]:
    """Return structured metadata for every built-in modulation source class."""
    from vibewhl.core import modulation as _mod

    specs: tuple[tuple[str, str, list[str]], ...] = (
        ("LFO", "oscillator", ["modulator", "lfo", "oscillator", "tempo_sync"]),
        (
            "EnvelopeFollower",
            "audio_reactive",
            ["modulator", "envelope", "sidechain", "audio"],
        ),
        ("ADSRModulator", "envelope", ["modulator", "adsr", "envelope", "gate"]),
        ("StepModulator", "sequencer", ["modulator", "step", "sequencer", "rhythm"]),
        ("MacroKnob", "control", ["modulator", "macro", "control"]),
        ("VelocityModulator", "note", ["modulator", "velocity", "note"]),
        ("KeytrackModulator", "note", ["modulator", "keytrack", "pitch", "note"]),
        ("ExpressionModulator", "note", ["modulator", "mpe", "expression", "note"]),
        ("NoteRandomModulator", "note", ["modulator", "random", "note"]),
        ("MSEGModulator", "envelope", ["modulator", "mseg", "curve", "envelope"]),
        ("SmoothRandomModulator", "random", ["modulator", "random", "smooth", "drift"]),
        (
            "MathCombinerModulator",
            "combiner",
            ["modulator", "math", "combiner", "routing"],
        ),
        ("SlewModulator", "utility", ["modulator", "slew", "smooth", "lag"]),
        (
            "QuantizeModulator",
            "utility",
            ["modulator", "quantize", "stepped", "sample_hold"],
        ),
    )
    entries: dict[str, dict[str, Any]] = {}
    for cls_name, category, tags in specs:
        cls = getattr(_mod, cls_name, None)
        if cls is None:
            continue
        doc = (inspect.getdoc(cls) or "").splitlines()
        entries[cls_name] = {
            "name": cls_name,
            "kind": "modulator",
            "category": category,
            "tags": list(tags),
            "parameters": _param_meta(cls.__init__),
            "description": doc[0] if doc else "",
        }
    if query:
        entries = {k: v for k, v in entries.items() if _matches(v, query)}
    return entries


def export_catalog(query: str | None = None) -> dict[str, dict[str, Any]]:
    """Return structured metadata for audio export formats, configs, metadata tags, and dithering."""
    from vibewhl.core._wildcards import ALLOWED_WILDCARDS
    from vibewhl.core.dither import (
        _FLOAT_SUBTYPES,
        _SUBTYPE_BIT_DEPTHS,
        DitherMode,
        apply_dither,
        dither_for_subtype,
    )
    from vibewhl.core.export import (
        _EXTENSION_TO_FORMAT,
        _LOSSLESS_FORMATS,
        _LOSSY_FORMATS,
        _MAX_SAMPLE_RATE,
        _METADATA_KEYS,
        _MIN_SAMPLE_RATE,
        _MP3_VALID_CBR_KBPS,
        _MP3_VALID_SAMPLE_RATES,
        _OGG_VALID_KBPS,
        _PEDALBOARD_NAMED_QUALITIES,
        ExportConfig,
        ExportFormat,
        ExportMetadata,
        export_buffer,
        read_audio_metadata,
    )

    format_values = [fmt.value for fmt in ExportFormat]
    dither_modes = list(get_args(DitherMode))
    metadata_keys = sorted(_METADATA_KEYS)

    format_specs: dict[str, dict[str, Any]] = {}
    for fmt in ExportFormat:
        val = fmt.value
        is_lossless = val in _LOSSLESS_FORMATS
        is_lossy = val in _LOSSY_FORMATS
        extensions = sorted(
            ext for ext, mapped in _EXTENSION_TO_FORMAT.items() if mapped == val
        )
        if val in ("wav", "aiff"):
            pcm_subtypes = ["PCM_16", "PCM_24", "FLOAT"]
        elif val == "flac":
            pcm_subtypes = ["PCM_16", "PCM_24"]
        else:
            pcm_subtypes = []

        valid_sample_rates: list[int] | None = (
            sorted(_MP3_VALID_SAMPLE_RATES) if val == "mp3" else None
        )
        if val == "mp3":
            valid_bitrates: list[int] | None = sorted(_MP3_VALID_CBR_KBPS)
            named_qualities: list[str] | None = sorted(_PEDALBOARD_NAMED_QUALITIES)
            default_quality: str | None = "320 kbps"
        elif val == "ogg":
            valid_bitrates = sorted(_OGG_VALID_KBPS)
            named_qualities = sorted(_PEDALBOARD_NAMED_QUALITIES)
            default_quality = "192 kbps"
        elif val == "m4a":
            valid_bitrates = None
            named_qualities = None
            default_quality = "320k"
        else:
            valid_bitrates = None
            named_qualities = None
            default_quality = None

        format_specs[val] = {
            "lossless": is_lossless,
            "lossy": is_lossy,
            "extensions": extensions,
            "sample_rate_range": [_MIN_SAMPLE_RATE, _MAX_SAMPLE_RATE],
            "valid_sample_rates": valid_sample_rates,
            "supported_pcm_subtypes": pcm_subtypes,
            "default_pcm_subtype": "PCM_24" if is_lossless else None,
            "valid_bitrates_kbps": valid_bitrates,
            "named_qualities": named_qualities,
            "default_quality": default_quality,
        }

    def _first_doc(obj: Any) -> str:
        lines = (inspect.getdoc(obj) or "").splitlines()
        return lines[0] if lines else ""

    entries: dict[str, dict[str, Any]] = {
        "ExportFormat": {
            "name": "ExportFormat",
            "kind": "export_format",
            "category": "format",
            "tags": ["export", "format", "lossless", "lossy", *format_values],
            "presets": format_values,
            "formats": format_specs,
            "parameters": [],
            "description": "Supported audio export container formats (WAV, FLAC, MP3, OGG, AIFF, M4A).",
        },
        "ExportConfig": {
            "name": "ExportConfig",
            "kind": "export_config",
            "category": "config",
            "tags": ["export", "config", "sample-rate", "bit-depth", "dither"],
            "presets": format_values,
            "parameters": _param_meta(ExportConfig),
            "description": _first_doc(ExportConfig),
        },
        "ExportMetadata": {
            "name": "ExportMetadata",
            "kind": "export_metadata",
            "category": "metadata",
            "tags": ["export", "metadata", "tags", "id3", "vorbis"],
            "presets": metadata_keys,
            "allowed_keys": metadata_keys,
            "parameters": _param_meta(ExportMetadata),
            "description": _first_doc(ExportMetadata),
        },
        "export_buffer": {
            "name": "export_buffer",
            "kind": "export_function",
            "category": "export",
            "tags": ["export", "audio", "write", *format_values],
            "presets": format_values,
            "parameters": _param_meta(export_buffer),
            "description": _first_doc(export_buffer),
        },
        "read_audio_metadata": {
            "name": "read_audio_metadata",
            "kind": "export_function",
            "category": "metadata",
            "tags": ["export", "metadata", "read", "tags"],
            "presets": metadata_keys,
            "parameters": _param_meta(read_audio_metadata),
            "description": _first_doc(read_audio_metadata),
        },
        "DitherMode": {
            "name": "DitherMode",
            "kind": "dither_mode",
            "category": "dither",
            "tags": ["dither", "tpdf", "noise-shaping", "quantization", "pcm"],
            "presets": dither_modes,
            "supported_pcm_subtypes": dict(sorted(_SUBTYPE_BIT_DEPTHS.items())),
            "float_subtypes": sorted(_FLOAT_SUBTYPES),
            "parameters": [],
            "description": "Supported dithering modes (none, auto, tpdf, noise_shaped) and PCM subtype bit depths.",
        },
        "apply_dither": {
            "name": "apply_dither",
            "kind": "dither_function",
            "category": "dither",
            "tags": ["dither", "tpdf", "noise-shaping", "quantization"],
            "presets": dither_modes,
            "parameters": _param_meta(apply_dither),
            "description": _first_doc(apply_dither),
        },
        "dither_for_subtype": {
            "name": "dither_for_subtype",
            "kind": "dither_function",
            "category": "dither",
            "tags": ["dither", "subtype", "pcm", "quantization"],
            "presets": sorted(_SUBTYPE_BIT_DEPTHS),
            "parameters": _param_meta(dither_for_subtype),
            "description": _first_doc(dither_for_subtype),
        },
        "ExportWildcards": {
            "name": "ExportWildcards",
            "kind": "export_wildcards",
            "category": "wildcards",
            "tags": ["export", "wildcards", "filename", "template"],
            "presets": sorted(ALLOWED_WILDCARDS),
            "allowed_wildcards": sorted(ALLOWED_WILDCARDS),
            "parameters": [],
            "description": "Supported export filename wildcard tokens ($project, $track, $bus, $region, $variant, $tempo, $date, $format, $samplerate, $bitdepth).",
        },
    }

    if query:
        entries = {k: v for k, v in entries.items() if _matches(v, query)}
    return entries


@dataclass(frozen=True)
class SubsystemSpec:
    """Typed specification for a high-level DAW subsystem with verified symbol refs."""

    name: str
    category: str
    tags: tuple[str, ...]
    symbol_refs: tuple[tuple[str, str], ...]
    description: str
    presets: tuple[str, ...] = ()

    def to_entry(self) -> dict[str, Any]:
        symbols = [
            f"{mod_path}.{attr_path}" for mod_path, attr_path in self.symbol_refs
        ]
        return {
            "name": self.name,
            "kind": "subsystem",
            "category": self.category,
            "tags": list(self.tags),
            "presets": list(self.presets),
            "symbols": symbols,
            "parameters": [],
            "description": self.description,
        }


def subsystem_catalog(query: str | None = None) -> dict[str, dict[str, Any]]:
    """Return structured metadata for high-level DAW subsystems and workflows."""
    from vibewhl.fx.master import DELIVERY_PRESETS

    specs: tuple[SubsystemSpec, ...] = (
        SubsystemSpec(
            name="streaming_io",
            category="io",
            tags=("streaming", "chunked", "io", "memory", "soundfile"),
            symbol_refs=(
                ("vibewhl.core.stream", "AudioStreamReader"),
                ("vibewhl.core.stream", "AudioStreamWriter"),
                ("vibewhl.core.stream", "read_audio_file"),
            ),
            description="Chunked streaming audio file reader, writer, and out-of-core FX processor.",
        ),
        SubsystemSpec(
            name="track_freeze",
            category="workflow",
            tags=("freeze", "bounce", "cache", "in-place", "session"),
            symbol_refs=(
                ("vibewhl.assembly", "Session.freeze_track"),
                ("vibewhl.assembly", "Session.freeze_tracks"),
                ("vibewhl.assembly", "Session.unfreeze_track"),
                ("vibewhl.assembly", "Session.bounce_track"),
                ("vibewhl.assembly", "Session.bounce_in_place"),
            ),
            description="Content-addressed track freeze caching, topological trigger ordering, and bounce-in-place.",
        ),
        SubsystemSpec(
            name="transcription",
            category="analysis",
            tags=("transcription", "audio-to-midi", "pitch", "onset", "midi"),
            symbol_refs=(
                ("vibewhl.core.transcription", "audio_to_midi"),
                ("vibewhl.core.transcription", "extract_groove"),
                ("vibewhl.core.transcription", "extract_groove_from_audio"),
            ),
            description="Audio-to-MIDI note, melody, groove, and drum onset transcription.",
        ),
        SubsystemSpec(
            name="score_and_dawproject",
            category="interchange",
            tags=(
                "dawproject",
                "musicxml",
                "score",
                "interchange",
                "export",
                "import",
            ),
            presets=("dawproject", "musicxml", "abc", "midi"),
            symbol_refs=(
                ("vibewhl.assembly", "export_dawproject"),
                ("vibewhl.assembly", "import_dawproject"),
                ("vibewhl.core.score_io", "export_musicxml"),
                ("vibewhl.core.score_io", "import_musicxml"),
                ("vibewhl.core.score_io", "export_score"),
                ("vibewhl.core.score_io", "import_score"),
            ),
            description="DAWproject (.dawproject) and MusicXML/ABC/MIDI score import/export interchange.",
        ),
        SubsystemSpec(
            name="elastic_warp",
            category="audio",
            tags=(
                "warp",
                "elastic",
                "time-stretch",
                "pitch-shift",
                "formant",
                "tempo-sync",
            ),
            presets=("beats", "seconds"),
            symbol_refs=(
                ("vibewhl.core.playlist", "AudioClip"),
                ("vibewhl.core.warp", "WarpMarker"),
                ("vibewhl.core.warp", "time_stretch_buffer"),
                ("vibewhl.core.warp", "pitch_shift_buffer"),
                ("vibewhl.core.warp", "apply_warp_markers"),
            ),
            description="Elastic audio time-stretching, beat warp markers, tempo sync, and formant-preserving pitch shifting.",
        ),
        SubsystemSpec(
            name="hook_registries",
            category="architecture",
            tags=("hooks", "registry", "lazy", "plugins", "architecture"),
            presets=("fx", "instruments", "assets"),
            symbol_refs=(
                ("vibewhl.core._hooks", "register_hook_bootstrapper"),
                ("vibewhl.core._hooks", "register_stream_reader_handlers"),
                ("vibewhl.core._hooks", "register_export_handler"),
                ("vibewhl.core._hooks", "register_audio_to_midi_handler"),
                ("vibewhl.core._hooks", "register_asset_resolver_handlers"),
            ),
            description="Lazy on-demand cross-layer hook registries decoupling Layer 1 core from Layer 2/3 implementations.",
        ),
        SubsystemSpec(
            name="delivery_presets",
            category="mastering",
            tags=(
                "delivery",
                "loudness",
                "lufs",
                "true-peak",
                "mastering",
                "variants",
            ),
            presets=tuple(sorted(DELIVERY_PRESETS)),
            symbol_refs=(
                ("vibewhl.fx.master", "DeliveryPreset"),
                ("vibewhl.fx.master", "DELIVERY_PRESETS"),
                ("vibewhl.fx.master", "resolve_delivery_preset"),
                ("vibewhl.assembly", "MixVariant"),
            ),
            description="Platform delivery loudness presets (Spotify, Apple Music, YouTube, Club, EBU R128, ATSC A/85, Podcast, CD) and atomic MixVariant renders.",
        ),
        SubsystemSpec(
            name="comping",
            category="workflow",
            tags=("comping", "takes", "take-lane", "crossfade", "playlist"),
            symbol_refs=(
                ("vibewhl.core.comping", "TakeLane"),
                ("vibewhl.core.comping", "CompRegion"),
            ),
            description="Non-destructive multi-take comping lanes with equal-power boundary crossfades.",
        ),
        SubsystemSpec(
            name="multiout_routing",
            category="routing",
            tags=("multiout", "routing", "buses", "drums", "instrument-rack"),
            symbol_refs=(
                ("vibewhl.instruments", "DrumKit.set_pad"),
                ("vibewhl.instruments", "InstrumentRack"),
                ("vibewhl.instruments", "RackLayer"),
            ),
            description="Per-pad and per-layer multi-out bus routing with track channel-strip and send parity.",
        ),
        SubsystemSpec(
            name="musical_analysis",
            category="analysis",
            tags=("musical", "bpm", "key", "chords", "beats", "onsets", "analysis"),
            presets=("full", "summary", "none"),
            symbol_refs=(
                ("vibewhl.core.musical_analysis", "analyze_musical"),
                ("vibewhl.core.musical_analysis", "MusicalAnalysisReport"),
                ("vibewhl.core.musical_analysis", "detect_tempo"),
                ("vibewhl.core.musical_analysis", "detect_key"),
                ("vibewhl.core.musical_analysis", "detect_onsets"),
            ),
            description="Offline BPM, key, beat, onset, and chord progression analysis with compact JSON serialization.",
        ),
        SubsystemSpec(
            name="stereo_pan_modes",
            category="mixing",
            tags=("pan", "stereo", "dual-pan", "pan-law", "balance", "mixing"),
            presets=("balance", "stereo", "dual"),
            symbol_refs=(
                ("vibewhl.core.buffer", "PanMode"),
                ("vibewhl.core.buffer", "PanLaw"),
                ("vibewhl.core.buffer", "apply_stereo_pan_array"),
                ("vibewhl.core.buffer", "validate_pan_mode"),
                ("vibewhl.core.buffer", "validate_pan_law"),
            ),
            description="Balance, stereo combined, and independent dual L/R pan modes with selectable pan laws and pan_l/pan_r automation.",
        ),
        SubsystemSpec(
            name="per_note_expression",
            category="midi",
            tags=("mpe", "expression", "per-note", "pitch", "timbre", "pressure"),
            symbol_refs=(
                ("vibewhl.theory", "NoteEvent"),
                ("vibewhl.theory", "NoteExpression"),
                ("vibewhl.core.modulation", "ExpressionModulator"),
            ),
            description="Per-note expression envelopes (pitch, timbre, pressure, gain, pan) and ExpressionModulator routing.",
        ),
        SubsystemSpec(
            name="stem_separation",
            category="analysis",
            tags=("stems", "separation", "drums", "bass", "vocals", "hpss"),
            presets=("2stem", "4stem"),
            symbol_refs=(
                ("vibewhl.core.stems", "separate_stems"),
                ("vibewhl.core.stems", "StemSeparationResult"),
                ("vibewhl.core.stems", "StemSeparationBackend"),
                ("vibewhl.core.stems", "register_stem_backend"),
                ("vibewhl.core.stems", "analyze_drum_transients"),
            ),
            description="Deterministic offline stem separation (2-stem and 4-stem) and drum transient classification.",
        ),
        SubsystemSpec(
            name="drum_replacement",
            category="workflow",
            tags=("drums", "replacement", "trigger", "transients", "session"),
            symbol_refs=(
                ("vibewhl.assembly.drum_replace", "replace_drums"),
                ("vibewhl.assembly.drum_replace", "replace_session_drums"),
                ("vibewhl.assembly.drum_replace", "separate_session_stems"),
                ("vibewhl.assembly.drum_replace", "DrumReplaceResult"),
            ),
            description="Transient-driven drum replacement, augmenting, and session stem separation workflows.",
        ),
        SubsystemSpec(
            name="asset_bundle",
            category="workflow",
            tags=("assets", "bundle", "collect", "relink", "portable", "manifest"),
            symbol_refs=(
                ("vibewhl.assembly.asset_bundle", "collect_session_assets"),
                ("vibewhl.assembly.asset_bundle", "discover_session_assets"),
                ("vibewhl.assembly.asset_bundle", "relink_session_assets"),
            ),
            description="Portable session asset bundling, SHA-256 manifest generation, and deterministic asset relinking.",
        ),
        SubsystemSpec(
            name="render_queue",
            category="workflow",
            tags=("render", "queue", "batch", "parallel", "jobs"),
            symbol_refs=(
                ("vibewhl.assembly.render_queue", "RenderQueue"),
                ("vibewhl.assembly.render_queue", "RenderJob"),
                ("vibewhl.assembly.render_queue", "RenderJobResult"),
                ("vibewhl.assembly.render_queue", "RenderQueueSummary"),
            ),
            description="Batch render queue orchestration with per-job progress, error isolation, and summary reporting.",
        ),
        SubsystemSpec(
            name="session_monitor",
            category="mixing",
            tags=("monitor", "control-room", "reference", "ab", "dim", "mono"),
            symbol_refs=(
                ("vibewhl.assembly", "ControlRoomConfig"),
                ("vibewhl.assembly", "ReferenceABResult"),
                ("vibewhl.assembly", "Session.set_control_room"),
                ("vibewhl.assembly", "Session.set_reference"),
                ("vibewhl.assembly", "Session.compare_ab"),
            ),
            description="Control Room monitoring (dim, mono, monitor FX) and loudness-matched A/B reference comparison.",
        ),
    )

    entries: dict[str, dict[str, Any]] = {spec.name: spec.to_entry() for spec in specs}

    if query:
        entries = {k: v for k, v in entries.items() if _matches(v, query)}
    return entries


class CatalogRegistry:
    """Unified registry aggregating all vibewhl discovery catalogs and their emitted kinds."""

    GROUP_NAMES: ClassVar[tuple[str, ...]] = (
        "instruments",
        "effects",
        "midi_fx",
        "export",
        "subsystems",
    )

    GROUP_ALIASES: ClassVar[dict[str, str]] = {
        "instrument": "instruments",
        "instruments": "instruments",
        "effect": "effects",
        "effects": "effects",
        "midi_fx": "midi_fx",
        "export": "export",
        "subsystem": "subsystems",
        "subsystems": "subsystems",
    }

    GROUP_ENTRY_KINDS: ClassVar[dict[str, tuple[str, ...]]] = {
        "instruments": ("instrument", "generator"),
        "effects": CATALOG_EFFECT_KINDS,
        "midi_fx": ("midi_fx_stage",),
        "export": (
            "export_format",
            "export_config",
            "export_metadata",
            "export_function",
            "export_wildcards",
            "dither_mode",
            "dither_function",
        ),
        "subsystems": ("subsystem",),
    }

    def valid_kinds(self) -> tuple[str, ...]:
        """Return every valid `--kind` filter value (groups, aliases, and emitted entry kinds)."""
        ordered: list[str] = ["all"]
        for alias in self.GROUP_ALIASES:
            if alias not in ordered:
                ordered.append(alias)
        for kinds in self.GROUP_ENTRY_KINDS.values():
            for kind in kinds:
                if kind not in ordered:
                    ordered.append(kind)
        return tuple(ordered)

    def query(
        self,
        query: str | None = None,
        *,
        kind: str = "all",
        include_standalone: bool = False,
        include_deprecated: bool = False,
    ) -> dict[str, dict[str, dict[str, Any]]]:
        """Query all or selected catalog groups, filtering by concrete entry `kind` when requested."""
        kind_norm = kind.strip().lower()
        valid = self.valid_kinds()
        if kind_norm not in valid:
            raise ValueError(
                f"Invalid catalog kind {kind!r}. Valid kinds: {', '.join(valid)}"
            )

        target_group = self.GROUP_ALIASES.get(kind_norm)
        concrete_kind_group: str | None = None
        if kind_norm != "all" and target_group is None:
            for grp, kinds in self.GROUP_ENTRY_KINDS.items():
                if kind_norm in kinds:
                    concrete_kind_group = grp
                    break

        def _want(group: str) -> bool:
            if kind_norm == "all":
                return True
            if target_group is not None:
                return group == target_group
            return group == concrete_kind_group

        need_standalone = include_standalone or kind_norm == "standalone"
        need_deprecated = include_deprecated or kind_norm == "channel_chain_preset"

        out: dict[str, dict[str, dict[str, Any]]] = {
            "instruments": instrument_catalog(query) if _want("instruments") else {},
            "effects": (
                effect_catalog(
                    query,
                    include_standalone=need_standalone,
                    include_deprecated=need_deprecated,
                )
                if _want("effects")
                else {}
            ),
            "midi_fx": midi_fx_catalog(query) if _want("midi_fx") else {},
            "export": export_catalog(query) if _want("export") else {},
            "subsystems": subsystem_catalog(query) if _want("subsystems") else {},
        }

        if concrete_kind_group is not None:
            out[concrete_kind_group] = {
                k: v
                for k, v in out[concrete_kind_group].items()
                if str(v.get("kind", "")).lower() == kind_norm
            }

        return out


_DEFAULT_CATALOG_REGISTRY = CatalogRegistry()


def get_catalog_registry() -> CatalogRegistry:
    """Return the global :class:`CatalogRegistry` singleton."""
    return _DEFAULT_CATALOG_REGISTRY


def studio_catalog(
    query: str | None = None,
    *,
    domain: str | None = None,
    user_preset_dirs: list[str] | tuple[str, ...] | None = None,
) -> list[dict[str, Any]]:
    """Unified normalized browser across instruments, effects, MIDI FX, soundbanks, modulators, and user presets."""
    from pathlib import Path

    valid_domains = {
        "instrument",
        "effect",
        "midi_fx",
        "soundbank",
        "modulator",
        "preset",
    }
    dom_filter = (
        domain.strip().lower() if isinstance(domain, str) and domain.strip() else None
    )
    if dom_filter is not None and dom_filter not in valid_domains:
        from vibewhl.core.errors import ParameterValidationError

        raise ParameterValidationError(
            f"Unknown studio_catalog domain {domain!r}. Valid: {sorted(valid_domains)}"
        )

    items: list[dict[str, Any]] = []
    q = query.strip().lower() if isinstance(query, str) and query.strip() else None

    if dom_filter in (None, "instrument"):
        for name, meta in instrument_catalog(query=query).items():
            items.append(
                {
                    "domain": "instrument",
                    "name": name,
                    "category": str(meta.get("category", "instrument")),
                    "tags": list(meta.get("tags", [])),
                    "description": str(meta.get("description", "")),
                    "presets": list(meta.get("presets", [])),
                    "source": "builtin",
                }
            )
    if dom_filter in (None, "effect"):
        for name, meta in effect_catalog(query=query).items():
            items.append(
                {
                    "domain": "effect",
                    "name": name,
                    "category": str(meta.get("category", "effect")),
                    "tags": list(meta.get("tags", [])),
                    "description": str(meta.get("description", "")),
                    "source": "builtin",
                }
            )
    if dom_filter in (None, "midi_fx"):
        for name, meta in midi_fx_catalog(query=query).items():
            items.append(
                {
                    "domain": "midi_fx",
                    "name": name,
                    "category": str(meta.get("category", "midi_fx")),
                    "tags": list(meta.get("tags", [])),
                    "description": str(meta.get("description", "")),
                    "source": "builtin",
                }
            )
    if dom_filter in (None, "soundbank"):
        for name, meta in soundbank_catalog(query=query).items():
            items.append(
                {
                    "domain": "soundbank",
                    "name": name,
                    "category": str(meta.get("category", "soundbank")),
                    "tags": [str(meta.get("tier", "")), str(meta.get("kind", ""))],
                    "description": str(meta.get("description", "")),
                    "source": "soundbank",
                }
            )
    if dom_filter in (None, "modulator"):
        for name, meta in modulator_catalog(query=query).items():
            items.append(
                {
                    "domain": "modulator",
                    "name": name,
                    "category": str(meta.get("category", "modulator")),
                    "tags": list(meta.get("tags", [])),
                    "description": str(meta.get("description", "")),
                    "source": "builtin",
                }
            )
    if dom_filter in (None, "preset") and user_preset_dirs:
        from vibewhl.core.presets import load_preset

        for dir_path in user_preset_dirs:
            root = Path(dir_path)
            if not root.is_dir():
                continue
            for fp in sorted(root.rglob("*.json")):
                try:
                    p = load_preset(fp)
                except Exception:  # noqa: BLE001, S112 - skip invalid non-preset JSON files
                    continue
                entry = {
                    "domain": "preset",
                    "name": p.name,
                    "category": str(p.kind),
                    "tags": list(p.tags),
                    "description": f"User {p.kind} preset at {fp}",
                    "source": str(fp),
                }
                if q is None or _matches(entry, q):
                    items.append(entry)

    return items
