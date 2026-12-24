"""Agent-facing discovery catalogs: `instrument_catalog()`, `effect_catalog()`, `midi_fx_catalog()`, `export_catalog()`.

Read-only introspection (ADR 0008): structured metadata derived from the live
registries, ``typing.Annotated[..., Param(...)]`` Python signatures, and static
Faust ``hslider`` parsing. Parameter *ranges* are emitted as ``None`` where
upstream code does not declare them -- never invented.
"""

from __future__ import annotations

import inspect
import re
from collections.abc import Collection
from typing import Any, ClassVar, get_args

from vibewhl.core.catalog import (
    _param_meta,
    param_meta,
)

CATALOG_EFFECT_KINDS: tuple[str, ...] = (
    "fx_chain_stage",
    "standalone",
    "studio_chain_builder",
    "channel_chain_preset",
    "track_chain_preset",
    "mastering_preset",
)

_LITERAL_RE = re.compile(r"Literal\[(.+)\]")
_FAUST_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_FAUST_LINE_COMMENT_RE = re.compile(r"//[^\n]*")
_FAUST_META_RE = re.compile(r"\[[^\]]*\]")
_FAUST_NUM = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_FAUST_HSLIDER_RE = re.compile(
    rf"\bhslider\(\s*\"([^\"]+)\"\s*,\s*({_FAUST_NUM})\s*,\s*({_FAUST_NUM})\s*,\s*({_FAUST_NUM})\s*,\s*({_FAUST_NUM})\s*\)"
)
_POLY_VOICE_PARAMS = frozenset({"freq", "gain", "gate"})


def parse_faust_hsliders(
    dsp_code: str,
    *,
    exclude: Collection[str] = (),
) -> dict[str, dict[str, float]]:
    """Statically parse Faust ``hslider`` declarations without compiling via DawDreamer."""
    cleaned = _FAUST_BLOCK_COMMENT_RE.sub("", dsp_code)
    cleaned = _FAUST_LINE_COMMENT_RE.sub("", cleaned)
    excluded = set(exclude)
    out: dict[str, dict[str, float]] = {}
    for m in _FAUST_HSLIDER_RE.finditer(cleaned):
        raw_label = m.group(1)
        short_name = _FAUST_META_RE.sub("", raw_label).strip().rsplit("/", 1)[-1]
        if not short_name or short_name in excluded:
            continue
        out[short_name] = {
            "default": float(m.group(2)),
            "min": float(m.group(3)),
            "max": float(m.group(4)),
            "step": float(m.group(5)),
        }
    return out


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
        if pname in ("enabled", "stage_mix"):
            continue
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

    specs: tuple[tuple[str, str, list[str], list[str], list[str]], ...] = (
        (
            "arpeggiator",
            "rhythm",
            ["midi", "midi_fx", "arpeggiator", "arp", "rhythm"],
            ["arp"],
            arp_modes,
        ),
        (
            "chord_generator",
            "harmony",
            ["midi", "midi_fx", "chord", "harmony"],
            ["chord"],
            chord_qualities,
        ),
        (
            "scale_quantizer",
            "pitch",
            ["midi", "midi_fx", "scale", "quantize", "pitch"],
            ["scale"],
            quantize_directions,
        ),
        (
            "velocity_processor",
            "dynamics",
            ["midi", "midi_fx", "velocity", "dynamics"],
            ["velocity"],
            [],
        ),
        (
            "note_length",
            "timing",
            ["midi", "midi_fx", "duration", "length", "timing"],
            [],
            [],
        ),
        (
            "random_probability",
            "generative",
            ["midi", "midi_fx", "probability", "random", "generative"],
            ["probability"],
            [],
        ),
        (
            "humanizer",
            "groove",
            ["midi", "midi_fx", "humanize", "timing", "groove"],
            ["humanize"],
            [],
        ),
        (
            "note_chop",
            "rhythm",
            ["midi", "midi_fx", "chop", "slice", "rhythm"],
            ["chop"],
            [],
        ),
        (
            "note_flam",
            "articulation",
            ["midi", "midi_fx", "flam", "grace", "articulation"],
            ["flam"],
            [],
        ),
        (
            "note_echo",
            "rhythm",
            ["midi", "midi_fx", "echo", "delay", "rhythm"],
            ["echo"],
            [],
        ),
        (
            "pitch_transpose",
            "pitch",
            ["midi", "midi_fx", "transpose", "pitch", "octave"],
            ["transpose"],
            out_of_range_modes,
        ),
        (
            "note_filter",
            "utility",
            ["midi", "midi_fx", "filter", "range", "channel"],
            ["filter_notes"],
            [],
        ),
        (
            "cc_mapper",
            "modulation",
            ["midi", "midi_fx", "cc", "controller", "modulation"],
            ["cc_map"],
            [],
        ),
        (
            "euclidean_generator",
            "generative",
            ["midi", "midi_fx", "euclidean", "rhythm", "generative"],
            ["euclidean"],
            [],
        ),
    )

    entries: dict[str, dict[str, Any]] = {}
    for name, category, tags, aliases, presets in specs:
        fn = getattr(MidiFXChain, name)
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


def export_catalog(query: str | None = None) -> dict[str, dict[str, Any]]:
    """Return structured metadata for audio export formats, configs, metadata tags, and dithering."""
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
    }

    if query:
        entries = {k: v for k, v in entries.items() if _matches(v, query)}
    return entries


def subsystem_catalog(query: str | None = None) -> dict[str, dict[str, Any]]:
    """Return structured metadata for high-level DAW subsystems and workflows."""
    from vibewhl.fx.master import DELIVERY_PRESETS

    entries: dict[str, dict[str, Any]] = {
        "streaming_io": {
            "name": "streaming_io",
            "kind": "subsystem",
            "category": "io",
            "tags": ["streaming", "chunked", "io", "memory", "soundfile"],
            "presets": [],
            "symbols": [
                "vibewhl.core.streaming.AudioFileReader",
                "vibewhl.core.streaming.AudioFileWriter",
                "vibewhl.core.streaming.stream_read_all",
                "vibewhl.core.streaming.stream_process_file",
            ],
            "parameters": [],
            "description": "Chunked streaming audio file reader, writer, and out-of-core FX processor.",
        },
        "track_freeze": {
            "name": "track_freeze",
            "kind": "subsystem",
            "category": "workflow",
            "tags": ["freeze", "bounce", "cache", "in-place", "session"],
            "presets": [],
            "symbols": [
                "vibewhl.assembly.Session.freeze_track",
                "vibewhl.assembly.Session.freeze_tracks",
                "vibewhl.assembly.Session.unfreeze_track",
                "vibewhl.assembly.Session.bounce_track",
                "vibewhl.assembly.Session.bounce_in_place",
            ],
            "parameters": [],
            "description": "Content-addressed track freeze caching, topological trigger ordering, and bounce-in-place.",
        },
        "transcription": {
            "name": "transcription",
            "kind": "subsystem",
            "category": "analysis",
            "tags": ["transcription", "audio-to-midi", "pitch", "onset", "midi"],
            "presets": [],
            "symbols": [
                "vibewhl.core.transcription.transcribe_audio",
                "vibewhl.core.transcription.transcribe_melody",
                "vibewhl.core.transcription.transcribe_drums",
            ],
            "parameters": [],
            "description": "Audio-to-MIDI note, melody, and drum onset transcription.",
        },
        "score_and_dawproject": {
            "name": "score_and_dawproject",
            "kind": "subsystem",
            "category": "interchange",
            "tags": [
                "dawproject",
                "musicxml",
                "score",
                "interchange",
                "export",
                "import",
            ],
            "presets": ["dawproject", "musicxml", "midi"],
            "symbols": [
                "vibewhl.assembly.export_dawproject",
                "vibewhl.assembly.import_dawproject",
                "vibewhl.core.score.export_musicxml",
                "vibewhl.core.score.import_musicxml",
            ],
            "parameters": [],
            "description": "DAWproject (.dawproject) and MusicXML/MIDI score import/export interchange.",
        },
        "elastic_warp": {
            "name": "elastic_warp",
            "kind": "subsystem",
            "category": "audio",
            "tags": [
                "warp",
                "elastic",
                "time-stretch",
                "pitch-shift",
                "formant",
                "tempo-sync",
            ],
            "presets": ["beats", "seconds"],
            "symbols": [
                "vibewhl.core.playlist.AudioClip",
                "vibewhl.core.playlist.WarpMarker",
                "vibewhl.core.dsp.time_stretch",
                "vibewhl.core.dsp.pitch_shift_audio",
            ],
            "parameters": [],
            "description": "Elastic audio time-stretching, beat warp markers, tempo sync, and formant-preserving pitch shifting.",
        },
        "hook_registries": {
            "name": "hook_registries",
            "kind": "subsystem",
            "category": "architecture",
            "tags": ["hooks", "registry", "lazy", "plugins", "architecture"],
            "presets": ["fx", "instruments", "assets"],
            "symbols": [
                "vibewhl.core._hooks.register_hook_bootstrapper",
                "vibewhl.core._hooks.register_fx_hooks",
                "vibewhl.core._hooks.register_instrument_hooks",
                "vibewhl.core._hooks.register_asset_hooks",
            ],
            "parameters": [],
            "description": "Lazy on-demand cross-layer hook registries decoupling Layer 1 core from Layer 2/3 implementations.",
        },
        "delivery_presets": {
            "name": "delivery_presets",
            "kind": "subsystem",
            "category": "mastering",
            "tags": [
                "delivery",
                "loudness",
                "lufs",
                "true-peak",
                "mastering",
                "variants",
            ],
            "presets": sorted(DELIVERY_PRESETS),
            "symbols": [
                "vibewhl.fx.master.DeliveryPreset",
                "vibewhl.fx.master.DELIVERY_PRESETS",
                "vibewhl.fx.master.resolve_delivery_preset",
                "vibewhl.assembly.MixVariant",
            ],
            "parameters": [],
            "description": "Platform delivery loudness presets (Spotify, Apple Music, YouTube, Club, EBU R128, ATSC A/85, Podcast, CD) and atomic MixVariant renders.",
        },
        "comping": {
            "name": "comping",
            "kind": "subsystem",
            "category": "workflow",
            "tags": ["comping", "takes", "take-lane", "crossfade", "playlist"],
            "presets": [],
            "symbols": [
                "vibewhl.core.comping.TakeLane",
                "vibewhl.core.comping.CompRegion",
            ],
            "parameters": [],
            "description": "Non-destructive multi-take comping lanes with equal-power boundary crossfades.",
        },
        "multiout_routing": {
            "name": "multiout_routing",
            "kind": "subsystem",
            "category": "routing",
            "tags": ["multiout", "routing", "buses", "drums", "instrument-rack"],
            "presets": [],
            "symbols": [
                "vibewhl.instruments.DrumKit.set_pad",
                "vibewhl.instruments.InstrumentRack",
                "vibewhl.instruments.RackLayer",
            ],
            "parameters": [],
            "description": "Per-pad and per-layer multi-out bus routing with track channel-strip and send parity.",
        },
        "musical_analysis": {
            "name": "musical_analysis",
            "kind": "subsystem",
            "category": "analysis",
            "tags": ["musical", "bpm", "key", "chords", "beats", "onsets", "analysis"],
            "presets": ["full", "summary", "none"],
            "symbols": [
                "vibewhl.core.musical_analysis.analyze_musical",
                "vibewhl.core.musical_analysis.MusicalAnalysisReport",
                "vibewhl.core.musical_analysis.detect_tempo",
                "vibewhl.core.musical_analysis.detect_key",
                "vibewhl.core.musical_analysis.detect_onsets",
            ],
            "parameters": [],
            "description": "Offline BPM, key, beat, onset, and chord progression analysis with compact JSON serialization.",
        },
        "stereo_pan_modes": {
            "name": "stereo_pan_modes",
            "kind": "subsystem",
            "category": "mixing",
            "tags": ["pan", "stereo", "dual-pan", "pan-law", "balance", "mixing"],
            "presets": ["balance", "stereo", "dual"],
            "symbols": [
                "vibewhl.core.buffer.PanMode",
                "vibewhl.core.buffer.PanLaw",
                "vibewhl.core.buffer.apply_stereo_pan",
                "vibewhl.core.buffer.apply_stereo_pan_array",
            ],
            "parameters": [],
            "description": "Balance, stereo combined, and independent dual L/R pan modes with selectable pan laws and pan_l/pan_r automation.",
        },
        "per_note_expression": {
            "name": "per_note_expression",
            "kind": "subsystem",
            "category": "midi",
            "tags": ["mpe", "expression", "per-note", "pitch", "timbre", "pressure"],
            "presets": [],
            "symbols": [
                "vibewhl.theory.NoteEvent",
                "vibewhl.theory.NoteExpression",
                "vibewhl.core.modulation.ExpressionModulator",
            ],
            "parameters": [],
            "description": "Per-note expression envelopes (pitch, timbre, pressure, gain, pan) and ExpressionModulator routing.",
        },
    }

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
