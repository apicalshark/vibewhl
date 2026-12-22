"""Agent-facing discovery catalogs: `instrument_catalog()` / `effect_catalog()`.

Read-only introspection (ADR 0008): structured metadata derived from the live
registries and Python signatures. Parameter *ranges* are emitted as ``None``
where upstream code does not declare them -- never invented.
"""

from __future__ import annotations

import inspect
import re
from typing import Any

_LITERAL_RE = re.compile(r"Literal\[(.+)\]")


def _param_meta(fn: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return out
    for name, param in sig.parameters.items():
        if name in ("self", "cls"):
            continue
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        ann = "" if param.annotation is inspect.Parameter.empty else str(param.annotation)
        choices: list[str] | None = None
        m = _LITERAL_RE.search(ann)
        if m:
            choices = [c.strip().strip("'\"") for c in m.group(1).split(",")]
        required = param.default is inspect.Parameter.empty
        default: Any = None if required else param.default
        if callable(default) and not isinstance(default, (str, int, float, bool, type(None))):
            default = f"<{getattr(default, '__name__', type(default).__name__)}>"
        out.append(
            {
                "name": name,
                "annotation": ann or None,
                "default": default,
                "required": required,
                "range": None,
                "choices": choices,
            }
        )
    return out


def _matches(entry: dict[str, Any], query: str) -> bool:
    q = query.lower()
    hay = " ".join(
        [
            str(entry.get("name", "")),
            " ".join(str(t) for t in entry.get("tags", [])),
            " ".join(str(p) for p in entry.get("presets", [])),
            str(entry.get("category", "")),
            str(entry.get("description", "")),
        ]
    ).lower()
    return q in hay


def instrument_catalog(query: str | None = None) -> dict[str, dict[str, Any]]:
    """Return structured metadata for every built-in instrument engine, keyed by engine name."""
    from vibewhl.assets import SFZ_BANK_REGISTRY, SOUNDFONT_REGISTRY, list_starter_sfz
    from vibewhl.instruments.drum_kit import DRUM_PRESETS, DrumKit
    from vibewhl.instruments.faust_sfx import SFX, SFX_PRESETS
    from vibewhl.instruments.faust_synths import SYNTH_PRESETS, Synth
    from vibewhl.instruments.foley import FOLEY_PRESETS, render_foley
    from vibewhl.instruments.parameterized_synths import (
        FM_PRESETS,
        ORGAN_PRESETS,
        SUBTRACTIVE_PRESETS,
        DrawbarOrgan,
        FMSynth,
        SubtractiveSynth,
    )
    from vibewhl.instruments.sample_library import (
        list_sample_categories,
        list_wavetables,
    )
    from vibewhl.instruments.sampler import BeatSlicer, SampleInstrument
    from vibewhl.instruments.sfz import SFZInstrument
    from vibewhl.instruments.soundfont import SoundFont
    from vibewhl.instruments.studio import StudioBundle
    from vibewhl.instruments.wavetable import WavetableSynth

    drum_tags = sorted({t for meta in DRUM_PRESETS.values() for t in (meta.tags or ())})
    _studio_helpers = {"load_sfz", "list_sfz_patches", "resolve_sfz_patch", "find_sfz_patch", "get_sfz_patch"}
    studio_methods = sorted(
        m for m in dir(StudioBundle) if not m.startswith("_") and m not in _studio_helpers
    )
    entries: dict[str, dict[str, Any]] = {
        "Synth": {
            "name": "Synth",
            "kind": "instrument",
            "engine": "faust",
            "category": "synth",
            "tags": ["faust", "polyphonic", "synth"],
            "presets": sorted(SYNTH_PRESETS),
            "parameters": _param_meta(Synth.__init__),
            "render_parameters": _param_meta(Synth.render),
            "render_kind": "notes",
            "description": "Polyphonic Faust synthesizer (preset DSP or custom dsp_code).",
        },
        "SubtractiveSynth": {
            "name": "SubtractiveSynth",
            "kind": "instrument",
            "engine": "faust",
            "category": "synth",
            "tags": ["faust", "polyphonic", "synth", "subtractive", "analog"],
            "presets": sorted(SUBTRACTIVE_PRESETS),
            "parameters": _param_meta(SubtractiveSynth.__init__),
            "render_parameters": _param_meta(SubtractiveSynth.render),
            "render_kind": "notes",
            "description": "Parameterized dual-oscillator + sub + noise analog subtractive Faust synthesizer with multi-mode filter and modulation matrix.",
        },
        "FMSynth": {
            "name": "FMSynth",
            "kind": "instrument",
            "engine": "faust",
            "category": "synth",
            "tags": ["faust", "polyphonic", "synth", "fm", "4op"],
            "presets": sorted(FM_PRESETS),
            "parameters": _param_meta(FMSynth.__init__),
            "render_parameters": _param_meta(FMSynth.render),
            "render_kind": "notes",
            "description": "Parameterized 4-operator phase-modulation FM Faust synthesizer with 8 routing algorithms and modulation matrix.",
        },
        "DrawbarOrgan": {
            "name": "DrawbarOrgan",
            "kind": "instrument",
            "engine": "faust",
            "category": "organ",
            "tags": ["faust", "polyphonic", "organ", "drawbar", "tonewheel"],
            "presets": sorted(ORGAN_PRESETS),
            "parameters": _param_meta(DrawbarOrgan.__init__),
            "render_parameters": _param_meta(DrawbarOrgan.render),
            "render_kind": "notes",
            "description": "Parameterized 9-drawbar tonewheel organ Faust synthesizer with key click, 2nd/3rd percussion, vibrato/chorus, and rotary speaker.",
        },
        "SoundFont": {
            "name": "SoundFont",
            "kind": "instrument",
            "engine": "sf2",
            "category": "soundfont",
            "tags": ["sf2", "soundfont", "gm"],
            "presets": sorted(SOUNDFONT_REGISTRY),
            "parameters": _param_meta(SoundFont.__init__),
            "render_parameters": _param_meta(SoundFont.render),
            "render_kind": "notes",
            "description": "General MIDI SF2 playback (vendored meltysynth / optional fluidsynth).",
        },
        "SFZInstrument": {
            "name": "SFZInstrument",
            "kind": "instrument",
            "engine": "sfz",
            "category": "sfz",
            "tags": ["sfz", "multi-sample"],
            "presets": sorted(list_starter_sfz()),
            "banks": sorted(SFZ_BANK_REGISTRY),
            "parameters": _param_meta(SFZInstrument.__init__),
            "render_parameters": _param_meta(SFZInstrument.render),
            "render_kind": "notes",
            "description": "Pure-Python multi-sample SFZ playback.",
        },
        "DrumKit": {
            "name": "DrumKit",
            "kind": "instrument",
            "engine": "procedural",
            "category": "drums",
            "tags": ["drums", *drum_tags],
            "presets": sorted(DRUM_PRESETS),
            "parameters": _param_meta(DrumKit.__init__),
            "render_parameters": _param_meta(DrumKit.render),
            "render_kind": "notes",
            "description": "Multi-pad procedural/bundled drum kit keyed by MIDI note.",
        },
        "SampleInstrument": {
            "name": "SampleInstrument",
            "kind": "instrument",
            "engine": "sampler",
            "category": "sampler",
            "tags": ["sampler", "sample"],
            "presets": [],
            "sample_categories": list_sample_categories(),
            "parameters": _param_meta(SampleInstrument.__init__),
            "render_parameters": _param_meta(SampleInstrument.render),
            "render_kind": "notes",
            "description": "Pitched, trimmable, loopable sample playback.",
        },
        "BeatSlicer": {
            "name": "BeatSlicer",
            "kind": "instrument",
            "engine": "sampler",
            "category": "sampler",
            "tags": ["slicer", "sample", "loop"],
            "presets": [],
            "sample_categories": list_sample_categories(),
            "parameters": _param_meta(BeatSlicer.__init__),
            "render_parameters": _param_meta(BeatSlicer.render),
            "render_kind": "notes",
            "description": "Chops a loop into slices triggered by successive MIDI notes.",
        },
        "WavetableSynth": {
            "name": "WavetableSynth",
            "kind": "instrument",
            "engine": "wavetable",
            "category": "synth",
            "tags": ["wavetable", "synth"],
            "presets": list_wavetables(),
            "parameters": _param_meta(WavetableSynth.__init__),
            "render_parameters": _param_meta(WavetableSynth.render),
            "render_kind": "notes",
            "description": "Polyphonic mipmap wavetable synth with dual-table morph.",
        },
        "SFX": {
            "name": "SFX",
            "kind": "instrument",
            "engine": "faust",
            "category": "sfx",
            "tags": ["faust", "one-shot", "sfx"],
            "presets": sorted(SFX_PRESETS),
            "parameters": _param_meta(SFX.render),
            "render_parameters": _param_meta(SFX.render),
            "render_kind": "one_shot",
            "description": "Procedural Faust one-shot SFX (risers, impacts, drops).",
        },
        "Foley": {
            "name": "Foley",
            "kind": "instrument",
            "engine": "procedural",
            "category": "foley",
            "tags": ["one-shot", "foley"],
            "presets": sorted(FOLEY_PRESETS),
            "parameters": [],
            "render_parameters": _param_meta(render_foley),
            "render_kind": "one_shot",
            "description": "Procedural cartoon/foley one-shots via render_foley(kind).",
        },
        "StudioBundle": {
            "name": "StudioBundle",
            "kind": "instrument",
            "engine": "sf2",
            "category": "studio",
            "tags": ["sf2", "studio", "cinematic"],
            "presets": studio_methods,
            "parameters": _param_meta(StudioBundle.__init__),
            "render_parameters": [],
            "render_kind": "named_methods",
            "description": "Dry studio/cinematic SF2 & SFZ instruments (named methods; pair with FXChain/configure_genre_console).",
        },
    }
    if query:
        entries = {k: v for k, v in entries.items() if _matches(v, query)}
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
    "optical_leveler": ("dynamics", ["compressor", "limiter", "optical", "program-dependent"]),
    "multiband_saturator": ("distortion", ["multiband", "saturation", "crossover", "oversampling"]),
    "shimmer_reverb": ("reverb", ["reverb", "shimmer", "supermassive", "pitch-shifted"]),
    "supermassive_reverb": ("reverb", ["reverb", "supermassive", "shimmer"]),
    "transient_shaper": ("dynamics", ["transient", "attack", "sustain"]),
    "parallel": ("routing", ["parallel", "split", "patcher"]),
}


def effect_catalog(query: str | None = None) -> dict[str, dict[str, Any]]:
    """Return structured metadata for every FXChain stage, keyed by stage method name."""
    from vibewhl.fx.chain import FXChain
    from vibewhl.fx.console import console_strip
    from vibewhl.fx.dynamics import optical_leveler
    from vibewhl.fx.master import MASTER_LOOKS, MasterLook, master_bus
    from vibewhl.fx.reverb import (
        convolve_reverb,
        generate_ir,
        shimmer_reverb,
        supermassive_reverb,
    )
    from vibewhl.fx.routing import (
        dynamic_vocal_pocket,
        parallel_saturate,
        sidechain_duck,
    )
    from vibewhl.fx.saturation import multiband_saturator
    from vibewhl.fx.studio_chains import transient_shaper

    entries: dict[str, dict[str, Any]] = {}
    skip = {
        "add_plugin",
        "add_stage",
        "process",
        "stages",
        "add_parallel",
        "split_parallel",
        "add_param_modulation",
        "automate_param",
        "configure_stage",
        "get_stage",
        "modulate",
        "modulate_param",
        "set_enabled",
        "set_mix",
        "set_stage",
        "set_stage_enabled",
        "set_stage_mix",
        "set_stage_param",
    }
    for name in sorted(dir(FXChain)):
        if name.startswith("_") or name in skip:
            continue
        fn = getattr(FXChain, name)
        if not callable(fn):
            continue
        category, tags = _EFFECT_TAGS.get(name, ("utility", []))
        doc = (inspect.getdoc(fn) or "").splitlines()
        entries[name] = {
            "name": name,
            "kind": "fx_chain_stage",
            "category": category,
            "tags": tags,
            "presets": [],
            "parameters": _param_meta(fn),
            "render_parameters": _param_meta(fn),
            "description": doc[0] if doc else "",
        }
    extras: list[tuple[str, str, Any]] = [
        ("master_bus", "mastering", master_bus),
        ("transient_shaper", "dynamics", transient_shaper),
        ("sidechain_duck", "routing", sidechain_duck),
        ("parallel_saturate", "routing", parallel_saturate),
        ("dynamic_vocal_pocket", "routing", dynamic_vocal_pocket),
        ("console_strip", "channel-strip", console_strip),
        ("optical_leveler", "dynamics", optical_leveler),
        ("multiband_saturator", "distortion", multiband_saturator),
        ("convolve_reverb", "reverb", convolve_reverb),
        ("generate_ir", "reverb", generate_ir),
        ("shimmer_reverb", "reverb", shimmer_reverb),
        ("supermassive_reverb", "reverb", supermassive_reverb),
    ]
    for name, category, fn in extras:
        doc = (inspect.getdoc(fn) or "").splitlines()
        key = f"standalone:{name}" if name in entries else name
        entries[key] = {
            "name": key,
            "kind": "standalone",
            "category": category,
            "tags": [category],
            "presets": [],
            "parameters": _param_meta(fn),
            "render_parameters": _param_meta(fn),
            "description": doc[0] if doc else "",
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
