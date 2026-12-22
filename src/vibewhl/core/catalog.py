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


def _stage_param_meta(fn: Any, desc: Any) -> list[dict[str, Any]]:
    raw = _param_meta(fn)
    out: list[dict[str, Any]] = []
    for item in raw:
        pname = item["name"]
        if pname in ("enabled", "stage_mix"):
            continue
        if pname == "mix" and not desc.has_internal_mix and desc.name != "parallel":
            continue
        if pname in desc.param_ranges:
            item["range"] = desc.param_ranges[pname]
        out.append(item)
    return out


def effect_catalog(query: str | None = None) -> dict[str, dict[str, Any]]:
    """Return structured metadata for every registered FXChain stage and studio chain builder."""
    from vibewhl.fx.chain import FX_STAGE_REGISTRY, FXChain
    from vibewhl.fx.master import MASTER_LOOKS, MasterLook
    from vibewhl.fx.reverb import generate_ir
    from vibewhl.fx.studio_chains import (
        CHANNEL_CHAIN_PRESETS,
        GOAL_KNOB_NAMES,
        get_channel_chain,
        goal_knob,
    )

    entries: dict[str, dict[str, Any]] = {}
    for name in sorted(FX_STAGE_REGISTRY):
        desc = FX_STAGE_REGISTRY[name]
        fn = getattr(FXChain, name)
        params = _stage_param_meta(fn, desc)
        presets = list(desc.presets)
        if name == "master_bus" and not presets:
            presets = sorted(MASTER_LOOKS)
        entries[name] = {
            "name": name,
            "kind": "fx_chain_stage",
            "category": desc.category,
            "tags": list(desc.tags),
            "presets": presets,
            "parameters": params,
            "render_parameters": params,
            "description": desc.description,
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
    entries["get_channel_chain"] = {
        "name": "get_channel_chain",
        "kind": "studio_chain_builder",
        "category": "channel-strip",
        "tags": ["channel-strip", "preset", "studio-chain"],
        "presets": sorted(CHANNEL_CHAIN_PRESETS),
        "parameters": _param_meta(get_channel_chain),
        "render_parameters": [],
        "description": "Named anti-harshness channel/bus FXChain preset builder.",
    }
    entries["generate_ir"] = {
        "name": "generate_ir",
        "kind": "utility",
        "category": "reverb",
        "tags": ["reverb", "ir", "convolution"],
        "presets": [],
        "parameters": _param_meta(generate_ir),
        "render_parameters": [],
        "description": (inspect.getdoc(generate_ir) or "").splitlines()[0],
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
