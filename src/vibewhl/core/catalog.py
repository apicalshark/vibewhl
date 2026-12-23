"""Agent-facing discovery catalogs: `instrument_catalog()`, `effect_catalog()`, `midi_fx_catalog()`, `export_catalog()`.

Read-only introspection (ADR 0008): structured metadata derived from the live
registries, ``typing.Annotated[..., Param(...)]`` Python signatures, and static
Faust ``hslider`` parsing. Parameter *ranges* are emitted as ``None`` where
upstream code does not declare them -- never invented.
"""

from __future__ import annotations

import contextlib
import inspect
import re
import types
from collections.abc import Collection
from dataclasses import dataclass, is_dataclass
from enum import Enum
from typing import Annotated, Any, Literal, Union, get_args, get_origin, get_type_hints

_LITERAL_RE = re.compile(r"Literal\[(.+)\]")
_FAUST_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_FAUST_LINE_COMMENT_RE = re.compile(r"//[^\n]*")
_FAUST_META_RE = re.compile(r"\[[^\]]*\]")
_FAUST_NUM = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_FAUST_HSLIDER_RE = re.compile(
    rf"\bhslider\(\s*\"([^\"]+)\"\s*,\s*({_FAUST_NUM})\s*,\s*({_FAUST_NUM})\s*,\s*({_FAUST_NUM})\s*,\s*({_FAUST_NUM})\s*\)"
)
_POLY_VOICE_PARAMS = frozenset({"freq", "gain", "gate"})


@dataclass(frozen=True)
class Param:
    """Co-located parameter metadata for ``typing.Annotated`` signatures."""

    min: float | None = None
    max: float | None = None
    unit: str | None = None
    description: str | None = None
    choices: tuple[Any, ...] | None = None
    step: float | None = None

    @property
    def range(self) -> list[float | None] | None:
        if self.min is None and self.max is None:
            return None
        return [self.min, self.max]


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


def _format_type(tp: Any) -> str:
    if tp is type(None):
        return "None"
    origin = get_origin(tp)
    if origin is Annotated:
        return _format_type(get_args(tp)[0])
    if origin in (Union, types.UnionType):
        return " | ".join(_format_type(arg) for arg in get_args(tp))
    if origin is Literal:
        return f"Literal[{', '.join(repr(arg) for arg in get_args(tp))}]"
    if isinstance(tp, type):
        return tp.__name__
    text = str(tp)
    return text.replace("typing.", "")


def _extract_literal_choices(tp: Any) -> list[Any] | None:
    origin = get_origin(tp)
    if origin is Annotated:
        return _extract_literal_choices(get_args(tp)[0])
    if origin is Literal:
        return list(get_args(tp))
    if origin in (Union, types.UnionType):
        found: list[Any] = []
        for arg in get_args(tp):
            sub = _extract_literal_choices(arg)
            if sub:
                found.extend(sub)
        return found or None
    return None


def _resolve_hints(fn: Any, sig: inspect.Signature) -> dict[str, Any]:
    unwrapped = inspect.unwrap(fn)
    if inspect.isclass(unwrapped) and not is_dataclass(unwrapped):
        unwrapped = inspect.unwrap(unwrapped.__init__)
    target = unwrapped
    with contextlib.suppress(NameError, TypeError, AttributeError, ValueError):
        return get_type_hints(target, include_extras=True)
    # Fallback: resolve individual parameter annotations so one unresolvable
    # TYPE_CHECKING forward ref does not drop Param metadata on sibling params.
    hints: dict[str, Any] = {}
    globs: dict[str, Any] = {}
    if inspect.isclass(unwrapped):
        mod = inspect.getmodule(unwrapped)
        if mod is not None:
            globs = dict(vars(mod))
        raw_anns = getattr(unwrapped, "__annotations__", {}) or {}
    else:
        globs = dict(getattr(unwrapped, "__globals__", {}) or {})
        raw_anns = {
            name: p.annotation
            for name, p in sig.parameters.items()
            if p.annotation is not inspect.Parameter.empty
        }
    localns: dict[str, Any] = {"Annotated": Annotated, "Literal": Literal, "Param": Param, "Any": Any}
    for name, raw in raw_anns.items():
        if not isinstance(raw, str):
            hints[name] = raw
            continue
        with contextlib.suppress(NameError, TypeError, AttributeError, SyntaxError, ValueError):
            hints[name] = eval(raw, globs, localns)
    return hints


def _param_meta(fn: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return out
    hints = _resolve_hints(fn, sig)
    for name, param in sig.parameters.items():
        if name in ("self", "cls"):
            continue
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        hint = hints.get(name)
        param_spec: Param | None = None
        if hint is not None and get_origin(hint) is Annotated:
            args = get_args(hint)
            base_type = args[0]
            for meta in args[1:]:
                if isinstance(meta, Param):
                    param_spec = meta
                    break
            ann = _format_type(base_type)
            choices = _extract_literal_choices(base_type)
        elif hint is not None:
            ann = _format_type(hint)
            choices = _extract_literal_choices(hint)
        else:
            ann = "" if param.annotation is inspect.Parameter.empty else str(param.annotation)
            choices = None
            m = _LITERAL_RE.search(ann)
            if m:
                choices = [c.strip().strip("'\"") for c in m.group(1).split(",")]
        if param_spec is not None and param_spec.choices is not None:
            choices = list(param_spec.choices)
        required = param.default is inspect.Parameter.empty
        default: Any = None if required else param.default
        if type(default).__name__ == "_UnsetType":
            default = None
        elif isinstance(default, Enum):
            default = default.value
        elif callable(default) and not isinstance(default, (str, int, float, bool, type(None))):
            default = f"<{getattr(default, '__name__', type(default).__name__)}>"
        elif isinstance(default, tuple):
            default = list(default)
        out.append(
            {
                "name": name,
                "annotation": ann or None,
                "default": default,
                "required": required,
                "range": param_spec.range if param_spec is not None else None,
                "unit": param_spec.unit if param_spec is not None else None,
                "description": param_spec.description if param_spec is not None else None,
                "choices": choices,
            }
        )
    return out


def _derive_capabilities(render_fn: Any | None) -> dict[str, bool]:
    params: set[str] = set()
    if render_fn is not None:
        try:
            params = set(inspect.signature(render_fn).parameters)
        except (TypeError, ValueError):
            params = set()
    return {
        "cc_events": "cc_events" in params,
        "pitch_bends": "pitch_bends" in params,
        "tuning": "tuning" in params,
        "param_automation": "param_automation" in params,
        "timeline": "timeline" in params,
    }


def _matches(entry: dict[str, Any], query: str) -> bool:
    q = query.lower()
    preset_tag_tokens = [
        str(t)
        for tags in (entry.get("preset_tags") or {}).values()
        for t in tags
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
    """Return structured metadata for every built-in instrument engine, keyed by engine name."""
    from vibewhl.assets import (
        SFZ_BANK_REGISTRY,
        SOUNDFONT_REGISTRY,
        STUDIO_SFZ_DEFAULTS,
        STUDIO_SOUNDFONT,
        list_starter_sfz,
    )
    from vibewhl.instruments.drum_kit import (
        DRUM_PRESETS,
        DesignKind,
        DrumKit,
        SfxrPreset,
        design_sound,
        render_kicker,
        render_sfxr,
    )
    from vibewhl.instruments.drumsynth import render_drumsynth
    from vibewhl.instruments.faust_sfx import SFX, SFX_PRESETS
    from vibewhl.instruments.faust_synths import SYNTH_PRESETS, Synth
    from vibewhl.instruments.faust_world import WORLD_SYNTH_PRESETS
    from vibewhl.instruments.foley import FOLEY_PRESETS, render_foley
    from vibewhl.instruments.granular import GranularSynth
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
    from vibewhl.instruments.sampler import (
        BeatSlicer,
        MultiZoneSampler,
        SampleInstrument,
    )
    from vibewhl.instruments.sfz import SFZInstrument
    from vibewhl.instruments.soundfont import SoundFont
    from vibewhl.instruments.studio import StudioBundle
    from vibewhl.instruments.wavetable import WavetableSynth

    drum_tags = sorted({t for meta in DRUM_PRESETS.values() for t in (meta.tags or ())})
    _studio_helpers = {
        "STUDIO_METHOD_ROLES",
        "load_sfz",
        "list_sfz_patches",
        "resolve_sfz_patch",
        "find_sfz_patch",
        "get_sfz_patch",
        "studio_roles",
        "load_studio_instrument",
    }
    studio_methods = sorted(
        m for m in dir(StudioBundle) if not m.startswith("_") and m not in _studio_helpers
    )
    studio_sfz_banks = sorted(k for k, spec in SFZ_BANK_REGISTRY.items() if spec.tier == "studio")
    studio_sf2_banks = sorted(k for k, spec in SOUNDFONT_REGISTRY.items() if spec.tier == "studio")
    synth_preset_params = {
        preset: parse_faust_hsliders(dsp, exclude=_POLY_VOICE_PARAMS)
        for preset, dsp in sorted(SYNTH_PRESETS.items())
    }
    sfx_preset_params = {
        preset: parse_faust_hsliders(dsp)
        for preset, dsp in sorted(SFX_PRESETS.items())
    }
    world_preset_tags = {preset: ["world"] for preset in sorted(WORLD_SYNTH_PRESETS)}

    entries: dict[str, dict[str, Any]] = {
        "Synth": {
            "name": "Synth",
            "kind": "instrument",
            "engine": "faust",
            "category": "synth",
            "tags": ["faust", "polyphonic", "synth", "world"],
            "presets": sorted(SYNTH_PRESETS),
            "preset_tags": world_preset_tags,
            "preset_parameters": synth_preset_params,
            "capabilities": _derive_capabilities(Synth.render),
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
            "capabilities": _derive_capabilities(SubtractiveSynth.render),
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
            "capabilities": _derive_capabilities(FMSynth.render),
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
            "capabilities": _derive_capabilities(DrawbarOrgan.render),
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
            "tags": ["sf2", "soundfont", "gm", "studio"],
            "presets": sorted(SOUNDFONT_REGISTRY),
            "studio_presets": studio_sf2_banks,
            "default_studio_soundfont": STUDIO_SOUNDFONT,
            "capabilities": _derive_capabilities(SoundFont.render),
            "parameters": _param_meta(SoundFont.__init__),
            "render_parameters": _param_meta(SoundFont.render),
            "render_kind": "notes",
            "description": "General MIDI & studio SF2 playback (vendored meltysynth / optional fluidsynth).",
        },
        "SFZInstrument": {
            "name": "SFZInstrument",
            "kind": "instrument",
            "engine": "sfz",
            "category": "sfz",
            "tags": ["sfz", "multi-sample", "studio", "velocity-layered", "round-robin"],
            "presets": sorted(list_starter_sfz()),
            "banks": sorted(SFZ_BANK_REGISTRY),
            "studio_banks": studio_sfz_banks,
            "capabilities": _derive_capabilities(SFZInstrument.render),
            "parameters": _param_meta(SFZInstrument.__init__),
            "render_parameters": _param_meta(SFZInstrument.render),
            "render_kind": "notes",
            "description": "Pure-Python multi-sample SFZ playback with velocity layers, round-robins, and keyswitches.",
        },
        "DrumKit": {
            "name": "DrumKit",
            "kind": "instrument",
            "engine": "procedural",
            "category": "drums",
            "tags": ["drums", *drum_tags],
            "presets": sorted(DRUM_PRESETS),
            "capabilities": _derive_capabilities(DrumKit.render),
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
            "capabilities": _derive_capabilities(SampleInstrument.render),
            "parameters": _param_meta(SampleInstrument.__init__),
            "render_parameters": _param_meta(SampleInstrument.render),
            "render_kind": "notes",
            "description": "Pitched, trimmable, crossfade-loopable sample playback with filter and CC/pitch-bend.",
        },
        "MultiZoneSampler": {
            "name": "MultiZoneSampler",
            "kind": "instrument",
            "engine": "sampler",
            "category": "sampler",
            "tags": ["sampler", "multi-zone", "sample", "round-robin"],
            "presets": [],
            "sample_categories": list_sample_categories(),
            "capabilities": _derive_capabilities(MultiZoneSampler.render),
            "parameters": _param_meta(MultiZoneSampler.__init__),
            "render_parameters": _param_meta(MultiZoneSampler.render),
            "render_kind": "notes",
            "description": "Programmatic in-memory multi-zone sampler with key/velocity layers, round-robin, crossfaded loops, and multi-mode filter.",
        },
        "GranularSynth": {
            "name": "GranularSynth",
            "kind": "instrument",
            "engine": "granular",
            "category": "synth",
            "tags": ["granular", "synth", "sampler", "pad", "texture"],
            "presets": [],
            "sample_categories": list_sample_categories(),
            "capabilities": _derive_capabilities(GranularSynth.render),
            "parameters": _param_meta(GranularSynth.__init__),
            "render_parameters": _param_meta(GranularSynth.render),
            "render_kind": "notes",
            "description": "Polyphonic deterministic granular synthesizer with scan position, spray, pitch jitter, stereo spread, and multi-mode filter.",
        },
        "BeatSlicer": {
            "name": "BeatSlicer",
            "kind": "instrument",
            "engine": "sampler",
            "category": "sampler",
            "tags": ["slicer", "sample", "loop"],
            "presets": [],
            "sample_categories": list_sample_categories(),
            "capabilities": _derive_capabilities(BeatSlicer.render),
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
            "capabilities": _derive_capabilities(WavetableSynth.render),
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
            "preset_parameters": sfx_preset_params,
            "capabilities": _derive_capabilities(SFX.render),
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
            "capabilities": _derive_capabilities(render_foley),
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
            "tags": ["sf2", "sfz", "studio", "cinematic"],
            "presets": studio_methods,
            "studio_roles": sorted(STUDIO_SFZ_DEFAULTS),
            "capabilities": _derive_capabilities(None),
            "parameters": _param_meta(StudioBundle.__init__),
            "render_parameters": [],
            "render_kind": "named_methods",
            "description": "Dry studio/cinematic SF2 & multi-sample SFZ instruments (named methods & studio roles; pair with FXChain/configure_genre_console).",
        },
        "render_drumsynth": {
            "name": "render_drumsynth",
            "kind": "instrument",
            "engine": "procedural",
            "category": "drums",
            "tags": ["drums", "drumsynth", "one-shot", "procedural"],
            "presets": [],
            "capabilities": _derive_capabilities(render_drumsynth),
            "parameters": [],
            "render_parameters": _param_meta(render_drumsynth),
            "render_kind": "one_shot",
            "description": "Render an LMMS/DrumSynth .ds patch file or bundled sound ID to a one-shot AudioBuffer.",
        },
        "render_kicker": {
            "name": "render_kicker",
            "kind": "instrument",
            "engine": "procedural",
            "category": "drums",
            "tags": ["drums", "kick", "one-shot", "procedural"],
            "presets": [],
            "capabilities": _derive_capabilities(render_kicker),
            "parameters": [],
            "render_parameters": _param_meta(render_kicker),
            "render_kind": "one_shot",
            "description": "Procedural pitch-swept kick drum synthesizer.",
        },
        "render_sfxr": {
            "name": "render_sfxr",
            "kind": "instrument",
            "engine": "procedural",
            "category": "sfx",
            "tags": ["sfx", "sfxr", "retro", "one-shot", "procedural"],
            "presets": list(get_args(SfxrPreset)),
            "capabilities": _derive_capabilities(render_sfxr),
            "parameters": [],
            "render_parameters": _param_meta(render_sfxr),
            "render_kind": "one_shot",
            "description": "Procedural retro 8-bit game SFX synthesizer.",
        },
        "design_sound": {
            "name": "design_sound",
            "kind": "instrument",
            "engine": "procedural",
            "category": "drums",
            "tags": ["drums", "one-shot", "procedural", "design"],
            "presets": list(get_args(DesignKind)),
            "capabilities": _derive_capabilities(design_sound),
            "parameters": [],
            "render_parameters": _param_meta(design_sound),
            "render_kind": "one_shot",
            "description": "Generate a custom procedural one-shot or texture (kick, 808, snare, hat, riser, etc.).",
        },
    }
    from vibewhl.core.registry import get_instrument_registry

    def _to_json_safe(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: _to_json_safe(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_to_json_safe(v) for v in obj]
        return obj

    reg_entries = get_instrument_registry().to_catalog()
    for rname, rentry in reg_entries.items():
        safe_rentry = _to_json_safe(rentry)
        if rname in entries:
            for extra_key in ("automatable_parameters", "parameter_specs", "namespace"):
                if extra_key in safe_rentry and extra_key not in entries[rname]:
                    entries[rname][extra_key] = safe_rentry[extra_key]
            if safe_rentry.get("namespace") and safe_rentry.get("presets"):
                entries[rname]["presets"] = safe_rentry["presets"]
            spec_map = safe_rentry.get("parameter_specs") or {}
            if spec_map and isinstance(entries[rname].get("parameters"), list):
                for pmeta in entries[rname]["parameters"]:
                    pspec = spec_map.get(pmeta.get("name"))
                    if pspec and pmeta.get("range") is None:
                        prange = pspec.get("range")
                        if prange is not None:
                            pmeta["range"] = prange
                        if pmeta.get("unit") is None and pspec.get("unit"):
                            pmeta["unit"] = pspec["unit"]
                        if pmeta.get("step") is None and pspec.get("step") is not None:
                            pmeta["step"] = pspec["step"]
        else:
            entries[rname] = safe_rentry
    if query:
        entries = {k: v for k, v in entries.items() if _matches(v, query)}
    return entries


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
    "multiband_compressor": ("dynamics", ["dynamics", "multiband", "compressor", "crossover"]),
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
    "frequency_split": ("routing", ["multiband", "crossover", "split", "lr4", "linear-phase"]),
    "mid_side": ("routing", ["mid-side", "stereo", "split"]),
    "mid_side_eq": ("eq", ["eq", "mid-side", "stereo", "mastering"]),
    "multiband_imager": ("stereo", ["multiband", "width", "stereo", "imager"]),
    "haas_delay": ("stereo", ["haas", "delay", "width", "stereo"]),
    "channel_utility": ("utility", ["dc-block", "phase", "mono", "swap", "gain", "utility"]),
    "guitar_amp": ("amp", ["amp", "guitar", "tube", "distortion", "oversampling"]),
    "cabinet_ir": ("amp", ["cabinet", "ir", "convolution", "guitar", "speaker"]),
    "vocoder": ("vocal", ["vocoder", "vocal", "filterbank", "carrier"]),
    "pitch_correct": ("vocal", ["pitch", "vocal", "autotune", "scale"]),
    "formant_shift": ("vocal", ["formant", "vocal", "cepstral", "timbre"]),
    "tape_delay": ("delay", ["delay", "tape", "echo", "wow", "flutter", "saturation"]),
    "rotary_speaker": ("modulation", ["rotary", "leslie", "doppler", "modulation"]),
    "vibrato": ("modulation", ["vibrato", "pitch", "modulation", "lfo"]),
    "spectral_denoise": ("restoration", ["restoration", "denoise", "noise-reduction", "spectral"]),
    "de_hum": ("restoration", ["restoration", "hum", "notch", "mains"]),
    "de_click": ("restoration", ["restoration", "de-click", "impulse", "vinyl"]),
    "de_reverb": ("restoration", ["restoration", "de-reverb", "room", "tail"]),
    "de_plosive": ("restoration", ["restoration", "de-plosive", "vocal", "pop"]),
}


def _stage_param_meta(fn: Any, desc: Any) -> list[dict[str, Any]]:
    raw = _param_meta(fn)
    out: list[dict[str, Any]] = []
    for item in raw:
        pname = item["name"]
        if pname in ("enabled", "stage_mix"):
            continue
        if pname == "mix" and not desc.has_internal_mix and desc.name not in ("parallel", "frequency_split", "mid_side"):
            continue
        if pname in desc.param_ranges:
            item["range"] = list(desc.param_ranges[pname])
        out.append(item)
    return out


def effect_catalog(query: str | None = None) -> dict[str, dict[str, Any]]:
    """Return structured metadata for every registered FXChain stage, studio chain builder, and standalone processor."""
    from vibewhl.fx.amp_cab import cabinet_ir, guitar_amp
    from vibewhl.fx.chain import FX_STAGE_REGISTRY, FXChain
    from vibewhl.fx.console import console_strip
    from vibewhl.fx.dynamics import optical_leveler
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
        apply_3band_mbc,
        apply_soft_clipper,
        apply_tape_warmth,
        apply_ultrasonic_lowpass,
        build_master_chain,
        build_master_look_chain,
        master_bus,
        measure_true_peak_dbtp,
    )
    from vibewhl.fx.racks import FrequencySplitFX, MidSideFX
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
        CHANNEL_CHAIN_PRESETS,
        GOAL_KNOB_NAMES,
        de_harsh_eq,
        ducked_dark_echo,
        get_channel_chain,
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
        ("build_master_chain", "mastering", build_master_chain, sorted(MASTER_LOOKS)),
        ("build_master_look_chain", "mastering", build_master_look_chain, sorted(MASTER_LOOKS)),
        ("apply_3band_mbc", "mastering", apply_3band_mbc, []),
        ("apply_soft_clipper", "mastering", apply_soft_clipper, []),
        ("apply_tape_warmth", "mastering", apply_tape_warmth, []),
        ("apply_ultrasonic_lowpass", "mastering", apply_ultrasonic_lowpass, []),
        ("measure_true_peak_dbtp", "mastering", measure_true_peak_dbtp, []),
    ]
    for name, category, fn, presets in extras:
        doc = (inspect.getdoc(fn) or "").splitlines()
        key = f"standalone:{name}" if name in entries else name
        entries[key] = {
            "name": key,
            "kind": "standalone",
            "category": category,
            "tags": [category],
            "presets": presets,
            "parameters": _param_meta(fn),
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
    entries["CHANNEL_CHAIN_PRESETS"] = {
        "name": "CHANNEL_CHAIN_PRESETS",
        "kind": "channel_chain_preset",
        "category": "channel-strip",
        "tags": ["channel-strip", "preset", "mixing"],
        "presets": sorted(CHANNEL_CHAIN_PRESETS),
        "parameters": _param_meta(get_channel_chain),
        "render_parameters": [],
        "description": "Named anti-harshness channel/bus FX chain presets for get_channel_chain(name, bpm=...).",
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
    from vibewhl.core.midi_fx import ArpMode, MidiFXChain, QuantizeDirection
    from vibewhl.theory.harmony import CHORD_INTERVALS

    arp_modes = list(get_args(ArpMode))
    quantize_directions = list(get_args(QuantizeDirection))
    chord_qualities = sorted(CHORD_INTERVALS)

    specs: tuple[tuple[str, str, list[str], list[str], list[str]], ...] = (
        ("arpeggiator", "rhythm", ["midi", "midi_fx", "arpeggiator", "arp", "rhythm"], ["arp"], arp_modes),
        ("chord_generator", "harmony", ["midi", "midi_fx", "chord", "harmony"], ["chord"], chord_qualities),
        (
            "scale_quantizer",
            "pitch",
            ["midi", "midi_fx", "scale", "quantize", "pitch"],
            ["scale"],
            quantize_directions,
        ),
        ("velocity_processor", "dynamics", ["midi", "midi_fx", "velocity", "dynamics"], ["velocity"], []),
        ("note_length", "timing", ["midi", "midi_fx", "duration", "length", "timing"], [], []),
        (
            "random_probability",
            "generative",
            ["midi", "midi_fx", "probability", "random", "generative"],
            ["probability"],
            [],
        ),
        ("humanizer", "groove", ["midi", "midi_fx", "humanize", "timing", "groove"], ["humanize"], []),
        ("note_chop", "rhythm", ["midi", "midi_fx", "chop", "slice", "rhythm"], ["chop"], []),
        ("note_flam", "articulation", ["midi", "midi_fx", "flam", "grace", "articulation"], ["flam"], []),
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
        extensions = sorted(ext for ext, mapped in _EXTENSION_TO_FORMAT.items() if mapped == val)
        if val in ("wav", "aiff"):
            pcm_subtypes = ["PCM_16", "PCM_24", "FLOAT"]
        elif val == "flac":
            pcm_subtypes = ["PCM_16", "PCM_24"]
        else:
            pcm_subtypes = []

        valid_sample_rates: list[int] | None = sorted(_MP3_VALID_SAMPLE_RATES) if val == "mp3" else None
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
