"""Central InstrumentRegistry aggregating all sound registries and built-in generators.

Unifies the nine existing sound registries:
1. ``faust_synths`` (``SYNTH_PRESETS``)
2. ``world_synths`` (``WORLD_SYNTH_PRESETS``)
3. ``faust_sfx`` (``SFX_PRESETS``)
4. ``foley`` (``FOLEY_PRESETS``)
5. ``drum_presets`` (``DRUM_PRESETS``)
6. ``soundfonts`` (``SOUNDFONT_REGISTRY``)
7. ``sfz_banks`` (``SFZ_BANK_REGISTRY``)
8. ``starter_sfz`` (``list_starter_sfz()``)
9. ``sample_library`` (bundled samples, DrumSynth patches, and wavetables)

and registers every playable instrument plus the five standalone generators
(``render_drumsynth``, ``design_sound``, ``render_kicker``, ``render_sfxr``,
and ``sms_synth``), with explicit SFX namespaces and live ``ParameterSpec``
bounds.
"""

from __future__ import annotations

import inspect
import re
from collections.abc import Mapping
from typing import Any

from vibewhl.core.buffer import AudioBuffer
from vibewhl.instruments.protocol import ParameterSpec

_LITERAL_RE = re.compile(r"Literal\[(.+)\]")

_DESIGN_SOUND_KINDS: tuple[str, ...] = (
    "808",
    "clap",
    "crash",
    "downlifter",
    "hat",
    "impact",
    "kick",
    "openhat",
    "perc",
    "riser",
    "shaker",
    "snare",
    "vinyl",
)

_SFXR_PRESETS: tuple[str, ...] = (
    "blip",
    "explosion",
    "hit",
    "jump",
    "laser",
    "pickup",
    "powerup",
)

_SMS_FUNCTIONS: tuple[str, ...] = (
    "analyze_joint_stereo_sms",
    "analyze_multires_sms",
    "analyze_sms",
    "synthesize_joint_stereo_sms",
    "synthesize_multires_sms",
    "synthesize_sms",
)


def param_meta(
    fn: Any,
    *,
    specs: Mapping[str, ParameterSpec] | None = None,
    extra_ranges: Mapping[str, tuple[float | None, float | None]] | None = None,
) -> list[dict[str, Any]]:
    """Extract structured parameter metadata from a callable signature and optional ParameterSpecs."""
    out: list[dict[str, Any]] = []
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return out
    spec_map = dict(specs or {})
    range_map = dict(extra_ranges or {})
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
        if type(default).__name__ == "_UnsetType":
            default = None
        elif callable(default) and not isinstance(default, (str, int, float, bool, type(None))):
            default = f"<{getattr(default, '__name__', type(default).__name__)}>"
        elif isinstance(default, tuple):
            default = list(default)

        param_range: tuple[float | None, float | None] | None = None
        if name in spec_map:
            param_range = spec_map[name].range
        elif name in range_map:
            lo, hi = range_map[name]
            param_range = None if (lo is None and hi is None) else (lo, hi)

        out.append(
            {
                "name": name,
                "annotation": ann or None,
                "default": default,
                "required": required,
                "range": param_range,
                "choices": choices,
            }
        )
    return out


def _serialize_specs(specs: Mapping[str, ParameterSpec]) -> dict[str, dict[str, Any]]:
    return {
        name: {
            "default": float(spec.default),
            "range": spec.range,
            "step": spec.step,
            "unit": spec.unit,
        }
        for name, spec in specs.items()
    }


def _matches(entry: dict[str, Any], query: str) -> bool:
    q = query.lower()
    hay = " ".join(
        [
            str(entry.get("name", "")),
            str(entry.get("namespace", "")),
            " ".join(str(t) for t in entry.get("tags", [])),
            " ".join(str(p) for p in entry.get("presets", [])),
            str(entry.get("category", "")),
            str(entry.get("description", "")),
        ]
    ).lower()
    return q in hay


class InstrumentRegistry:
    """Unified index aggregating all nine sound registries and all built-in generators."""

    def list_registries(self) -> dict[str, Any]:
        """Return a mapping of all nine underlying sound registries."""
        from vibewhl.assets import (
            SFZ_BANK_REGISTRY,
            SOUNDFONT_REGISTRY,
            list_starter_sfz,
        )
        from vibewhl.instruments.drum_kit import DRUM_PRESETS
        from vibewhl.instruments.faust_sfx import SFX_PRESETS
        from vibewhl.instruments.faust_synths import SYNTH_PRESETS
        from vibewhl.instruments.faust_world import WORLD_SYNTH_PRESETS
        from vibewhl.instruments.foley import FOLEY_PRESETS
        from vibewhl.instruments.parameterized_synths import (
            FM_PRESETS,
            ORGAN_PRESETS,
            SUBTRACTIVE_PRESETS,
        )
        from vibewhl.instruments.sample_library import (
            list_sample_categories,
            list_wavetables,
        )

        return {
            "faust_synths": SYNTH_PRESETS,
            "world_synths": WORLD_SYNTH_PRESETS,
            "subtractive_presets": SUBTRACTIVE_PRESETS,
            "fm_presets": FM_PRESETS,
            "organ_presets": ORGAN_PRESETS,
            "faust_sfx": SFX_PRESETS,
            "foley": FOLEY_PRESETS,
            "drum_presets": DRUM_PRESETS,
            "soundfonts": SOUNDFONT_REGISTRY,
            "sfz_banks": SFZ_BANK_REGISTRY,
            "starter_sfz": list_starter_sfz(),
            "sample_library": {
                "categories": list_sample_categories(),
                "wavetables": list_wavetables(),
            },
        }

    def resolve_sfx(self, qualified_name: str, **kwargs: Any) -> AudioBuffer:
        """Render a namespaced SFX entry (`faust_sfx:`, `drum_kit:`, `sfxr:`, `foley:`)."""
        if ":" not in qualified_name:
            raise ValueError(
                f"SFX identifier '{qualified_name}' must include a namespace prefix "
                "(one of: faust_sfx:, drum_kit:, sfxr:, foley:)."
            )
        ns, key = qualified_name.split(":", 1)
        ns = ns.strip().lower()
        key = key.strip()
        if ns == "faust_sfx":
            from vibewhl.instruments.faust_sfx import SFX

            return SFX.render(key, **kwargs)
        if ns == "drum_kit":
            from vibewhl.instruments.drum_kit import (
                DRUM_PRESETS,
                design_sound,
                render_drum_preset,
            )

            if key in DRUM_PRESETS:
                return render_drum_preset(key)
            return design_sound(key, **kwargs)  # type: ignore[arg-type]
        if ns == "sfxr":
            from vibewhl.instruments.drum_kit import render_sfxr

            return render_sfxr(key, **kwargs)  # type: ignore[arg-type]
        if ns == "foley":
            from vibewhl.instruments.foley import render_foley

            return render_foley(key, **kwargs)
        raise ValueError(
            f"Unknown SFX namespace '{ns}' in '{qualified_name}'. "
            "Valid namespaces: faust_sfx, drum_kit, sfxr, foley."
        )

    def to_catalog(self, query: str | None = None) -> dict[str, dict[str, Any]]:
        """Build the unified metadata catalog for every instrument and sound generator."""
        from vibewhl.assets import (
            SFZ_BANK_REGISTRY,
            SOUNDFONT_REGISTRY,
            list_starter_sfz,
        )
        from vibewhl.core.sms_synth import synthesize_sms
        from vibewhl.instruments.drum_kit import (
            DRUM_PRESETS,
            DrumKit,
            design_sound,
            render_kicker,
            render_sfxr,
        )
        from vibewhl.instruments.drumsynth import render_drumsynth
        from vibewhl.instruments.faust_sfx import SFX, SFX_PRESETS
        from vibewhl.instruments.faust_synths import SYNTH_PRESETS, Synth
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
            list_samples,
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

        synth_specs = Synth.default_parameter_specs()
        sub_specs = SubtractiveSynth.default_parameter_specs()
        fm_specs = FMSynth.default_parameter_specs()
        organ_specs = DrawbarOrgan.default_parameter_specs()
        sf2_specs = SoundFont.default_parameter_specs()
        sfz_specs = SFZInstrument.default_parameter_specs()
        drum_specs = DrumKit.default_parameter_specs()
        sampler_specs = SampleInstrument.default_parameter_specs()
        mz_specs = MultiZoneSampler.default_parameter_specs()
        granular_specs = GranularSynth.default_parameter_specs()
        slicer_specs = BeatSlicer.default_parameter_specs()
        wt_specs = WavetableSynth.default_parameter_specs()

        drum_tags = sorted({t for meta in DRUM_PRESETS.values() for t in (meta.tags or ())})
        drum_presets_qualified = [
            f"drum_kit:{pid}" if meta.category in ("fx", "texture") else pid
            for pid, meta in sorted(DRUM_PRESETS.items())
        ]
        _studio_helpers = {
            "load_sfz",
            "list_sfz_patches",
            "resolve_sfz_patch",
            "find_sfz_patch",
            "get_sfz_patch",
        }
        studio_methods = sorted(
            m for m in dir(StudioBundle) if not m.startswith("_") and m not in _studio_helpers
        )
        drumsynth_patches = sorted(s.id for s in list_samples(category="drumsynth"))

        entries: dict[str, dict[str, Any]] = {
            "Synth": {
                "name": "Synth",
                "kind": "instrument",
                "engine": "faust",
                "category": "synth",
                "tags": ["faust", "polyphonic", "synth"],
                "presets": sorted(SYNTH_PRESETS),
                "parameters": param_meta(
                    Synth.__init__,
                    specs=synth_specs,
                    extra_ranges={"num_voices": (1.0, None), "oversample": (1.0, 4.0)},
                ),
                "render_parameters": param_meta(
                    Synth.render,
                    specs=synth_specs,
                    extra_ranges={
                        "duration_beats": (0.0, None),
                        "duration_seconds": (0.0, None),
                        "tail_seconds": (0.0, None),
                        "oversample": (1.0, 4.0),
                        "slide_time_ms": (0.0, None),
                    },
                ),
                "parameter_specs": _serialize_specs(synth_specs),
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
                "parameters": param_meta(
                    SubtractiveSynth.__init__,
                    specs=sub_specs,
                    extra_ranges={
                        "unison_voices": (1.0, 5.0),
                        "num_voices": (1.0, None),
                        "oversample": (1.0, 4.0),
                    },
                ),
                "render_parameters": param_meta(
                    SubtractiveSynth.render,
                    specs=sub_specs,
                    extra_ranges={
                        "duration_beats": (0.0, None),
                        "duration_seconds": (0.0, None),
                        "tail_seconds": (0.0, None),
                        "oversample": (1.0, 4.0),
                        "slide_time_ms": (0.0, None),
                    },
                ),
                "parameter_specs": _serialize_specs(sub_specs),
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
                "parameters": param_meta(
                    FMSynth.__init__,
                    specs=fm_specs,
                    extra_ranges={
                        "algorithm": (1.0, 8.0),
                        "num_voices": (1.0, None),
                        "oversample": (1.0, 4.0),
                    },
                ),
                "render_parameters": param_meta(
                    FMSynth.render,
                    specs=fm_specs,
                    extra_ranges={
                        "duration_beats": (0.0, None),
                        "duration_seconds": (0.0, None),
                        "tail_seconds": (0.0, None),
                        "oversample": (1.0, 4.0),
                        "slide_time_ms": (0.0, None),
                    },
                ),
                "parameter_specs": _serialize_specs(fm_specs),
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
                "parameters": param_meta(
                    DrawbarOrgan.__init__,
                    specs=organ_specs,
                    extra_ranges={
                        "num_voices": (1.0, None),
                        "oversample": (1.0, 4.0),
                    },
                ),
                "render_parameters": param_meta(
                    DrawbarOrgan.render,
                    specs=organ_specs,
                    extra_ranges={
                        "duration_beats": (0.0, None),
                        "duration_seconds": (0.0, None),
                        "tail_seconds": (0.0, None),
                        "oversample": (1.0, 4.0),
                        "slide_time_ms": (0.0, None),
                    },
                ),
                "parameter_specs": _serialize_specs(organ_specs),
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
                "parameters": param_meta(SoundFont.__init__, specs=sf2_specs),
                "render_parameters": param_meta(
                    SoundFont.render,
                    specs=sf2_specs,
                    extra_ranges={
                        "duration_beats": (0.0, None),
                        "duration_seconds": (0.0, None),
                        "tail_seconds": (0.0, None),
                    },
                ),
                "parameter_specs": _serialize_specs(sf2_specs),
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
                "parameters": param_meta(
                    SFZInstrument.__init__,
                    specs=sfz_specs,
                    extra_ranges={"active_keyswitch": (0.0, 127.0), "release_override": (0.002, None)},
                ),
                "render_parameters": param_meta(
                    SFZInstrument.render,
                    specs=sfz_specs,
                    extra_ranges={
                        "duration_beats": (0.0, None),
                        "duration_seconds": (0.0, None),
                        "active_keyswitch": (0.0, 127.0),
                        "release_override": (0.002, None),
                    },
                ),
                "parameter_specs": _serialize_specs(sfz_specs),
                "render_kind": "notes",
                "description": "Pure-Python multi-sample SFZ playback.",
            },
            "DrumKit": {
                "name": "DrumKit",
                "kind": "instrument",
                "engine": "procedural",
                "category": "drums",
                "namespace": "drum_kit",
                "tags": ["drums", *drum_tags],
                "presets": drum_presets_qualified,
                "parameters": param_meta(DrumKit.__init__, specs=drum_specs),
                "render_parameters": param_meta(
                    DrumKit.render,
                    specs=drum_specs,
                    extra_ranges={
                        "duration_beats": (0.0, None),
                        "duration_seconds": (0.0, None),
                        "tail_seconds": (0.0, None),
                    },
                ),
                "parameter_specs": _serialize_specs(drum_specs),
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
                "parameters": param_meta(
                    SampleInstrument.__init__,
                    specs=sampler_specs,
                    extra_ranges={
                        "root_note": (0.0, 127.0),
                        "start_frac": (0.0, 0.99),
                        "end_frac": (0.01, 1.0),
                    },
                ),
                "render_parameters": param_meta(
                    SampleInstrument.render,
                    specs=sampler_specs,
                    extra_ranges={
                        "duration_beats": (0.0, None),
                        "duration_seconds": (0.0, None),
                        "tail_seconds": (0.0, None),
                    },
                ),
                "parameter_specs": _serialize_specs(sampler_specs),
                "render_kind": "notes",
                "description": "Pitched, trimmable, loopable sample playback.",
            },
            "MultiZoneSampler": {
                "name": "MultiZoneSampler",
                "kind": "instrument",
                "engine": "sampler",
                "category": "sampler",
                "tags": ["sampler", "multi-zone", "sample", "round-robin"],
                "presets": [],
                "sample_categories": list_sample_categories(),
                "parameters": param_meta(
                    MultiZoneSampler.__init__,
                    specs=mz_specs,
                    extra_ranges={"resonance_db": (0.0, None)},
                ),
                "render_parameters": param_meta(
                    MultiZoneSampler.render,
                    specs=mz_specs,
                    extra_ranges={
                        "duration_beats": (0.0, None),
                        "duration_seconds": (0.0, None),
                        "tail_seconds": (0.0, None),
                    },
                ),
                "parameter_specs": _serialize_specs(mz_specs),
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
                "parameters": param_meta(
                    GranularSynth.__init__,
                    specs=granular_specs,
                    extra_ranges={
                        "root_note": (0.0, 127.0),
                        "pitch_jitter": (0.0, None),
                        "resonance_db": (0.0, None),
                        "attack_s": (0.001, None),
                        "decay_s": (0.0, None),
                        "sustain": (0.0, 1.0),
                        "release_s": (0.005, None),
                    },
                ),
                "render_parameters": param_meta(
                    GranularSynth.render,
                    specs=granular_specs,
                    extra_ranges={
                        "duration_beats": (0.0, None),
                        "duration_seconds": (0.0, None),
                        "tail_seconds": (0.0, None),
                    },
                ),
                "parameter_specs": _serialize_specs(granular_specs),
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
                "parameters": param_meta(
                    BeatSlicer.__init__,
                    specs=slicer_specs,
                    extra_ranges={
                        "num_slices": (1.0, None),
                        "base_note": (0.0, 127.0),
                        "fade_ms": (0.0, None),
                    },
                ),
                "render_parameters": param_meta(
                    BeatSlicer.render,
                    specs=slicer_specs,
                    extra_ranges={
                        "duration_beats": (0.0, None),
                        "duration_seconds": (0.0, None),
                        "tail_seconds": (0.0, None),
                    },
                ),
                "parameter_specs": _serialize_specs(slicer_specs),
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
                "parameters": param_meta(
                    WavetableSynth.__init__,
                    specs=wt_specs,
                    extra_ranges={
                        "flt_attack_s": (0.0, None),
                        "flt_decay_s": (0.0, None),
                        "flt_sustain": (0.0, 1.0),
                        "flt_release_s": (0.0, None),
                    },
                ),
                "render_parameters": param_meta(
                    WavetableSynth.render,
                    specs=wt_specs,
                    extra_ranges={
                        "duration_beats": (0.0, None),
                        "duration_seconds": (0.0, None),
                        "tail_seconds": (0.0, None),
                    },
                ),
                "parameter_specs": _serialize_specs(wt_specs),
                "render_kind": "notes",
                "description": "Polyphonic mipmap wavetable synth with dual-table morph.",
            },
            "SFX": {
                "name": "SFX",
                "kind": "instrument",
                "engine": "faust",
                "category": "sfx",
                "namespace": "faust_sfx",
                "tags": ["faust", "one-shot", "sfx"],
                "presets": [f"faust_sfx:{p}" for p in sorted(SFX_PRESETS)],
                "parameters": param_meta(
                    SFX.render,
                    extra_ranges={"duration_seconds": (0.0, None)},
                ),
                "render_parameters": param_meta(
                    SFX.render,
                    extra_ranges={"duration_seconds": (0.0, None)},
                ),
                "render_kind": "one_shot",
                "description": "Procedural Faust one-shot SFX (risers, impacts, drops) under namespace 'faust_sfx:'.",
            },
            "Foley": {
                "name": "Foley",
                "kind": "instrument",
                "engine": "procedural",
                "category": "foley",
                "namespace": "foley",
                "tags": ["one-shot", "foley", "sfx"],
                "presets": [f"foley:{p}" for p in sorted(FOLEY_PRESETS)],
                "parameters": [],
                "render_parameters": param_meta(render_foley),
                "render_kind": "one_shot",
                "description": "Procedural cartoon/foley one-shots via render_foley(kind) under namespace 'foley:'.",
            },
            "StudioBundle": {
                "name": "StudioBundle",
                "kind": "instrument",
                "engine": "sf2",
                "category": "studio",
                "tags": ["sf2", "studio", "cinematic"],
                "presets": studio_methods,
                "parameters": param_meta(StudioBundle.__init__),
                "render_parameters": [],
                "render_kind": "named_methods",
                "description": "Dry studio/cinematic SF2 & SFZ instruments (named methods; pair with FXChain/configure_genre_console).",
            },
            "render_drumsynth": {
                "name": "render_drumsynth",
                "kind": "generator",
                "engine": "drumsynth",
                "category": "drums",
                "tags": ["drums", "drumsynth", "one-shot", "procedural"],
                "presets": drumsynth_patches,
                "parameters": param_meta(
                    render_drumsynth,
                    extra_ranges={"stretch": (0.2, 10.0), "normalize_peak": (0.0, 1.0)},
                ),
                "render_parameters": param_meta(
                    render_drumsynth,
                    extra_ranges={"stretch": (0.2, 10.0), "normalize_peak": (0.0, 1.0)},
                ),
                "render_kind": "one_shot",
                "description": "Pure-Python DrumSynth v2.0 (.ds) procedural drum synthesizer.",
            },
            "design_sound": {
                "name": "design_sound",
                "kind": "generator",
                "engine": "procedural",
                "category": "sfx",
                "namespace": "drum_kit",
                "tags": ["drums", "sfx", "one-shot", "procedural"],
                "presets": [f"drum_kit:{k}" for k in _DESIGN_SOUND_KINDS],
                "parameters": param_meta(design_sound),
                "render_parameters": param_meta(design_sound),
                "render_kind": "one_shot",
                "description": "Custom procedural drum/SFX one-shot designer under namespace 'drum_kit:'.",
            },
            "render_kicker": {
                "name": "render_kicker",
                "kind": "generator",
                "engine": "procedural",
                "category": "drums",
                "tags": ["drums", "kick", "one-shot", "procedural"],
                "presets": [],
                "parameters": param_meta(
                    render_kicker,
                    extra_ranges={
                        "start_freq_hz": (20.0, None),
                        "end_freq_hz": (15.0, None),
                        "decay_ms": (50.0, None),
                        "distortion": (0.0, None),
                        "gain": (0.0, None),
                        "click": (0.0, None),
                        "noise": (0.0, None),
                    },
                ),
                "render_parameters": param_meta(
                    render_kicker,
                    extra_ranges={
                        "start_freq_hz": (20.0, None),
                        "end_freq_hz": (15.0, None),
                        "decay_ms": (50.0, None),
                        "distortion": (0.0, None),
                        "gain": (0.0, None),
                        "click": (0.0, None),
                        "noise": (0.0, None),
                    },
                ),
                "render_kind": "one_shot",
                "description": "Procedural pitch-swept kick drum synthesizer.",
            },
            "render_sfxr": {
                "name": "render_sfxr",
                "kind": "generator",
                "engine": "procedural",
                "category": "sfx",
                "namespace": "sfxr",
                "tags": ["sfx", "retro", "8-bit", "one-shot", "procedural"],
                "presets": [f"sfxr:{p}" for p in _SFXR_PRESETS],
                "parameters": param_meta(
                    render_sfxr,
                    extra_ranges={"duration_seconds": (0.0, None)},
                ),
                "render_parameters": param_meta(
                    render_sfxr,
                    extra_ranges={"duration_seconds": (0.0, None)},
                ),
                "render_kind": "one_shot",
                "description": "Procedural retro 8-bit game SFX synthesizer under namespace 'sfxr:'.",
            },
            "sms_synth": {
                "name": "sms_synth",
                "kind": "generator",
                "engine": "sms",
                "category": "synth",
                "tags": ["sms", "spectral", "resynthesis", "synth"],
                "presets": list(_SMS_FUNCTIONS),
                "parameters": param_meta(
                    synthesize_sms,
                    extra_ranges={"harmonic_gain": (0.0, None), "noise_gain": (0.0, None)},
                ),
                "render_parameters": param_meta(
                    synthesize_sms,
                    extra_ranges={"harmonic_gain": (0.0, None), "noise_gain": (0.0, None)},
                ),
                "render_kind": "resynthesis",
                "description": "Spectral Modeling Synthesis (sinusoidal + stochastic FFT resynthesis).",
            },
        }
        if query:
            entries = {k: v for k, v in entries.items() if _matches(v, query)}
        return entries

    def get(self, name: str) -> dict[str, Any]:
        """Return catalog metadata for a single registered instrument/generator."""
        cat = self.to_catalog()
        if name not in cat:
            raise KeyError(f"Unknown instrument/generator '{name}'. Available: {', '.join(sorted(cat))}")
        return cat[name]

    def list_entries(
        self,
        *,
        query: str | None = None,
        category: str | None = None,
        kind: str | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Filter catalog entries by query, category, and/or kind."""
        cat = self.to_catalog(query=query)
        if category is not None:
            c_low = category.lower()
            cat = {k: v for k, v in cat.items() if str(v.get("category", "")).lower() == c_low}
        if kind is not None:
            k_low = kind.lower()
            cat = {k: v for k, v in cat.items() if str(v.get("kind", "")).lower() == k_low}
        return cat


_DEFAULT_REGISTRY = InstrumentRegistry()


def get_instrument_registry() -> InstrumentRegistry:
    """Return the global ``InstrumentRegistry`` singleton."""
    return _DEFAULT_REGISTRY


__all__ = [
    "InstrumentRegistry",
    "get_instrument_registry",
    "param_meta",
]
