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

import threading
from collections.abc import Mapping
from typing import Any

from vibewhl.assembly._catalog_cache import (
    _CatalogSnapshotCache,
    clone_catalog_value,
    matches_catalog_entry,
)
from vibewhl.core.buffer import AudioBuffer
from vibewhl.core.catalog import (
    _POLY_VOICE_PARAMS,
    _derive_capabilities,
    param_meta,
    parse_faust_hsliders,
)
from vibewhl.core.params import infer_param_metadata
from vibewhl.instruments.protocol import ParameterSpec

_VOICE_MOD_RANGES: dict[str, tuple[float | None, float | None]] = {
    "lfo1_rate": (0.01, 50.0),
    "lfo2_rate": (0.01, 50.0),
    "aux_attack_s": (0.001, 10.0),
    "aux_decay_s": (0.0, 10.0),
    "aux_sustain": (0.0, 1.0),
    "aux_release_s": (0.001, 10.0),
    "glide_ms": (0.0, 2000.0),
}

_VOICE_MOD_CHOICES: dict[str, tuple[str, ...]] = {
    "lfo1_waveform": ("sine", "triangle", "saw", "square", "sample_hold"),
    "lfo2_waveform": ("sine", "triangle", "saw", "square", "sample_hold"),
    "voice_mode": ("poly", "mono", "legato"),
}

_GRAIN_NOTE_CHOICES: tuple[str, ...] = (
    "1/1",
    "1/2",
    "1/2d",
    "1/2t",
    "1/4",
    "1/4d",
    "1/4t",
    "1/8",
    "1/8d",
    "1/8t",
    "1/16",
    "1/16d",
    "1/16t",
    "1/32",
)

_STUDIO_BUNDLE_EXCLUDED_ATTRS: frozenset[str] = frozenset(
    {
        "STUDIO_METHOD_ROLES",
        "load_sfz",
        "list_sfz_patches",
        "resolve_sfz_patch",
        "find_sfz_patch",
        "get_sfz_patch",
        "studio_roles",
        "load_studio_instrument",
    }
)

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

_ENGINE_CAPABILITY_DETAILS: dict[str, dict[str, Any]] = {
    "Synth": {
        "polyphonic": True,
        "jit_compiled": True,
        "external_assets": False,
        "per_note_expression": True,
        "supports_microtuning": True,
        "supports_velocity_layers": False,
        "supports_round_robin": False,
        "supports_layering": False,
    },
    "SubtractiveSynth": {
        "polyphonic": True,
        "jit_compiled": True,
        "external_assets": False,
        "per_note_expression": True,
        "supports_microtuning": True,
        "supports_velocity_layers": False,
        "supports_round_robin": False,
        "supports_layering": False,
    },
    "FMSynth": {
        "polyphonic": True,
        "jit_compiled": True,
        "external_assets": False,
        "per_note_expression": True,
        "supports_microtuning": True,
        "supports_velocity_layers": False,
        "supports_round_robin": False,
        "supports_layering": False,
    },
    "DrawbarOrgan": {
        "polyphonic": True,
        "jit_compiled": True,
        "external_assets": False,
        "per_note_expression": True,
        "supports_microtuning": True,
        "supports_velocity_layers": False,
        "supports_round_robin": False,
        "supports_layering": False,
    },
    "PhysicalSynth": {
        "polyphonic": True,
        "jit_compiled": True,
        "external_assets": False,
        "per_note_expression": True,
        "supports_microtuning": True,
        "supports_velocity_layers": False,
        "supports_round_robin": False,
        "supports_layering": False,
    },
    "SpectralSynth": {
        "polyphonic": True,
        "jit_compiled": False,
        "external_assets": False,
        "per_note_expression": True,
        "supports_microtuning": True,
        "supports_velocity_layers": False,
        "supports_round_robin": False,
        "supports_layering": False,
    },
    "ElectricPianoEngine": {
        "polyphonic": True,
        "jit_compiled": True,
        "external_assets": False,
        "per_note_expression": True,
        "supports_microtuning": True,
        "supports_velocity_layers": False,
        "supports_round_robin": False,
        "supports_layering": False,
    },
    "DrumSynth": {
        "polyphonic": True,
        "jit_compiled": False,
        "external_assets": False,
        "per_note_expression": True,
        "supports_microtuning": True,
        "supports_velocity_layers": False,
        "supports_round_robin": False,
        "supports_layering": False,
    },
    "SoundFont": {
        "polyphonic": True,
        "jit_compiled": False,
        "external_assets": True,
        "per_note_expression": True,
        "supports_microtuning": True,
        "supports_velocity_layers": True,
        "supports_round_robin": False,
        "supports_layering": False,
    },
    "SFZInstrument": {
        "polyphonic": True,
        "jit_compiled": False,
        "external_assets": True,
        "per_note_expression": True,
        "supports_microtuning": True,
        "supports_velocity_layers": True,
        "supports_round_robin": True,
        "supports_layering": False,
    },
    "DrumKit": {
        "polyphonic": True,
        "jit_compiled": False,
        "external_assets": False,
        "per_note_expression": True,
        "supports_microtuning": False,
        "supports_velocity_layers": True,
        "supports_round_robin": True,
        "supports_layering": True,
    },
    "SampleInstrument": {
        "polyphonic": True,
        "jit_compiled": False,
        "external_assets": True,
        "per_note_expression": True,
        "supports_microtuning": True,
        "supports_velocity_layers": False,
        "supports_round_robin": False,
        "supports_layering": False,
    },
    "MultiZoneSampler": {
        "polyphonic": True,
        "jit_compiled": False,
        "external_assets": True,
        "per_note_expression": True,
        "supports_microtuning": True,
        "supports_velocity_layers": True,
        "supports_round_robin": True,
        "supports_layering": True,
    },
    "GranularSynth": {
        "polyphonic": True,
        "jit_compiled": False,
        "external_assets": True,
        "per_note_expression": True,
        "supports_microtuning": True,
        "supports_velocity_layers": False,
        "supports_round_robin": False,
        "supports_layering": False,
    },
    "BeatSlicer": {
        "polyphonic": True,
        "jit_compiled": False,
        "external_assets": True,
        "per_note_expression": False,
        "supports_microtuning": False,
        "supports_velocity_layers": False,
        "supports_round_robin": False,
        "supports_layering": False,
    },
    "WavetableSynth": {
        "polyphonic": True,
        "jit_compiled": False,
        "external_assets": False,
        "per_note_expression": True,
        "supports_microtuning": True,
        "supports_velocity_layers": False,
        "supports_round_robin": False,
        "supports_layering": False,
    },
    "InstrumentRack": {
        "polyphonic": True,
        "jit_compiled": False,
        "external_assets": False,
        "per_note_expression": True,
        "supports_microtuning": True,
        "supports_velocity_layers": True,
        "supports_round_robin": False,
        "supports_layering": True,
    },
    "ModularSynth": {
        "polyphonic": True,
        "jit_compiled": False,
        "external_assets": False,
        "per_note_expression": True,
        "supports_microtuning": True,
        "supports_velocity_layers": False,
        "supports_round_robin": False,
        "supports_layering": False,
    },
    "SFX": {
        "polyphonic": False,
        "jit_compiled": True,
        "external_assets": False,
        "per_note_expression": False,
        "supports_microtuning": False,
        "supports_velocity_layers": False,
        "supports_round_robin": False,
        "supports_layering": False,
    },
    "Foley": {
        "polyphonic": False,
        "jit_compiled": False,
        "external_assets": False,
        "per_note_expression": False,
        "supports_microtuning": False,
        "supports_velocity_layers": False,
        "supports_round_robin": False,
        "supports_layering": False,
    },
    "StudioBundle": {
        "polyphonic": True,
        "jit_compiled": False,
        "external_assets": True,
        "per_note_expression": True,
        "supports_microtuning": True,
        "supports_velocity_layers": True,
        "supports_round_robin": True,
        "supports_layering": False,
    },
    "render_drumsynth": {
        "polyphonic": False,
        "jit_compiled": False,
        "external_assets": False,
        "per_note_expression": False,
        "supports_microtuning": False,
        "supports_velocity_layers": False,
        "supports_round_robin": False,
        "supports_layering": False,
    },
    "design_sound": {
        "polyphonic": False,
        "jit_compiled": False,
        "external_assets": False,
        "per_note_expression": False,
        "supports_microtuning": False,
        "supports_velocity_layers": False,
        "supports_round_robin": False,
        "supports_layering": False,
    },
    "render_kicker": {
        "polyphonic": False,
        "jit_compiled": False,
        "external_assets": False,
        "per_note_expression": False,
        "supports_microtuning": False,
        "supports_velocity_layers": False,
        "supports_round_robin": False,
        "supports_layering": False,
    },
    "render_sfxr": {
        "polyphonic": False,
        "jit_compiled": False,
        "external_assets": False,
        "per_note_expression": False,
        "supports_microtuning": False,
        "supports_velocity_layers": False,
        "supports_round_robin": False,
        "supports_layering": False,
    },
    "sms_synth": {
        "polyphonic": False,
        "jit_compiled": False,
        "external_assets": False,
        "per_note_expression": False,
        "supports_microtuning": False,
        "supports_velocity_layers": False,
        "supports_round_robin": False,
        "supports_layering": False,
    },
    **{
        _aq_name: {
            "polyphonic": True,
            "jit_compiled": False,
            "external_assets": False,
            "per_note_expression": False,
            "supports_microtuning": True,
            "supports_velocity_layers": False,
            "supports_round_robin": False,
            "supports_layering": False,
        }
        for _aq_name in (
            "DX7Synth",
            "AliasSynth",
            "AlphaBetaSynth",
            "CombWeaveSynth",
            "DropletsSynth",
            "FM12Synth",
            "PhizmOscSynth",
            "SampleFieldSynth",
            "SoundscapeEcologySynth",
            "TidebreezeSynth",
            "TablaSynth",
            # Wave 2 Extended Synths (22)
            "AM20Synth",
            "AquaVibrioSynth",
            "AquanovaSynth",
            "AquatiqueSynth",
            "AdditiveKeysSynth",
            "PhizmoSynth",
            "VitaSynth",
            "VirtualK5Synth",
            "ReflexSynth",
            "SupersawSynth",
            "GrowlSynth",
            "DualVCOSynth",
            "PhaseDistortSynth",
            "FormantFMSynth",
            "ChordWavetableSynth",
            "AdditiveWavetableSynth",
            "WavetableMorphSynth",
            "WavefoldSynth",
            "SyncOscSynth",
            "WarpOscSynth",
            "SoftPadSynth",
            "SummerWindsSynth",
            # Wave 2 Physical Modeling (12)
            "AcousticGuitarSynth",
            "ElectricGuitarSynth",
            "CelloSynth",
            "StringsSectionSynth",
            "ClarinetSynth",
            "WindSynth",
            "SitarSynth",
            "BowedSynth",
            "PluckHarpSynth",
            "DrawbarOrganSynth",
            "ElectricPianoSynth",
            "PianoModelSynth",
            # Wave 2 Drums, Samplers & Resynthesis (15)
            "Acid303Synth",
            "Drum808Synth",
            "Drum909Synth",
            "AquaDrumkitSynth",
            "CoveGrooveSynth",
            "DrumResynthesizerSynth",
            "DrumMorpherSynth",
            "GrainFreezeSynth",
            "GranulateSynth",
            "FrequencyDrawerSynth",
            "SampleFoundrySynth",
            "MultipartSamplerSynth",
            "RawDataSynth",
            "SlicerSynth",
            "PhraseMakerSynth",
            # Wave 4 Downspout Physical, Acoustic, Vocal & Drum/Percussion (14)
            "BoreSynth",
            "BubblesSynth",
            "CanticleSynth",
            "ClatterSynth",
            "DownspoutDrumkitSynth",
            "FontanaSynth",
            "MokaSynth",
            "MonochordSynth",
            "PlankSynth",
            "QuartetSynth",
            "SyrinxSynth",
            "ThumperSynth",
            "TopsSynth",
            "WheelhouseSynth",
            # Wave 4 Downspout Synthesizers, Generative & Samplers (14)
            "BasilicoSynth",
            "CampioneSynth",
            "FathomSynth",
            "FloozySynth",
            "GenieSynth",
            "GremlinSynth",
            "MagnetoSynth",
            "MosaicSynth",
            "PaddySynth",
            "PrattSynth",
            "SnatchSynth",
            "StrataSynth",
            "TrajectorySynth",
            "TuneySynth",
            # Wave 6 SWTD Physical / Acoustic Instruments (12)
            "PequodSynth",
            "HeisseLuftSynth",
            "HeiligsBlechleSynth",
            "HeilandzackSynth",
            "FluegelschlagSynth",
            "PustekuchenSynth",
            "NachteuleSynth",
            "GrainPianoSynth",
            "SaitensprungSynth",
            "WuestenwindSynth",
            "TrauerklossSynth",
            "SandmanSynth",
            # Wave 6 SWTD Drum Machines (14)
            "DichtDrumSynth",
            "HexerDrumSynth",
            "MFFranzbrDrumSynth",
            "CollapseDrumSynth",
            "DrumfruitSynth",
            "HexenkesselDrumSynth",
            "HD0815DrumSynth",
            "DampfDrumSynth",
            "Pilsner23DrumSynth",
            "T000RDrumSynth",
            "HerzrasenDrumSynth",
            "EndegelaendeDrumSynth",
            "DauerwelleDrumSynth",
            "SixMachinesDrumSynth",
            # Wave 7 SWTD Analog / Classic / Bass / Lead Synths (17)
            "PapageiSynth",
            "VorspielSynth",
            "Ar5chSynth",
            "HeulsuseSynth",
            "GargoyleSynth",
            "Ba55Synth",
            "OberbuergermeisterSynth",
            "DoppelkopfSynth",
            "BrutkastenSynth",
            "PonyhofSynth",
            "Stablo9000Synth",
            "DiggatoniSynth",
            "SzpiegSynth",
            "GelenkbusfahrerSynth",
            "Fr4nkySynth",
            "MatratzeSynth",
            "Problem6Synth",
            # Wave 7 SWTD Poly / Hybrid / Vintage / West-Coast / Pad Synths (17)
            "CruiseSynth",
            "Solarium23ASynth",
            "SaunaSynth",
            "DrohneSynth",
            "HolzwegSynth",
            "UBootSynth",
            "Suedpol1ASynth",
            "ReevesSynth",
            "F1veSynth",
            "PipapoSynth",
            "GalaSh1tSynth",
            "HolymolySynth",
            "TreegoneSynth",
            "HydrateSynth",
            "HartermistSynth",
            "Konsequent37Synth",
            "UlisDmnaSynth",
            # Wave 7 SWTD Digital / FM / Wavetable / Experimental / FM-1 Synths (17)
            "FikhStSynth",
            "JdNeinSynth",
            "Dr34mlessSynth",
            "SchultzSynth",
            "Problem10Synth",
            "Problem12Synth",
            "UnfassbarMSynth",
            "SuperGemeinSynth",
            "SuperlovaSynth",
            "KirreSynth",
            "Yr1998Synth",
            "OaseSynth",
            "MonsunSynth",
            "OffworldSynth",
            "StrangerSynth",
            "InsertCoinSynth",
            "ChordRunSynth",
        )
    },
}


def _serialize_specs(specs: Mapping[str, ParameterSpec]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for name, spec in specs.items():
        rng = list(spec.range) if spec.range is not None else None
        choices = list(spec.choices) if spec.choices is not None else None
        resolved_unit, resolved_scale, resolved_vtype, resolved_desc = (
            infer_param_metadata(
                name,
                default=float(spec.default),
                param_range=rng,
                unit=spec.unit,
                scale=spec.scale,
                value_type=spec.value_type or "float",
                choices=choices,
                description=spec.description,
            )
        )
        out[name] = {
            "default": float(spec.default),
            "range": rng,
            "step": spec.step,
            "unit": resolved_unit,
            "scale": resolved_scale,
            "value_type": resolved_vtype,
            "choices": choices,
            "description": resolved_desc,
        }
    return out


_PRESET_PARAM_MAP: dict[str, str] = {
    "Acid303Synth": "waveform",
    "AquaDrumkitSynth": "engine",
    "BubblesSynth": "mode",
    "CanticleSynth": "vowel",
    "CelloSynth": "articulation",
    "ChordRunSynth": "sound",
    "CombWeaveSynth": "spacing",
    "DX7Synth": "patch",
    "DauerwelleDrumSynth": "kit",
    "DropletsSynth": "mode",
    "DrumSynth": "name",
    "DrumfruitSynth": "kit",
    "FM12Synth": "topology",
    "FikhStSynth": "algorithm",
    "GargoyleSynth": "chip_a",
    "HeilandzackSynth": "pull",
    "HeiligsBlechleSynth": "voice",
    "HeisseLuftSynth": "voice",
    "HexenkesselDrumSynth": "kit",
    "HexerDrumSynth": "engine",
    "InsertCoinSynth": "sound",
    "ModularSynth": "starter_patch",
    "PhaseDistortSynth": "shape",
    "PhizmOscSynth": "archetype",
    "PianoModelSynth": "voicing",
    "PustekuchenSynth": "instrument",
    "SFZInstrument": "sfz_path",
    "SaitensprungSynth": "mode",
    "SampleFoundrySynth": "warp_mode",
    "SandmanSynth": "mode",
    "SixMachinesDrumSynth": "sat_mode",
    "SoundFont": "sf2_path",
    "T000RDrumSynth": "mode",
    "TablaSynth": "default_bol",
    "TidebreezeSynth": "layer_a",
    "TrauerklossSynth": "maqam",
    "TuneySynth": "waveform",
    "WarpOscSynth": "warp_mode",
    "WavetableMorphSynth": "morph_mode",
    "WavetableSynth": "wavetable",
    "WindSynth": "model",
    "WuestenwindSynth": "maqam",
    "design_sound": "kind",
    "render_drumsynth": "path_or_id",
}

_matches = matches_catalog_entry
_clone_catalog_value = clone_catalog_value


class InstrumentRegistry:
    """Unified index aggregating all nine sound registries and all built-in generators."""

    def __init__(self) -> None:
        self._catalog_lock = threading.RLock()
        self._catalog_version: int = 0
        self._catalog_cache = _CatalogSnapshotCache()

    @property
    def catalog_version(self) -> int:
        """Monotonic version counter incremented whenever the catalog cache is invalidated."""
        return self._catalog_version

    def invalidate_catalog_cache(self) -> None:
        """Invalidate cached instrument catalog snapshots and bump the registry version."""
        with self._catalog_lock:
            self._catalog_version += 1
            self._catalog_cache.clear()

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
        from vibewhl.instruments.physical_synth import PHYSICAL_PRESETS
        from vibewhl.instruments.sample_library import (
            list_sample_categories,
            list_wavetables,
        )
        from vibewhl.instruments.spectral_synth import SPECTRAL_PRESETS

        return {
            "faust_synths": SYNTH_PRESETS,
            "world_synths": WORLD_SYNTH_PRESETS,
            "subtractive_presets": SUBTRACTIVE_PRESETS,
            "fm_presets": FM_PRESETS,
            "organ_presets": ORGAN_PRESETS,
            "physical_presets": PHYSICAL_PRESETS,
            "spectral_presets": SPECTRAL_PRESETS,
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

    def _get_catalog_snapshot(self) -> tuple[dict[str, dict[str, Any]], str | None]:
        with self._catalog_lock:
            version = self._catalog_version
            return self._catalog_cache.get_or_build(
                version, self._build_unfiltered_catalog
            )

    def to_catalog(self, query: str | None = None) -> dict[str, dict[str, Any]]:
        """Build the unified metadata catalog for every instrument and sound generator."""
        snapshot, cached_json = self._get_catalog_snapshot()
        return self._catalog_cache.clone_snapshot(snapshot, cached_json, query)

    def _build_unfiltered_catalog(self) -> dict[str, dict[str, Any]]:
        """Build the unfiltered instrument catalog snapshot."""
        from vibewhl.assets import (
            SFZ_BANK_REGISTRY,
            SOUNDFONT_REGISTRY,
            STUDIO_SFZ_DEFAULTS,
            STUDIO_SOUNDFONT,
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
        from vibewhl.instruments.drum_synth import DRUM_SYNTH_MODELS, DrumSynth
        from vibewhl.instruments.drumsynth import render_drumsynth
        from vibewhl.instruments.electric_piano import (
            ELECTRIC_PIANO_PRESETS,
            ElectricPianoEngine,
        )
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
        from vibewhl.instruments.physical_synth import PHYSICAL_PRESETS, PhysicalSynth
        from vibewhl.instruments.rack import InstrumentRack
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
        from vibewhl.instruments.spectral_synth import SPECTRAL_PRESETS, SpectralSynth
        from vibewhl.instruments.studio import StudioBundle
        from vibewhl.instruments.wavetable import WavetableSynth

        synth_specs = Synth.default_parameter_specs()
        sub_specs = SubtractiveSynth.default_parameter_specs()
        fm_specs = FMSynth.default_parameter_specs()
        organ_specs = DrawbarOrgan.default_parameter_specs()
        phys_specs = PhysicalSynth.default_parameter_specs()
        spec_specs = SpectralSynth.default_parameter_specs()
        ep_specs = ElectricPianoEngine.default_parameter_specs()
        ds_specs = DrumSynth.default_parameter_specs()
        sf2_specs = SoundFont.default_parameter_specs()
        sfz_specs = SFZInstrument.default_parameter_specs()
        drum_specs = DrumKit.default_parameter_specs()
        sampler_specs = SampleInstrument.default_parameter_specs()
        multizone_specs = MultiZoneSampler.default_parameter_specs()
        granular_specs = GranularSynth.default_parameter_specs()
        slicer_specs = BeatSlicer.default_parameter_specs()
        wt_specs = WavetableSynth.default_parameter_specs()

        drum_tags = sorted(
            {t for meta in DRUM_PRESETS.values() for t in (meta.tags or ())}
        )
        drum_presets_bare = sorted(DRUM_PRESETS)
        drum_presets_qualified = [f"drum_kit:{pid}" for pid in drum_presets_bare]
        studio_methods = sorted(
            m
            for m in dir(StudioBundle)
            if not m.startswith("_") and m not in _STUDIO_BUNDLE_EXCLUDED_ATTRS
        )
        studio_sfz_banks = sorted(
            k for k, spec in SFZ_BANK_REGISTRY.items() if spec.tier == "studio"
        )
        studio_sf2_banks = sorted(
            k for k, spec in SOUNDFONT_REGISTRY.items() if spec.tier == "studio"
        )
        synth_preset_params = {
            preset: parse_faust_hsliders(dsp, exclude=_POLY_VOICE_PARAMS)
            for preset, dsp in sorted(SYNTH_PRESETS.items())
        }
        sfx_preset_params = {
            preset: parse_faust_hsliders(dsp)
            for preset, dsp in sorted(SFX_PRESETS.items())
        }
        world_preset_tags = {
            preset: ["world"] for preset in sorted(WORLD_SYNTH_PRESETS)
        }
        drumsynth_patches = sorted(s.id for s in list_samples(category="drumsynth"))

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
                "parameters": param_meta(
                    Synth.__init__,
                    specs=synth_specs,
                    extra_ranges={
                        "num_voices": (1.0, None),
                        "oversample": (1.0, 4.0),
                        **_VOICE_MOD_RANGES,
                    },
                    extra_choices=_VOICE_MOD_CHOICES,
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
                "capabilities": _derive_capabilities(SubtractiveSynth.render),
                "parameters": param_meta(
                    SubtractiveSynth.__init__,
                    specs=sub_specs,
                    extra_ranges={
                        "unison_voices": (1.0, 5.0),
                        "num_voices": (1.0, None),
                        "oversample": (1.0, 4.0),
                    },
                    extra_choices={"adaptive_oversample": [False, True]},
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
                "capabilities": _derive_capabilities(FMSynth.render),
                "parameters": param_meta(
                    FMSynth.__init__,
                    specs=fm_specs,
                    extra_ranges={
                        "algorithm": (1.0, 8.0),
                        "num_voices": (1.0, None),
                        "oversample": (1.0, 4.0),
                    },
                    extra_choices={"adaptive_oversample": [False, True]},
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
                "capabilities": _derive_capabilities(DrawbarOrgan.render),
                "parameters": param_meta(
                    DrawbarOrgan.__init__,
                    specs=organ_specs,
                    extra_ranges={
                        "num_voices": (1.0, None),
                        "oversample": (1.0, 4.0),
                    },
                    extra_choices={"adaptive_oversample": [False, True]},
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
            "PhysicalSynth": {
                "name": "PhysicalSynth",
                "kind": "instrument",
                "engine": "faust",
                "category": "synth",
                "tags": [
                    "faust",
                    "polyphonic",
                    "synth",
                    "physical",
                    "modal",
                    "karplus-strong",
                ],
                "presets": sorted(PHYSICAL_PRESETS),
                "capabilities": _derive_capabilities(PhysicalSynth.render),
                "parameters": param_meta(
                    PhysicalSynth.__init__,
                    specs=phys_specs,
                    extra_ranges={
                        "num_voices": (1.0, None),
                        "oversample": (1.0, 4.0),
                        **_VOICE_MOD_RANGES,
                    },
                    extra_choices=_VOICE_MOD_CHOICES,
                ),
                "render_parameters": param_meta(
                    PhysicalSynth.render,
                    specs=phys_specs,
                    extra_ranges={
                        "duration_beats": (0.0, None),
                        "duration_seconds": (0.0, None),
                        "tail_seconds": (0.0, None),
                        "oversample": (1.0, 4.0),
                        "slide_time_ms": (0.0, None),
                    },
                ),
                "parameter_specs": _serialize_specs(phys_specs),
                "render_kind": "notes",
                "description": "Parameterized exciter + resonator physical-modeling Faust synthesizer (mallet/pluck/bow/breath/noise x string/beam/membrane/plate/tube/modal_bank).",
            },
            "SpectralSynth": {
                "name": "SpectralSynth",
                "kind": "instrument",
                "engine": "sms",
                "category": "synth",
                "tags": [
                    "sms",
                    "spectral",
                    "additive",
                    "resynthesis",
                    "polyphonic",
                    "synth",
                ],
                "presets": sorted(SPECTRAL_PRESETS),
                "capabilities": _derive_capabilities(SpectralSynth.render),
                "parameters": param_meta(
                    SpectralSynth.__init__,
                    specs=spec_specs,
                    extra_ranges={
                        "num_partials": (1.0, 256.0),
                        "attack_s": (0.001, 10.0),
                        "decay_s": (0.0, 10.0),
                        "sustain": (0.0, 1.0),
                        "release_s": (0.001, 10.0),
                        "filter_env_amount": (-1.0, 1.0),
                        "filter_attack_s": (0.001, 10.0),
                        "filter_decay_s": (0.0, 10.0),
                        "filter_sustain": (0.0, 1.0),
                        "filter_release_s": (0.001, 10.0),
                        "scan_speed": (0.0, 16.0),
                        **_VOICE_MOD_RANGES,
                    },
                    extra_choices={
                        "filter_mode": ("lowpass", "highpass", "bandpass", "notch"),
                        **_VOICE_MOD_CHOICES,
                    },
                ),
                "render_parameters": param_meta(
                    SpectralSynth.render,
                    specs=spec_specs,
                    extra_ranges={
                        "duration_beats": (0.0, None),
                        "duration_seconds": (0.0, None),
                        "tail_seconds": (0.0, None),
                    },
                ),
                "parameter_specs": _serialize_specs(spec_specs),
                "render_kind": "notes",
                "description": "Polyphonic additive / SMS spectral resynthesis instrument with harmonic/noise mix, tilt, odd/even balance, inharmonicity, formant shift, and time freeze.",
            },
            "ElectricPianoEngine": {
                "name": "ElectricPianoEngine",
                "kind": "instrument",
                "engine": "faust",
                "category": "keys",
                "tags": [
                    "keys",
                    "electric_piano",
                    "rhodes",
                    "wurlitzer",
                    "clavinet",
                    "piano",
                    "faust",
                ],
                "presets": sorted(ELECTRIC_PIANO_PRESETS),
                "capabilities": _derive_capabilities(ElectricPianoEngine.render),
                "parameters": param_meta(
                    ElectricPianoEngine.__init__,
                    specs=ep_specs,
                    extra_choices={
                        "model": ("tine", "reed", "clavinet", "acoustic_piano"),
                    },
                ),
                "render_parameters": param_meta(
                    ElectricPianoEngine.render,
                    specs=ep_specs,
                    extra_ranges={
                        "duration_beats": (0.0, None),
                        "duration_seconds": (0.0, None),
                        "tail_seconds": (0.0, None),
                    },
                ),
                "parameter_specs": _serialize_specs(ep_specs),
                "render_kind": "notes",
                "description": "Dedicated Faust JIT electric and acoustic piano engine (tine/reed/clavinet/acoustic_piano) with tine_bell, bark, key_click, damper_noise, and stereo tremolo.",
            },
            "DrumSynth": {
                "name": "DrumSynth",
                "kind": "instrument",
                "engine": "python",
                "category": "drums",
                "tags": [
                    "drums",
                    "drum_synth",
                    "percussion",
                    "synthesized",
                    "choke",
                    "ds",
                ],
                "presets": list(DRUM_SYNTH_MODELS),
                "capabilities": _derive_capabilities(DrumSynth.render),
                "parameters": param_meta(DrumSynth.__init__, specs=ds_specs),
                "render_parameters": param_meta(
                    DrumSynth.render,
                    specs=ds_specs,
                    extra_ranges={
                        "duration_beats": (0.0, None),
                        "duration_seconds": (0.0, None),
                        "tail_seconds": (0.0, None),
                    },
                ),
                "parameter_specs": _serialize_specs(ds_specs),
                "render_kind": "notes",
                "description": "Modular pure-Python drum synthesizer with 7 voice models, .ds patch loader, choke groups, per-pad FX, automation, and multi-out render_stems().",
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
                "description": "General MIDI & studio SF2 playback (vendored meltysynth / optional fluidsynth).",
            },
            "SFZInstrument": {
                "name": "SFZInstrument",
                "kind": "instrument",
                "engine": "sfz",
                "category": "sfz",
                "tags": [
                    "sfz",
                    "multi-sample",
                    "studio",
                    "velocity-layered",
                    "round-robin",
                ],
                "presets": sorted(list_starter_sfz()),
                "banks": sorted(SFZ_BANK_REGISTRY),
                "studio_banks": studio_sfz_banks,
                "capabilities": _derive_capabilities(SFZInstrument.render),
                "parameters": param_meta(
                    SFZInstrument.__init__,
                    specs=sfz_specs,
                    extra_ranges={
                        "active_keyswitch": (0.0, 127.0),
                        "release_override": (0.002, None),
                    },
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
                "description": "Pure-Python multi-sample SFZ playback with velocity layers, round-robins, and keyswitches.",
            },
            "DrumKit": {
                "name": "DrumKit",
                "kind": "instrument",
                "engine": "procedural",
                "category": "drums",
                "namespace": "drum_kit",
                "tags": ["drums", *drum_tags],
                "presets": drum_presets_bare,
                "qualified_presets": drum_presets_qualified,
                "capabilities": _derive_capabilities(DrumKit.render),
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
                "capabilities": _derive_capabilities(SampleInstrument.render),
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
                "parameters": param_meta(
                    MultiZoneSampler.__init__,
                    specs=multizone_specs,
                    extra_ranges={
                        "resonance_db": (0.0, None),
                        "choke_fade_ms": (0.5, 500.0),
                        **_VOICE_MOD_RANGES,
                    },
                    extra_choices=_VOICE_MOD_CHOICES,
                ),
                "render_parameters": param_meta(
                    MultiZoneSampler.render,
                    specs=multizone_specs,
                    extra_ranges={
                        "duration_beats": (0.0, None),
                        "duration_seconds": (0.0, None),
                        "tail_seconds": (0.0, None),
                    },
                ),
                "parameter_specs": _serialize_specs(multizone_specs),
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
                        **_VOICE_MOD_RANGES,
                    },
                    extra_choices={
                        "grain_rate_note": _GRAIN_NOTE_CHOICES,
                        "grain_size_note": _GRAIN_NOTE_CHOICES,
                        **_VOICE_MOD_CHOICES,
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
                "capabilities": _derive_capabilities(BeatSlicer.render),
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
                "capabilities": _derive_capabilities(WavetableSynth.render),
                "parameters": param_meta(
                    WavetableSynth.__init__,
                    specs=wt_specs,
                    extra_ranges={
                        "flt_attack_s": (0.0, None),
                        "flt_decay_s": (0.0, None),
                        "flt_sustain": (0.0, 1.0),
                        "flt_release_s": (0.0, None),
                        **_VOICE_MOD_RANGES,
                    },
                    extra_choices=_VOICE_MOD_CHOICES,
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
                "description": "Polyphonic multi-frame mipmap wavetable synth with warp modes, unison, dual oscillators, sub, multi-mode filter, and modulation matrix.",
            },
            "SFX": {
                "name": "SFX",
                "kind": "instrument",
                "engine": "faust",
                "category": "sfx",
                "namespace": "faust_sfx",
                "tags": ["faust", "one-shot", "sfx"],
                "presets": sorted(SFX_PRESETS),
                "qualified_presets": [f"faust_sfx:{p}" for p in sorted(SFX_PRESETS)],
                "preset_parameters": sfx_preset_params,
                "capabilities": _derive_capabilities(SFX.render),
                "parameters": param_meta(
                    SFX.render,
                    extra_ranges={"duration_seconds": (0.0, None)},
                ),
                "render_parameters": param_meta(
                    SFX.render,
                    extra_ranges={"duration_seconds": (0.0, None)},
                ),
                "render_kind": "one_shot",
                "description": (
                    "Procedural Faust one-shot SFX (risers, impacts, drops). "
                    "Bare preset names work directly with SFX.render(); use 'faust_sfx:' with resolve_sfx()."
                ),
            },
            "Foley": {
                "name": "Foley",
                "kind": "instrument",
                "engine": "procedural",
                "category": "foley",
                "namespace": "foley",
                "tags": ["one-shot", "foley", "sfx"],
                "presets": sorted(FOLEY_PRESETS),
                "qualified_presets": [f"foley:{p}" for p in sorted(FOLEY_PRESETS)],
                "capabilities": _derive_capabilities(render_foley),
                "parameters": [],
                "render_parameters": param_meta(render_foley),
                "render_kind": "one_shot",
                "description": (
                    "Procedural cartoon/foley one-shots via render_foley(kind). "
                    "Bare preset names work directly; use 'foley:' with resolve_sfx()."
                ),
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
                "parameters": param_meta(StudioBundle.__init__),
                "render_parameters": [],
                "render_kind": "named_methods",
                "description": "Dry studio/cinematic SF2 & multi-sample SFZ instruments (named methods & studio roles; pair with FXChain/create_studio_session(..., genre=...)).",
            },
            "render_drumsynth": {
                "name": "render_drumsynth",
                "kind": "instrument",
                "engine": "drumsynth",
                "category": "drums",
                "tags": ["drums", "drumsynth", "one-shot", "procedural"],
                "presets": drumsynth_patches,
                "capabilities": _derive_capabilities(render_drumsynth),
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
                "kind": "instrument",
                "engine": "procedural",
                "category": "sfx",
                "namespace": "drum_kit",
                "tags": ["drums", "sfx", "one-shot", "procedural"],
                "presets": list(_DESIGN_SOUND_KINDS),
                "qualified_presets": [f"drum_kit:{k}" for k in _DESIGN_SOUND_KINDS],
                "capabilities": _derive_capabilities(design_sound),
                "parameters": param_meta(design_sound),
                "render_parameters": param_meta(design_sound),
                "render_kind": "one_shot",
                "description": (
                    "Custom procedural drum/SFX one-shot designer. "
                    "Bare preset names work directly with design_sound(); use 'drum_kit:' with resolve_sfx()."
                ),
            },
            "render_kicker": {
                "name": "render_kicker",
                "kind": "instrument",
                "engine": "procedural",
                "category": "drums",
                "tags": ["drums", "kick", "one-shot", "procedural"],
                "presets": [],
                "capabilities": _derive_capabilities(render_kicker),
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
                "kind": "instrument",
                "engine": "procedural",
                "category": "sfx",
                "namespace": "sfxr",
                "tags": ["sfx", "retro", "8-bit", "one-shot", "procedural"],
                "presets": list(_SFXR_PRESETS),
                "qualified_presets": [f"sfxr:{p}" for p in _SFXR_PRESETS],
                "capabilities": _derive_capabilities(render_sfxr),
                "parameters": param_meta(
                    render_sfxr,
                    extra_ranges={"duration_seconds": (0.0, None)},
                ),
                "render_parameters": param_meta(
                    render_sfxr,
                    extra_ranges={"duration_seconds": (0.0, None)},
                ),
                "render_kind": "one_shot",
                "description": (
                    "Procedural retro 8-bit game SFX synthesizer. "
                    "Bare preset names work directly with render_sfxr(); use 'sfxr:' with resolve_sfx()."
                ),
            },
            "sms_synth": {
                "name": "sms_synth",
                "kind": "generator",
                "engine": "sms",
                "category": "synth",
                "tags": ["sms", "spectral", "resynthesis", "synth"],
                "presets": list(_SMS_FUNCTIONS),
                "capabilities": _derive_capabilities(synthesize_sms),
                "parameters": param_meta(
                    synthesize_sms,
                    extra_ranges={
                        "harmonic_gain": (0.0, None),
                        "noise_gain": (0.0, None),
                    },
                ),
                "render_parameters": param_meta(
                    synthesize_sms,
                    extra_ranges={
                        "harmonic_gain": (0.0, None),
                        "noise_gain": (0.0, None),
                    },
                ),
                "render_kind": "resynthesis",
                "description": "Spectral Modeling Synthesis (sinusoidal + stochastic FFT resynthesis).",
            },
            "InstrumentRack": {
                "name": "InstrumentRack",
                "kind": "instrument",
                "engine": "rack",
                "category": "rack",
                "tags": ["rack", "layer", "split", "velocity", "selector", "composite"],
                "presets": [],
                "capabilities": _derive_capabilities(InstrumentRack.render),
                "parameters": param_meta(
                    InstrumentRack.__init__,
                    extra_ranges={
                        "selector": (0.0, 127.0),
                        "gain_db": (-60.0, 24.0),
                    },
                ),
                "render_parameters": param_meta(
                    InstrumentRack.render,
                    extra_ranges={
                        "duration_beats": (0.0, None),
                        "duration_seconds": (0.0, None),
                        "tail_seconds": (0.0, None),
                    },
                ),
                "parameter_specs": _serialize_specs(
                    getattr(InstrumentRack, "default_parameter_specs", dict)()
                ),
                "render_kind": "notes",
                "description": "Composite multi-layer instrument rack with key/velocity splits, chain selector, and per-layer FX.",
            },
        }
        from vibewhl.instruments.aquanode_drums import (
            AQUA_DRUMKIT_ENGINES,
            SAMPLE_FOUNDRY_MODES,
            Acid303Synth,
            AquaDrumkitSynth,
            CoveGrooveSynth,
            Drum808Synth,
            Drum909Synth,
            DrumMorpherSynth,
            DrumResynthesizerSynth,
            FrequencyDrawerSynth,
            GrainFreezeSynth,
            GranulateSynth,
            MultipartSamplerSynth,
            PhraseMakerSynth,
            RawDataSynth,
            SampleFoundrySynth,
            SlicerSynth,
        )
        from vibewhl.instruments.aquanode_physical import (
            PIANO_VOICINGS,
            WIND_MODELS,
            AcousticGuitarSynth,
            BowedSynth,
            CelloSynth,
            ClarinetSynth,
            DrawbarOrganSynth,
            ElectricGuitarSynth,
            ElectricPianoSynth,
            PianoModelSynth,
            PluckHarpSynth,
            SitarSynth,
            StringsSectionSynth,
            WindSynth,
        )
        from vibewhl.instruments.aquanode_synths import (
            DX7_FACTORY_PATCHES,
            PHIZM_ARCHETYPES,
            TABLA_BOLS,
            TIDEBREEZE_WAVES,
            AliasSynth,
            AlphaBetaSynth,
            CombWeaveSynth,
            DropletsSynth,
            DX7Synth,
            FM12Synth,
            PhizmOscSynth,
            SampleFieldSynth,
            SoundscapeEcologySynth,
            TablaSynth,
            TidebreezeSynth,
        )
        from vibewhl.instruments.aquanode_synths_ext import (
            CZ_SHAPES,
            WARP_OSC_MODES,
            WAVETABLE_MORPH_MODES,
            AdditiveKeysSynth,
            AdditiveWavetableSynth,
            AM20Synth,
            AquanovaSynth,
            AquatiqueSynth,
            AquaVibrioSynth,
            ChordWavetableSynth,
            DualVCOSynth,
            FormantFMSynth,
            GrowlSynth,
            PhaseDistortSynth,
            PhizmoSynth,
            ReflexSynth,
            SoftPadSynth,
            SummerWindsSynth,
            SupersawSynth,
            SyncOscSynth,
            VirtualK5Synth,
            VitaSynth,
            WarpOscSynth,
            WavefoldSynth,
            WavetableMorphSynth,
        )
        from vibewhl.instruments.downspout_physical_drums import (
            BUBBLES_MODES,
            CANTICLE_VOWELS,
            BoreSynth,
            BubblesSynth,
            CanticleSynth,
            ClatterSynth,
            DownspoutDrumkitSynth,
            FontanaSynth,
            MokaSynth,
            MonochordSynth,
            PlankSynth,
            QuartetSynth,
            SyrinxSynth,
            ThumperSynth,
            TopsSynth,
            WheelhouseSynth,
        )
        from vibewhl.instruments.downspout_synths import (
            BasilicoSynth,
            CampioneSynth,
            FathomSynth,
            FloozySynth,
            GenieSynth,
            GremlinSynth,
            MagnetoSynth,
            MosaicSynth,
            PaddySynth,
            PrattSynth,
            SnatchSynth,
            StrataSynth,
            TrajectorySynth,
            TuneySynth,
        )
        from vibewhl.instruments.swtd_drums import (
            DAMPF_PRESETS,
            DAUERWELLE_KITS,
            DICHT_PRESETS,
            DRUMFRUIT_KITS,
            FRANZBAER_PRESETS,
            HD0815_PRESETS,
            HEXENKESSEL_KITS,
            HEXER_ENGINES,
            SIX_MACHINES_SAT_MODES,
            T000R_MODES,
            CollapseDrumSynth,
            DampfDrumSynth,
            DauerwelleDrumSynth,
            DichtDrumSynth,
            DrumfruitSynth,
            EndegelaendeDrumSynth,
            HD0815DrumSynth,
            HerzrasenDrumSynth,
            HexenkesselDrumSynth,
            HexerDrumSynth,
            MFFranzbrDrumSynth,
            Pilsner23DrumSynth,
            SixMachinesDrumSynth,
            T000RDrumSynth,
        )
        from vibewhl.instruments.swtd_physical import (
            FLUEGELSCHLAG_PRESETS,
            GRAIN_PIANO_PRESETS,
            HEILANDZACK_PULLS,
            HEILIGS_BLECHLE_VOICES,
            HEISSE_LUFT_VOICES,
            NACHTEULE_PRESETS,
            PEQUOD_PRESETS,
            PUSTEKUCHEN_INSTRUMENTS,
            SAITENSPRUNG_MODES,
            SANDMAN_MODES,
            TRAUERKLOSS_MAQAMS,
            WUESTENWIND_MAQAMS,
            FluegelschlagSynth,
            GrainPianoSynth,
            HeilandzackSynth,
            HeiligsBlechleSynth,
            HeisseLuftSynth,
            NachteuleSynth,
            PequodSynth,
            PustekuchenSynth,
            SaitensprungSynth,
            SandmanSynth,
            TrauerklossSynth,
            WuestenwindSynth,
        )
        from vibewhl.instruments.swtd_synths_analog import (
            AR5CH_PRESETS,
            BA55_FILTER_MODES,
            BA55_PRESETS,
            BRUTKASTEN_PRESETS,
            DIGGATONI_FILTERS,
            DIGGATONI_MACHINES,
            DIGGATONI_PRESETS,
            DOPPELKOPF_MODES,
            DOPPELKOPF_PRESETS,
            FR4NKY_PRESETS,
            GARGOYLE_CHIPS,
            GELENKBUSFAHRER_PRESETS,
            HEULSUSE_PRESETS,
            MATRATZE_FILTER_MODES,
            MATRATZE_PRESETS,
            OBERBUERGERMEISTER_PRESETS,
            PAPAGEI_PRESETS,
            PONYHOF_PRESETS,
            PROBLEM6_PRESETS,
            STABLO9000_PRESETS,
            VORSPIEL_MULTI_MODES,
            VORSPIEL_PRESETS,
            Ar5chSynth,
            Ba55Synth,
            BrutkastenSynth,
            DiggatoniSynth,
            DoppelkopfSynth,
            Fr4nkySynth,
            GargoyleSynth,
            GelenkbusfahrerSynth,
            HeulsuseSynth,
            MatratzeSynth,
            OberbuergermeisterSynth,
            PapageiSynth,
            PonyhofSynth,
            Problem6Synth,
            Stablo9000Synth,
            SzpiegSynth,
            VorspielSynth,
        )
        from vibewhl.instruments.swtd_synths_digital import (
            CHORD_RUN_SOUNDS,
            DR34MLESS_PRESETS,
            FIKH_ALGORITHMS,
            INSERT_COIN_SOUNDS,
            JD_NEIN_PRESETS,
            KIRRE_PRESETS,
            MONSUN_PRESETS,
            OASE_PRESETS,
            OFFWORLD_PRESETS,
            PROBLEM10_PRESETS,
            PROBLEM10_REVS,
            PROBLEM12_PRESETS,
            SCHULTZ_PRESETS,
            STRANGER_PRESETS,
            SUPER_GEMEIN_PRESETS,
            SUPERLOVA_PRESETS,
            UNFASSBAR_MODES,
            UNFASSBAR_PRESETS,
            YR1998_PRESETS,
            ChordRunSynth,
            Dr34mlessSynth,
            FikhStSynth,
            InsertCoinSynth,
            JdNeinSynth,
            KirreSynth,
            MonsunSynth,
            OaseSynth,
            OffworldSynth,
            Problem10Synth,
            Problem12Synth,
            SchultzSynth,
            StrangerSynth,
            SuperGemeinSynth,
            SuperlovaSynth,
            UnfassbarMSynth,
            Yr1998Synth,
        )
        from vibewhl.instruments.swtd_synths_poly import (
            CRUISE_PRESETS,
            CRUISE_ROUTINGS,
            DROHNE_MODES,
            DROHNE_PRESETS,
            F1VE_PRESETS,
            GALA_SH1T_PRESETS,
            HARTERMIST_PRESETS,
            HOLYMOLY_PRESETS,
            HOLZWEG_ORDERS,
            HOLZWEG_PRESETS,
            HYDRATE_MUTATORS,
            HYDRATE_PRESETS,
            KONSEQUENT37_PRESETS,
            PIPAPO_PRESETS,
            REEVES_PRESETS,
            SAUNA_PRESETS,
            SOLARIUM23A_PRESETS,
            SUEDPOL1A_CONFIGS,
            SUEDPOL1A_PRESETS,
            TREEGONE_FILTERS,
            TREEGONE_PRESETS,
            UBOOT_PRESETS,
            ULIS_DMNA_PRESETS,
            CruiseSynth,
            DrohneSynth,
            F1veSynth,
            GalaSh1tSynth,
            HartermistSynth,
            HolymolySynth,
            HolzwegSynth,
            HydrateSynth,
            Konsequent37Synth,
            PipapoSynth,
            ReevesSynth,
            SaunaSynth,
            Solarium23ASynth,
            Suedpol1ASynth,
            TreegoneSynth,
            UBootSynth,
            UlisDmnaSynth,
        )

        aquanode_specs: tuple[
            tuple[str, type[Any], str, list[str], list[str], str], ...
        ] = (
            (
                "DX7Synth",
                DX7Synth,
                "synth",
                ["aquanode", "fm", "dx7", "6op", "syx", "polyphonic", "synth"],
                sorted(DX7_FACTORY_PATCHES),
                "Clean-room 6-operator PM/FM synthesizer supporting all 32 Yamaha DX7 algorithms, feedback, per-op EG, and .syx bank loading.",
            ),
            (
                "AliasSynth",
                AliasSynth,
                "synth",
                ["aquanode", "aliasing", "nyquist", "lofi", "wavefold", "synth"],
                [],
                "Deliberately non-anti-aliased Nyquist-folding synthesizer with sine FM modulator, wavefolder, and bit-depth reduction.",
            ),
            (
                "AlphaBetaSynth",
                AlphaBetaSynth,
                "synth",
                ["aquanode", "va", "liquid-filter", "chorus", "fxp", "synth"],
                [],
                "Smooth liquid-filter virtual-analog synthesizer with Classic/Native filter character, stereo BBD chorus, and .fxp preset support.",
            ),
            (
                "CombWeaveSynth",
                CombWeaveSynth,
                "synth",
                ["aquanode", "additive", "partials", "comb", "experimental", "synth"],
                ["equidistant", "exponential", "harmonic"],
                "Experimental dual-bank additive synthesizer with up to 128 sine partials, equidistant/exponential/harmonic spacing, note-lock, and mirroring.",
            ),
            (
                "DropletsSynth",
                DropletsSynth,
                "synth",
                ["aquanode", "water", "droplets", "bubbles", "physical", "ambient"],
                ["droplet", "stream", "river"],
                "Physical water-droplet and Minnaert bubble acoustics synthesizer with splash density and droplet/stream/river modes.",
            ),
            (
                "FM12Synth",
                FM12Synth,
                "synth",
                ["aquanode", "fm", "12op", "matrix", "polyphonic", "synth"],
                ["parallel_pairs", "cascade", "oceanic_cluster", "metallic_bell"],
                "12-operator PM/FM synthesizer with configurable modulation matrix, selectable waveforms, and integrated stereo chorus.",
            ),
            (
                "PhizmOscSynth",
                PhizmOscSynth,
                "synth",
                ["aquanode", "wavetable", "transwave", "vital", "polyphonic", "synth"],
                list(PHIZM_ARCHETYPES),
                "Dual-oscillator transwave wavetable synthesizer with 12 seeded archetypes, position envelopes, filter, chorus, and .vital wavetable import.",
            ),
            (
                "SampleFieldSynth",
                SampleFieldSynth,
                "sampler",
                ["aquanode", "generative", "sampler", "sample-pool", "ambient"],
                [],
                "Polyphonic generative sample-pool synthesizer chaining random buffers with randomized pan, rate, level, and per-voice echo.",
            ),
            (
                "SoundscapeEcologySynth",
                SoundscapeEcologySynth,
                "ambient",
                [
                    "aquanode",
                    "soundscape",
                    "biophony",
                    "geophony",
                    "anthrophony",
                    "ecology",
                ],
                [],
                "Procedural soundscape ecology synthesizer blending Biophony (crickets/frogs/birds), Geophony (rain/wind), and Anthrophony (drones).",
            ),
            (
                "TidebreezeSynth",
                TidebreezeSynth,
                "synth",
                ["aquanode", "rompler", "spectral", "pad", "aquatic", "synth"],
                list(TIDEBREEZE_WAVES),
                "Dual-layer spectral-recipe ROMpler synthesizer with 8 built-in factory waves, filter, and stereo chorus.",
            ),
            (
                "TablaSynth",
                TablaSynth,
                "drums",
                ["aquanode", "tabla", "percussion", "physical", "world", "drums"],
                list(TABLA_BOLS),
                "Physically modelled dual-drum (bayan + dayan) tabla synthesizer with bol articulations, velocity pitch slide, and sympathetic ring.",
            ),
            # Wave 2 Extended Synths (22)
            (
                "AM20Synth",
                AM20Synth,
                "synth",
                ["aquanode", "ms20", "va", "ringmod", "synth"],
                [],
                "MS-20 semi-modular 2-VCO synthesizer with self-oscillating resonant HP/LP filter pair and ring mod.",
            ),
            (
                "AquaVibrioSynth",
                AquaVibrioSynth,
                "synth",
                ["aquanode", "virus", "hypersaw", "va", "synth"],
                [],
                "Virus TI-style VA/wavetable hypersaw synthesizer with dual resonant filters and saturation.",
            ),
            (
                "AquanovaSynth",
                AquanovaSynth,
                "synth",
                ["aquanode", "supernova", "formant", "va", "synth"],
                [],
                "Supernova II-style 3-oscillator synth with ring mod, filter, and vocoder-style formant bank.",
            ),
            (
                "AquatiqueSynth",
                AquatiqueSynth,
                "synth",
                ["aquanode", "massive", "wavetable", "synth"],
                [],
                "Massive-style triple-wavetable synthesizer with spectral recipes and LFO modulation routing.",
            ),
            (
                "AdditiveKeysSynth",
                AdditiveKeysSynth,
                "synth",
                ["aquanode", "additive", "keys", "formant", "synth"],
                [],
                "4-envelope additive harmonic engine with vowel formant filter.",
            ),
            (
                "PhizmoSynth",
                PhizmoSynth,
                "synth",
                ["aquanode", "fizmo", "transwave", "wavetable", "synth"],
                [],
                "4-voice transwave FIZMO-style evolving wavetable synthesizer.",
            ),
            (
                "VitaSynth",
                VitaSynth,
                "synth",
                ["aquanode", "vital", "wavetable", "warp", "fm", "synth"],
                [],
                "Vital-compatible multi-osc wavetable synth with spectral warp, bend, sync, FM, and .vital preset import.",
            ),
            (
                "VirtualK5Synth",
                VirtualK5Synth,
                "synth",
                ["aquanode", "k5", "additive", "harmonics", "synth"],
                [],
                "Kawai K5-style additive harmonic bank synth with odd/even envelope shaping.",
            ),
            (
                "ReflexSynth",
                ReflexSynth,
                "synth",
                ["aquanode", "fm", "pm", "polyphonic", "synth"],
                [],
                "FM / phase-modulation poly synth with feedback and operator ratio controls.",
            ),
            (
                "SupersawSynth",
                SupersawSynth,
                "synth",
                ["aquanode", "supersaw", "trance", "unison", "synth"],
                [],
                "7-saw detuned A/B morphing supersaw synthesizer with stereo spread.",
            ),
            (
                "GrowlSynth",
                GrowlSynth,
                "synth",
                [
                    "aquanode",
                    "growl",
                    "dubstep",
                    "colorbass",
                    "formant",
                    "ott",
                    "synth",
                ],
                [],
                "Colorbass / dubstep formula wavetable synth with vowel formant morph and 3-band OTT squash.",
            ),
            (
                "DualVCOSynth",
                DualVCOSynth,
                "synth",
                ["aquanode", "jx10", "vco", "sync", "chorus", "synth"],
                [],
                "JX-10 style dual VCO/DCO synthesizer with cross-mod, hard sync, and stereo chorus.",
            ),
            (
                "PhaseDistortSynth",
                PhaseDistortSynth,
                "synth",
                ["aquanode", "cz", "phase-distortion", "synth"],
                list(CZ_SHAPES),
                "Casio CZ-style phase distortion synth with DCW envelope and 8 classic/resonant shapes.",
            ),
            (
                "FormantFMSynth",
                FormantFMSynth,
                "synth",
                ["aquanode", "formant", "fm", "vocal", "synth"],
                [],
                "8 voiced + 8 noise formant FM parallel bank synthesizer.",
            ),
            (
                "ChordWavetableSynth",
                ChordWavetableSynth,
                "synth",
                ["aquanode", "chord", "wavetable", "voicing", "synth"],
                [],
                "16-voice chord-stacked wavetable engine with inversion and stereo voicing spread.",
            ),
            (
                "AdditiveWavetableSynth",
                AdditiveWavetableSynth,
                "synth",
                ["aquanode", "additive", "wavetable", "synth"],
                [],
                "Direct harmonic-spectrum-to-wavetable synthesizer.",
            ),
            (
                "WavetableMorphSynth",
                WavetableMorphSynth,
                "synth",
                ["aquanode", "wavetable", "morph", "spectral", "cepstral", "synth"],
                list(WAVETABLE_MORPH_MODES),
                "Dual-table morph synthesizer supporting 8 time/spectral/cepstral morph modes.",
            ),
            (
                "WavefoldSynth",
                WavefoldSynth,
                "synth",
                ["aquanode", "buchla", "west-coast", "wavefolder", "lpg", "synth"],
                [],
                "West-Coast Buchla-style FM + multi-stage wavefolder + low-pass gate synthesizer.",
            ),
            (
                "SyncOscSynth",
                SyncOscSynth,
                "synth",
                ["aquanode", "hard-sync", "oscillator", "synth"],
                [],
                "Hard-sync master/slave oscillator with pitch-envelope sweep.",
            ),
            (
                "WarpOscSynth",
                WarpOscSynth,
                "synth",
                ["aquanode", "warp", "phase", "unison", "synth"],
                list(WARP_OSC_MODES),
                "7-mode phase-warping oscillator with stereo unison.",
            ),
            (
                "SoftPadSynth",
                SoftPadSynth,
                "synth",
                ["aquanode", "pad", "ambient", "chorus", "synth"],
                [],
                "Lush detuned pad engine with slow filter drift and stereo air.",
            ),
            (
                "SummerWindsSynth",
                SummerWindsSynth,
                "synth",
                ["aquanode", "chime", "wind-bell", "modal", "ambient"],
                [],
                "Wind-bell / chime modal resonance and gentle breeze noise synthesizer.",
            ),
            # Wave 2 Physical Modeling (12)
            (
                "AcousticGuitarSynth",
                AcousticGuitarSynth,
                "physical",
                ["aquanode", "guitar", "acoustic", "karplus-strong", "physical"],
                [],
                "6-string waveguide/Karplus-Strong acoustic guitar with body air/top resonances, strum timing, and palm mute.",
            ),
            (
                "ElectricGuitarSynth",
                ElectricGuitarSynth,
                "physical",
                ["aquanode", "guitar", "electric", "amp", "physical"],
                [],
                "6-string waveguide electric guitar with magnetic pickup comb filtering and amp/cab saturation.",
            ),
            (
                "CelloSynth",
                CelloSynth,
                "physical",
                ["aquanode", "cello", "strings", "bowed", "physical"],
                ["arco", "pizzicato"],
                "Bowed Helmholtz stick-slip cello with resonant body mode bank and arco/pizzicato modes.",
            ),
            (
                "StringsSectionSynth",
                StringsSectionSynth,
                "physical",
                ["aquanode", "strings", "orchestral", "ensemble", "physical"],
                [],
                "8-player stereo string ensemble with micro-detuning, bow pressure, and room width.",
            ),
            (
                "ClarinetSynth",
                ClarinetSynth,
                "physical",
                ["aquanode", "clarinet", "woodwind", "reed", "physical"],
                [],
                "Single-reed nonlinear reflection and cylindrical bore waveguide clarinet.",
            ),
            (
                "WindSynth",
                WindSynth,
                "physical",
                ["aquanode", "wind", "flute", "pan-flute", "clarinet", "physical"],
                list(WIND_MODELS),
                "Selectable flute, pan_flute, and clarinet breath-jet / reed physical models.",
            ),
            (
                "SitarSynth",
                SitarSynth,
                "physical",
                ["aquanode", "sitar", "jawari", "world", "physical"],
                [],
                "Jawari curved-bridge buzzing sitar with 11 sympathetic resonant strings.",
            ),
            (
                "BowedSynth",
                BowedSynth,
                "physical",
                ["aquanode", "bowed", "string", "physical"],
                [],
                "Generalized bowed string/bar physical model with bow force, position, and velocity.",
            ),
            (
                "PluckHarpSynth",
                PluckHarpSynth,
                "physical",
                ["aquanode", "harp", "plucked", "karplus-strong", "physical"],
                [],
                "Karplus-Strong concert harp with damping, brightness, and sympathetic ring.",
            ),
            (
                "DrawbarOrganSynth",
                DrawbarOrganSynth,
                "physical",
                ["aquanode", "organ", "hammond", "leslie", "drawbar"],
                [],
                "9-drawbar Hammond organ with 2nd/3rd percussion, key click, and rotary Leslie modulation.",
            ),
            (
                "ElectricPianoSynth",
                ElectricPianoSynth,
                "physical",
                ["aquanode", "rhodes", "wurlitzer", "epiano", "tine", "physical"],
                [],
                "Rhodes/Wurlitzer tine electric piano with hammer hardness, pickup asymmetry, tube warmth, and vibrato.",
            ),
            (
                "PianoModelSynth",
                PianoModelSynth,
                "physical",
                ["aquanode", "piano", "grand", "felt", "physical"],
                list(PIANO_VOICINGS),
                "Multi-string coupled piano physical model with 5 voicings and sympathetic strings.",
            ),
            # Wave 2 Drums, Samplers & Resynthesis (15)
            (
                "Acid303Synth",
                Acid303Synth,
                "synth",
                ["aquanode", "303", "acid", "bass", "diode-ladder"],
                ["saw", "square"],
                "Calibrated 303 acid bassline with 18 dB/oct diode-ladder filter, slide/glide, and accent.",
            ),
            (
                "Drum808Synth",
                Drum808Synth,
                "drums",
                ["aquanode", "808", "drum-machine", "analog", "drums"],
                [],
                "16 classic analog-modeled TR-808 drum voices mapped across MIDI notes.",
            ),
            (
                "Drum909Synth",
                Drum909Synth,
                "drums",
                ["aquanode", "909", "drum-machine", "hybrid", "drums"],
                [],
                "16 classic hybrid TR-909 drum voices mapped across MIDI notes.",
            ),
            (
                "AquaDrumkitSynth",
                AquaDrumkitSynth,
                "drums",
                ["aquanode", "drumkit", "percussion", "drums"],
                list(AQUA_DRUMKIT_ENGINES),
                "9 synthesized drum engines: kick, snap_kick, snare, clap, snappy_clap, clack, hats, snip_hats, modal_drum.",
            ),
            (
                "CoveGrooveSynth",
                CoveGrooveSynth,
                "drums",
                ["aquanode", "hardgroove", "loop", "procedural", "drums"],
                [],
                "Hardgroove 8-lane procedural drum loop generator synced to tempo and seed.",
            ),
            (
                "DrumResynthesizerSynth",
                DrumResynthesizerSynth,
                "drums",
                ["aquanode", "resynthesis", "modal", "drums"],
                [],
                "Transient + sinusoidal partials + shaped noise drum resynthesis engine.",
            ),
            (
                "DrumMorpherSynth",
                DrumMorpherSynth,
                "drums",
                ["aquanode", "morph", "spectral", "xy", "drums"],
                [],
                "4-corner XY spectral/cepstral drum morphing between kick, snare, clap, and hat archetypes.",
            ),
            (
                "GrainFreezeSynth",
                GrainFreezeSynth,
                "sampler",
                ["aquanode", "freeze", "stft", "phase-vocoder", "ambient"],
                [],
                "STFT phase-vocoder freeze and scrub synthesizer.",
            ),
            (
                "GranulateSynth",
                GranulateSynth,
                "sampler",
                ["aquanode", "granular", "cloud", "sampler"],
                [],
                "Polyphonic granular cloud synthesizer with density, grain size, pitch scatter, and stereo spread.",
            ),
            (
                "FrequencyDrawerSynth",
                FrequencyDrawerSynth,
                "synth",
                ["aquanode", "spectrogram", "additive", "canvas", "resynthesis"],
                [],
                "2D spectrogram canvas-to-audio additive synthesizer.",
            ),
            (
                "SampleFoundrySynth",
                SampleFoundrySynth,
                "sampler",
                ["aquanode", "sampler", "warp", "paulstretch", "phase-vocoder"],
                list(SAMPLE_FOUNDRY_MODES),
                "6-mode warping sampler: repitch, granular, paulstretch, phase_vocoder, formant, freeze.",
            ),
            (
                "MultipartSamplerSynth",
                MultipartSamplerSynth,
                "sampler",
                ["aquanode", "sampler", "round-robin", "multi-zone"],
                [],
                "Multi-zone / multi-layer sampler with round-robin and velocity selection.",
            ),
            (
                "RawDataSynth",
                RawDataSynth,
                "synth",
                ["aquanode", "databend", "raw-data", "experimental", "synth"],
                [],
                "Sonifies arbitrary byte buffers into pitched and rhythmic audio.",
            ),
            (
                "SlicerSynth",
                SlicerSynth,
                "sampler",
                ["aquanode", "slicer", "breaks", "stutter", "sampler"],
                [],
                "Transient-sliced beat/loop playback synth with slice reorder, reverse, and stutter.",
            ),
            (
                "PhraseMakerSynth",
                PhraseMakerSynth,
                "sampler",
                ["aquanode", "phrase", "chop", "stitch", "sampler"],
                [],
                "Micro-phrase chop-and-stitch melodic sampler/synth.",
            ),
            # Wave 4 Downspout Physical, Acoustic, Vocal & Drum/Percussion (14)
            (
                "BoreSynth",
                BoreSynth,
                "physical",
                ["downspout", "brass", "horn", "lip-reed", "physical"],
                [],
                "Physical lip-reed brass/horn waveguide synthesizer.",
            ),
            (
                "BubblesSynth",
                BubblesSynth,
                "physical",
                ["downspout", "water", "bubbles", "minnaert", "soundscape"],
                list(BUBBLES_MODES),
                "Stereo hybrid subtractive + physical water generator with 7 modes, Minnaert bubbles, drips, and 4 modal bodies.",
            ),
            (
                "CanticleSynth",
                CanticleSynth,
                "vocal",
                ["downspout", "choir", "formant", "vocal", "ensemble"],
                list(CANTICLE_VOWELS),
                "Choral/formant vocal ensemble synthesizer.",
            ),
            (
                "ClatterSynth",
                ClatterSynth,
                "drums",
                ["downspout", "percussion", "metallic", "clatter", "drums"],
                [],
                "GM-mapped synthesized percussion and metallic clatter kit.",
            ),
            (
                "DownspoutDrumkitSynth",
                DownspoutDrumkitSynth,
                "drums",
                ["downspout", "drumkit", "analog", "physical", "drums"],
                [],
                "Multi-voice analog/physical drumkit mapped across standard GM drum notes.",
            ),
            (
                "FontanaSynth",
                FontanaSynth,
                "physical",
                ["downspout", "water-harp", "fountain", "resonant", "physical"],
                [],
                "Fountain/water-harp resonant acoustic synthesizer.",
            ),
            (
                "MokaSynth",
                MokaSynth,
                "physical",
                ["downspout", "modal", "marimba", "kalimba", "percussion"],
                [],
                "Modal percussion / marimba / kalimba / metallic bar resonator synthesizer.",
            ),
            (
                "MonochordSynth",
                MonochordSynth,
                "physical",
                ["downspout", "monochord", "pythagorean", "string", "physical"],
                [],
                "Pythagorean bowed/plucked single-string resonator with harmonic nodes.",
            ),
            (
                "PlankSynth",
                PlankSynth,
                "physical",
                ["downspout", "marimba", "slit-drum", "wood", "physical"],
                [],
                "Wooden marimba/slit-drum/plank modal physical model.",
            ),
            (
                "QuartetSynth",
                QuartetSynth,
                "physical",
                ["downspout", "strings", "quartet", "chamber", "physical"],
                [],
                "4-voice chamber string quartet physical model.",
            ),
            (
                "SyrinxSynth",
                SyrinxSynth,
                "physical",
                ["downspout", "birdsong", "syrinx", "bioacoustic", "physical"],
                [],
                "Physical avian syrinx birdsong dual-membrane + tracheal tube synthesizer.",
            ),
            (
                "ThumperSynth",
                ThumperSynth,
                "drums",
                ["downspout", "sub-bass", "kick", "seismic", "drums"],
                [],
                "Sub-bass / seismic kick / membrane thumper synthesizer.",
            ),
            (
                "TopsSynth",
                TopsSynth,
                "drums",
                ["downspout", "hi-hat", "shaker", "metallic", "drums"],
                [],
                "High-frequency hi-hat/shaker/top-loop metallic percussion synthesizer.",
            ),
            (
                "WheelhouseSynth",
                WheelhouseSynth,
                "physical",
                ["downspout", "hurdy-gurdy", "drone", "bowed", "physical"],
                [],
                "Hurdy-gurdy / bowed-wheel drone & chanter physical model.",
            ),
            # Wave 4 Downspout Synthesizers, Generative & Samplers (14)
            (
                "BasilicoSynth",
                BasilicoSynth,
                "synth",
                ["downspout", "analog", "fm", "bass", "lead"],
                [],
                "Warm Italian-style analog/FM bass & lead synthesizer.",
            ),
            (
                "CampioneSynth",
                CampioneSynth,
                "sampler",
                ["downspout", "sampler", "wavetable", "multi-sample"],
                [],
                "Pitch-mapped multi-sample / procedural wavetable sampler.",
            ),
            (
                "FathomSynth",
                FathomSynth,
                "synth",
                ["downspout", "drone", "sub", "oceanic", "ambient"],
                [],
                "Deep sub-oceanic evolving drone synthesizer.",
            ),
            (
                "FloozySynth",
                FloozySynth,
                "synth",
                ["downspout", "lofi", "detuned", "pad", "chords"],
                [],
                "Lush detuned hazy lo-fi chord/pad synthesizer.",
            ),
            (
                "GenieSynth",
                GenieSynth,
                "synth",
                ["downspout", "generative", "patch", "seeded", "synth"],
                [],
                "Randomized/seeded instant patch-generating synthesizer.",
            ),
            (
                "GremlinSynth",
                GremlinSynth,
                "synth",
                ["downspout", "chaos", "glitch", "fm", "circuit-bent"],
                [],
                "Chaotic FM/noise/circuit-bent glitch synthesizer.",
            ),
            (
                "MagnetoSynth",
                MagnetoSynth,
                "synth",
                ["downspout", "electromagnetic", "hum", "coil", "tape"],
                [],
                "Electromagnetic induction / tape-hum & bowed-coil engine synthesizer.",
            ),
            (
                "MosaicSynth",
                MosaicSynth,
                "sampler",
                ["downspout", "granular", "mosaic", "resynthesis"],
                [],
                "Micro-granular / mosaic tile re-synthesizer.",
            ),
            (
                "PaddySynth",
                PaddySynth,
                "synth",
                ["downspout", "ambient", "bell", "pad", "shimmer"],
                [],
                "Shimmering ambient bell-swell & pad synthesizer.",
            ),
            (
                "PrattSynth",
                PrattSynth,
                "synth",
                ["downspout", "chebyshev", "waveshaping", "polynomial", "synth"],
                [],
                "Chebyshev / polynomial waveshaping harmonic synthesizer.",
            ),
            (
                "SnatchSynth",
                SnatchSynth,
                "sampler",
                ["downspout", "sampler", "slice", "micro-sample", "rhythmic"],
                [],
                "Micro-sample capture & rhythmic slice-playback instrument.",
            ),
            (
                "StrataSynth",
                StrataSynth,
                "synth",
                ["downspout", "strata", "spectral", "pad", "ambient"],
                [],
                "Layered geological/spectral harmonic strata pad synthesizer.",
            ),
            (
                "TrajectorySynth",
                TrajectorySynth,
                "synth",
                ["downspout", "trajectory", "billiard", "vector", "synth"],
                [],
                "2D polygon-bounce billiard trajectory phase/vector synthesizer.",
            ),
            (
                "TuneySynth",
                TuneySynth,
                "synth",
                ["downspout", "chiptune", "toy-box", "melodic", "synth"],
                list(TuneySynth.WAVEFORMS),
                "Pitched melodic chiptune / toy-box synthesizer (tuney-vst).",
            ),
            # Wave 6: 12 SWTD Physical / Acoustic Instruments
            (
                "PequodSynth",
                PequodSynth,
                "physical",
                ["swtd", "physical", "flute", "organ", "contrabass", "ambient"],
                list(PEQUOD_PRESETS),
                "SWTD PEQUOD deep-sea contrabass flute, organ pipe rank, hull sub-resonator & church FDN room.",
            ),
            (
                "HeisseLuftSynth",
                HeisseLuftSynth,
                "physical",
                ["swtd", "physical", "saxophone", "reed", "wind", "acoustic"],
                list(HEISSE_LUFT_VOICES),
                "SWTD HEISSE-LUFT physical conical-bore saxophone family (soprano/alto/tenor/baritone) with growl & breath.",
            ),
            (
                "HeiligsBlechleSynth",
                HeiligsBlechleSynth,
                "physical",
                ["swtd", "physical", "brass", "trumpet", "horn", "trombone", "tuba"],
                list(HEILIGS_BLECHLE_VOICES),
                "SWTD HEILIGS-BLECHLE lip-reed brass family with mutes (open/straight/harmon/cup) & ensemble spread.",
            ),
            (
                "HeilandzackSynth",
                HeilandzackSynth,
                "physical",
                ["swtd", "physical", "organ", "pipe-organ", "church", "keyboard"],
                list(HEILANDZACK_PULLS),
                "SWTD HEILANDZACK pipe organ with 5 drawstop registrations, per-harmonic chiff, celeste & church FDN room.",
            ),
            (
                "FluegelschlagSynth",
                FluegelschlagSynth,
                "physical",
                ["swtd", "physical", "piano", "grand-piano", "acoustic", "keyboard"],
                list(FLUEGELSCHLAG_PRESETS),
                "SWTD FLUEGELSCHLAG sample-free concert grand piano with Hertzian felt hammer, stiff trichord strings & body modes.",
            ),
            (
                "PustekuchenSynth",
                PustekuchenSynth,
                "physical",
                ["swtd", "physical", "woodwind", "flute", "oboe", "bassoon", "choir"],
                list(PUSTEKUCHEN_INSTRUMENTS),
                "SWTD PUSTEKUCHEN physical woodwind & deep-choir tube engine (flutes, oboe, cor anglais, bassoon, deep choir).",
            ),
            (
                "NachteuleSynth",
                NachteuleSynth,
                "physical",
                ["swtd", "physical", "electric-piano", "rhodes", "tine", "keyboard"],
                list(NACHTEULE_PRESETS),
                "SWTD NACHTEULE Rhodes MK8-inspired electric piano with 6-mode steel tine/tonebar, pickup bark & stereo preamp.",
            ),
            (
                "GrainPianoSynth",
                GrainPianoSynth,
                "physical",
                ["swtd", "physical", "piano", "granular", "ambient", "halo"],
                list(GRAIN_PIANO_PRESETS),
                "SWTD GRAIN PIANO live physical grand piano + Hanning granular cloud, halo intervals, textures & 4 world macros.",
            ),
            (
                "SaitensprungSynth",
                SaitensprungSynth,
                "physical",
                ["swtd", "physical", "harp", "zither", "koto", "lute", "plucked"],
                list(SAITENSPRUNG_MODES),
                "SWTD SAITENSPRUNG plucked string waveguide (harp, zither, koto, lute, harpsichord) with body resonances.",
            ),
            (
                "WuestenwindSynth",
                WuestenwindSynth,
                "physical",
                ["swtd", "physical", "ney", "flute", "world", "maqam", "microtonal"],
                list(WUESTENWIND_MAQAMS),
                "SWTD WUESTENWIND Middle Eastern ney reed flute (ground to bass) with husky breath & Arabic maqam scales.",
            ),
            (
                "TrauerklossSynth",
                TrauerklossSynth,
                "physical",
                ["swtd", "physical", "duduk", "world", "drone", "maqam", "microtonal"],
                list(TRAUERKLOSS_MAQAMS),
                "SWTD TRAUERKLOSS Armenian duduk (to bass duduk) with apricot-wood bore, crying scoop & dam root drone.",
            ),
            (
                "SandmanSynth",
                SandmanSynth,
                "physical",
                ["swtd", "physical", "celesta", "music-box", "kalimba", "mallet"],
                list(SANDMAN_MODES),
                "SWTD SANDMAN dreamy celesta, music-box, kalimba, glass-harp & vibraphone modal instrument with shimmer.",
            ),
            # Wave 6: 14 SWTD Drum Machines
            (
                "DichtDrumSynth",
                DichtDrumSynth,
                "drums",
                ["swtd", "drums", "techno", "minimal", "drum-machine"],
                list(DICHT_PRESETS),
                "SWTD DICHT dark minimal techno 8-track drum machine with heavy sub kick, FM perc & master drive.",
            ),
            (
                "HexerDrumSynth",
                HexerDrumSynth,
                "drums",
                ["swtd", "drums", "lxr", "digital", "fm", "drum-machine"],
                list(HEXER_ENGINES),
                "SWTD HEXER LXR-02-inspired 6-voice digital drum synthesizer with modal bar, drive & DJ filter.",
            ),
            (
                "MFFranzbrDrumSynth",
                MFFranzbrDrumSynth,
                "drums",
                ["swtd", "drums", "analog", "tanzbaer", "drum-machine"],
                list(FRANZBAER_PRESETS),
                "SWTD MF-FRANZB-R MFB Tanzbaer-inspired 14-circuit analog drum computer with 9 factory kits.",
            ),
            (
                "CollapseDrumSynth",
                CollapseDrumSynth,
                "drums",
                ["swtd", "drums", "physics", "modal", "anukari", "drum-machine"],
                [],
                "SWTD COLLAPSE mass-spring-damper physics drum machine with Duffing nonlinearity & coupled web modes.",
            ),
            (
                "DrumfruitSynth",
                DrumfruitSynth,
                "drums",
                ["swtd", "drums", "analog", "drumbrute", "fm", "drum-machine"],
                list(DRUMFRUIT_KITS),
                "SWTD DRUMFRUIT DrumBrute Impact-inspired 10-voice analog drum machine with Color switch & tanh distortion.",
            ),
            (
                "HexenkesselDrumSynth",
                HexenkesselDrumSynth,
                "drums",
                ["swtd", "drums", "analog", "hexdrums", "mutant", "drum-machine"],
                list(HEXENKESSEL_KITS),
                "SWTD HEXENKESSEL HexDrums-inspired 10-voice mutant analog drum machine with selectable hi-hat choke.",
            ),
            (
                "HD0815DrumSynth",
                HD0815DrumSynth,
                "drums",
                ["swtd", "drums", "perkons", "drone", "bbd", "drum-machine"],
                list(HD0815_PRESETS),
                "SWTD HD-0815 Perkons HD-01-inspired 4-voice drum & drone synth with wavefolder, BBD slapback & drive.",
            ),
            (
                "DampfDrumSynth",
                DampfDrumSynth,
                "drums",
                ["swtd", "drums", "dfam", "edge", "percussion", "drum-machine"],
                list(DAMPF_PRESETS),
                "SWTD DAMPF/RAND DFAM & EDGE-inspired dual-VCO ladder-filter percussion synth with Frankenstein mode.",
            ),
            (
                "Pilsner23DrumSynth",
                Pilsner23DrumSynth,
                "drums",
                ["swtd", "drums", "pulsar-23", "semi-modular", "drum-machine"],
                [],
                "SWTD PILSNER-23 Pulsar-23-inspired organismic semi-modular 4-voice drum machine with Shaos & cross-FM.",
            ),
            (
                "T000RDrumSynth",
                T000RDrumSynth,
                "drums",
                ["swtd", "drums", "tr-1000", "808", "909", "hybrid", "drum-machine"],
                list(T000R_MODES),
                "SWTD T000R TR-1000-inspired 10-channel hybrid analog/digital rhythm machine with 808/909/digital modes.",
            ),
            (
                "HerzrasenDrumSynth",
                HerzrasenDrumSynth,
                "drums",
                ["swtd", "drums", "analog-rytm", "analog", "drum-machine"],
                [],
                "SWTD HERZRASEN Analog Rytm MKII-inspired 12-track/8-voice analog drum computer with overdrive & filter.",
            ),
            (
                "EndegelaendeDrumSynth",
                EndegelaendeDrumSynth,
                "drums",
                ["swtd", "drums", "hybrid", "polyend", "drum-machine"],
                [],
                "SWTD ENDEGELAENDE Polyend Drums-inspired 8-track hybrid drum machine (4 analog + 4 digital voices).",
            ),
            (
                "DauerwelleDrumSynth",
                DauerwelleDrumSynth,
                "drums",
                ["swtd", "drums", "synthwave", "80s", "gated-reverb", "drum-machine"],
                list(DAUERWELLE_KITS),
                "SWTD DAUERWELLE SR-16-inspired 12-pad 80s synthwave drum machine with GATE '81 gated reverb & tape bus.",
            ),
            (
                "SixMachinesDrumSynth",
                SixMachinesDrumSynth,
                "drums",
                ["swtd", "drums", "syntakt", "fm", "wavefold", "drum-machine"],
                list(SIX_MACHINES_SAT_MODES),
                "SWTD SIX_MACHINES 6 macro-driven drum machines with wavefolder kick, warm/grit saturation & DJ filter.",
            ),
            # Wave 7: 17 SWTD Analog / Classic / Bass / Lead Synths
            (
                "PapageiSynth",
                PapageiSynth,
                "synth",
                ["swtd", "synth", "analog", "poly", "korg", "polysix", "vintage"],
                list(PAPAGEI_PRESETS),
                "SWTD PAPAGEI dual-oscillator analog poly synth with sub, ring mod, hard sync, ZDF ladder filter & analog drift.",
            ),
            (
                "VorspielSynth",
                VorspielSynth,
                "synth",
                ["swtd", "synth", "hybrid", "prologue", "vpm", "analog"],
                list(VORSPIEL_PRESETS),
                "SWTD VORSPIEL dual-VCO + digital multi-engine (noise/VPM/user) hybrid poly synth with drive & chorus.",
            ),
            (
                "Ar5chSynth",
                Ar5chSynth,
                "synth",
                ["swtd", "synth", "analog", "bass", "lead", "mono", "polymoog"],
                list(AR5CH_PRESETS),
                "SWTD AR5CH punchy mono/poly analog synth with sub, poly-mod, resonant LP+HP filters, drive, phaser & delay.",
            ),
            (
                "HeulsuseSynth",
                HeulsuseSynth,
                "synth",
                ["swtd", "synth", "lofi", "tape", "nostalgic", "pad", "ambient"],
                list(HEULSUSE_PRESETS),
                "SWTD HEULSUSE melancholic tape-aged synth with wow/flutter wobble, dust aging, distance room & 12 moody presets.",
            ),
            (
                "GargoyleSynth",
                GargoyleSynth,
                "synth",
                ["swtd", "synth", "chiptune", "dungeon-synth", "lofi", "retro"],
                list(GARGOYLE_CHIPS),
                "SWTD GARGOYLE dual-chip dungeon-synth workstation with 16 retro chip voices, bitcrush, tape melt & crypt reverb.",
            ),
            (
                "Ba55Synth",
                Ba55Synth,
                "synth",
                ["swtd", "synth", "bass", "acid", "analog", "mono"],
                list(BA55_PRESETS),
                "SWTD BA55 / BA-55 acid & sub bass synthesizer with dual-mode LP/BP filter, detune, drive & envelope sweep.",
            ),
            (
                "OberbuergermeisterSynth",
                OberbuergermeisterSynth,
                "synth",
                ["swtd", "synth", "analog", "oberheim", "brass", "poly"],
                list(OBERBUERGERMEISTER_PRESETS),
                "SWTD OBERBUERGERMEISTER Oberheim OB-6-inspired poly synth with X-mod, SEM state-variable morph & vintage drift.",
            ),
            (
                "DoppelkopfSynth",
                DoppelkopfSynth,
                "synth",
                ["swtd", "synth", "analog", "paraphonic", "4-voice", "lead"],
                list(DOPPELKOPF_PRESETS),
                "SWTD DOPPELKOPF 4-voice paraphonic/unison/round-robin analog synth with cross-FM & resonant ladder filter.",
            ),
            (
                "BrutkastenSynth",
                BrutkastenSynth,
                "synth",
                ["swtd", "synth", "analog", "polybrute", "morph", "poly"],
                list(BRUTKASTEN_PRESETS),
                "SWTD BRUTKASTEN PolyBrute-inspired dual-filter (Steiner + Ladder) morphing poly synth with metalizer & Brute factor.",
            ),
            (
                "PonyhofSynth",
                PonyhofSynth,
                "synth",
                ["swtd", "synth", "analog", "vintage", "warm", "poly"],
                list(PONYHOF_PRESETS),
                "SWTD PONYHOF warm detuned vintage analog poly synth with tape drive, stereo chorus & smooth ladder filter.",
            ),
            (
                "Stablo9000Synth",
                Stablo9000Synth,
                "synth",
                ["swtd", "synth", "additive", "physics", "harmonic", "pad"],
                list(STABLO9000_PRESETS),
                "SWTD STABLO-9000 physics-driven additive harmonic synthesizer with odd/even partial control & spectral tilt.",
            ),
            (
                "DiggatoniSynth",
                DiggatoniSynth,
                "synth",
                ["swtd", "synth", "fm", "digitone", "wavetone", "digital"],
                list(DIGGATONI_PRESETS),
                "SWTD DIGGATONI Digitone-II-inspired multi-machine FM/wavetone/swarmer synth with 6 filter machines & overdrive.",
            ),
            (
                "SzpiegSynth",
                SzpiegSynth,
                "synth",
                ["swtd", "synth", "lofi", "experimental", "radio", "spy"],
                [],
                "SWTD SZPIEG dying-battery espionage radio-bug synthesizer with sagging voltage, jack crackle & tinny speaker.",
            ),
            (
                "GelenkbusfahrerSynth",
                GelenkbusfahrerSynth,
                "synth",
                ["swtd", "synth", "analog", "sh-101", "bass", "lead", "mono"],
                list(GELENKBUSFAHRER_PRESETS),
                "SWTD GELENKBUSFAHRER SH-101-inspired saw/pulse/sub mono synth with PWM, snappy envelope & space reverb.",
            ),
            (
                "Fr4nkySynth",
                Fr4nkySynth,
                "synth",
                ["swtd", "synth", "hybrid", "experimental", "shimmer", "pad"],
                list(FR4NKY_PRESETS),
                "SWTD FR4NKY stitched-together hybrid synth with continuous osc morph, diffusion network & octave shimmer.",
            ),
            (
                "MatratzeSynth",
                MatratzeSynth,
                "synth",
                ["swtd", "synth", "analog", "matriarch", "bbd", "paraphonic"],
                list(MATRATZE_PRESETS),
                "SWTD MATRATZE Matriarch-inspired dual-filter (stereo/parallel/series) paraphonic synth with stereo BBD delay.",
            ),
            (
                "Problem6Synth",
                Problem6Synth,
                "synth",
                ["swtd", "synth", "analog", "prophet-6", "poly", "vintage"],
                list(PROBLEM6_PRESETS),
                "SWTD PROBLEM6 / PROBLEM-6 Prophet-6-inspired poly synth with Poly-Mod, LP+HP filters, vintage slop & chorus.",
            ),
            # Wave 7: 17 SWTD Poly / Hybrid / Vintage / West-Coast / Pad Synths
            (
                "CruiseSynth",
                CruiseSynth,
                "synth",
                ["swtd", "synth", "analog", "poly", "dual-filter", "pad"],
                list(CRUISE_PRESETS),
                "SWTD CRUISE dual-filter (series/stereo/parallel) analog poly synth with wave-mix, mod osc & stereo delay.",
            ),
            (
                "Solarium23ASynth",
                Solarium23ASynth,
                "synth",
                ["swtd", "synth", "ambient", "solar", "drone", "pad"],
                list(SOLARIUM23A_PRESETS),
                "SWTD SOLARIUM-23A orbiting multi-oscillator ambient/drone synthesizer with stereo swirl, drive & lush reverb.",
            ),
            (
                "SaunaSynth",
                SaunaSynth,
                "synth",
                ["swtd", "synth", "physical", "steam", "pipe", "ambient"],
                list(SAUNA_PRESETS),
                "SWTD SAUNA thermal steam-pipe physical-modeling synthesizer with filtered steam hiss, push pressure & hall.",
            ),
            (
                "DrohneSynth",
                DrohneSynth,
                "synth",
                ["swtd", "synth", "drone", "experimental", "tube", "ambient"],
                list(DROHNE_PRESETS),
                "SWTD DROHNE 6-mode (wave/fm/reso/chord/supersaw/noise) tube-driven drone synthesizer with dark reverb.",
            ),
            (
                "HolzwegSynth",
                HolzwegSynth,
                "synth",
                ["swtd", "synth", "west-coast", "wavefolder", "buchla", "analog"],
                list(HOLZWEG_PRESETS),
                "SWTD HOLZWEG West-Coast wavefolder + resonant filter synth with parallel/VCW->VCF/VCF->VCW routing orders.",
            ),
            (
                "UBootSynth",
                UBootSynth,
                "synth",
                ["swtd", "synth", "subharmonic", "bass", "analog", "subharmonicon"],
                list(UBOOT_PRESETS),
                "SWTD U-BOOT Subharmonicon-inspired dual subharmonic integer-divider bass & polyrhythmic synth.",
            ),
            (
                "Suedpol1ASynth",
                Suedpol1ASynth,
                "synth",
                ["swtd", "synth", "analog", "lead", "supersaw", "sync", "fm"],
                list(SUEDPOL1A_PRESETS),
                "SWTD SUEDPOL-1A 5-configuration (detune/sync/fm/am/supersaw) lead & bass synth with ensemble chorus.",
            ),
            (
                "ReevesSynth",
                ReevesSynth,
                "synth",
                ["swtd", "synth", "analog", "rev2", "prophet", "poly"],
                list(REEVES_PRESETS),
                "SWTD REEVES Prophet Rev2-inspired DCO poly synth with selectable 2/4-pole Curtis filter, shape-mod & pan spread.",
            ),
            (
                "F1veSynth",
                F1veSynth,
                "synth",
                ["swtd", "synth", "analog", "prophet-5", "vintage", "poly"],
                list(F1VE_PRESETS),
                "SWTD F1VE Prophet-5-inspired classic poly synth with VCO2->VCO1 FM, vintage voice drift, drive & plate reverb.",
            ),
            (
                "PipapoSynth",
                PipapoSynth,
                "synth",
                ["swtd", "synth", "hybrid", "peak", "summit", "oxford", "poly"],
                list(PIPAPO_PRESETS),
                "SWTD PIPAPO Novation Peak/Summit-inspired dense Oxford-oscillator poly synth with pre-filter drive & lush FX.",
            ),
            (
                "GalaSh1tSynth",
                GalaSh1tSynth,
                "synth",
                ["swtd", "synth", "trance", "supersaw", "lead", "anthem"],
                list(GALA_SH1T_PRESETS),
                "SWTD GALA-SH1T euphoric trance supersaw & sync-scream anthem synthesizer with drive, chorus & stereo delay.",
            ),
            (
                "HolymolySynth",
                HolymolySynth,
                "synth",
                ["swtd", "synth", "hybrid", "tuned-feedback", "digital", "pad"],
                list(HOLYMOLY_PRESETS),
                "SWTD HOLYMOLY hybrid analog/digital synthesizer with tuned Karplus-style feedback comb & bit-hack grit.",
            ),
            (
                "TreegoneSynth",
                TreegoneSynth,
                "synth",
                ["swtd", "synth", "analog", "trigon-6", "ladder", "poly"],
                list(TREEGONE_PRESETS),
                "SWTD TREEGONE Trigon-6-inspired 3-VCO poly synth with selectable OTA/Ladder/SVF filter & feedback drive.",
            ),
            (
                "HydrateSynth",
                HydrateSynth,
                "synth",
                ["swtd", "synth", "wavetable", "hydrasynth", "mutator", "digital"],
                list(HYDRATE_PRESETS),
                "SWTD HYDRATE Hydrasynth-inspired wave-scanning synthesizer with 8 mutant operators (FM/stack/sync/PW/harm/phaz).",
            ),
            (
                "HartermistSynth",
                HartermistSynth,
                "synth",
                ["swtd", "synth", "analog", "artemis", "wavefold", "pad"],
                list(HARTERMIST_PRESETS),
                "SWTD HARTERMIST Dreadbox Artemis-inspired lush poly synth with wavefolder, LP+HP filters, chorus & reverb.",
            ),
            (
                "Konsequent37Synth",
                Konsequent37Synth,
                "synth",
                ["swtd", "synth", "analog", "subsequent-37", "bass", "mono"],
                list(KONSEQUENT37_PRESETS),
                "SWTD KONSEQUENT-37 Subsequent-37-inspired paraphonic bass/lead synth with feedback loop & Multidrive ladder.",
            ),
            (
                "UlisDmnaSynth",
                UlisDmnaSynth,
                "synth",
                ["swtd", "synth", "binaural", "analog", "pad", "wide"],
                list(ULIS_DMNA_PRESETS),
                "SWTD ULIS-DMNA binaural true-stereo analog poly synth with L/R oscillator & filter spread, chorus & hall.",
            ),
            # Wave 7: 17 SWTD Digital / FM / Wavetable / Experimental / FM-1 Synths
            (
                "FikhStSynth",
                FikhStSynth,
                "synth",
                ["swtd", "synth", "fm", "experimental", "granular", "ambient"],
                list(FIKH_ALGORITHMS),
                "SWTD FIKH-ST / FIKH-S 8-algorithm experimental FM/wave-quad/comb synthesizer with warp, span, morph & fuse.",
            ),
            (
                "JdNeinSynth",
                JdNeinSynth,
                "synth",
                ["swtd", "synth", "digital", "jd-800", "90s", "pad", "strings"],
                list(JD_NEIN_PRESETS),
                "SWTD JD-NEIN Roland JD-800-inspired 4-tone layered digital synthesizer with phaser, chorus & lush reverb.",
            ),
            (
                "Dr34mlessSynth",
                Dr34mlessSynth,
                "synth",
                ["swtd", "synth", "analog", "cs-80", "vangelis", "brass", "pad"],
                list(DR34MLESS_PRESETS),
                "SWTD DR34MLESS CS-80-inspired dual-layer cinema synthesizer with brilliance filter, sine blend & wide chorus.",
            ),
            (
                "SchultzSynth",
                SchultzSynth,
                "synth",
                ["swtd", "synth", "analog", "bass", "acid", "xmod", "mono"],
                list(SCHULTZ_PRESETS),
                "SWTD SCHULTZ gritty Berlin-school mono bass & lead synth with cross-modulation, overdrive & resonant filter.",
            ),
            (
                "Problem10Synth",
                Problem10Synth,
                "synth",
                ["swtd", "synth", "analog", "prophet-10", "vintage", "poly"],
                list(PROBLEM10_PRESETS),
                "SWTD PROBLEM10 Prophet-10-inspired 10-voice dual-revision (Rev2 SSM / Rev3 CEM) analog poly with Poly-Mod.",
            ),
            (
                "Problem12Synth",
                Problem12Synth,
                "synth",
                ["swtd", "synth", "hybrid", "prophet-12", "fm", "digital"],
                list(PROBLEM12_PRESETS),
                "SWTD PROBLEM12 Prophet-12-inspired 4-oscillator hybrid synth with linear FM, girth low-shelf, hack crush & delay.",
            ),
            (
                "UnfassbarMSynth",
                UnfassbarMSynth,
                "synth",
                ["swtd", "synth", "wavetable", "microwave", "waldorf", "hybrid"],
                list(UNFASSBAR_PRESETS),
                "SWTD UNFASSBAR-M Waldorf M-inspired classic 8-bit / modern wavetable synthesizer with analog saturation & LP.",
            ),
            (
                "SuperGemeinSynth",
                SuperGemeinSynth,
                "synth",
                ["swtd", "synth", "binaural", "super-gemini", "hybrid", "pad"],
                list(SUPER_GEMEIN_PRESETS),
                "SWTD SUPER-GEMEIN UDO Super Gemini-inspired binaural super-detuned hybrid poly synth with cross-mod & chorus.",
            ),
            (
                "SuperlovaSynth",
                SuperlovaSynth,
                "synth",
                ["swtd", "synth", "va", "supernova", "90s", "ring-mod", "lead"],
                list(SUPERLOVA_PRESETS),
                "SWTD SUPERLOVA Novation Supernova-inspired virtual-analog synth with hardness waveshaping & 1x3 ring mod.",
            ),
            (
                "KirreSynth",
                KirreSynth,
                "synth",
                ["swtd", "synth", "va", "kyra", "hypersaw", "poly"],
                list(KIRRE_PRESETS),
                "SWTD KIRRE Waldorf Kyra-inspired hypersaw virtual-analog poly synth with sub oscillator, chorus & reverb.",
            ),
            (
                "Yr1998Synth",
                Yr1998Synth,
                "synth",
                ["swtd", "synth", "trance", "jp-8000", "supersaw", "90s"],
                list(YR1998_PRESETS),
                "SWTD 1998 Roland JP-8000-inspired 7-oscillator supersaw trance & feedback lead synth with chorus & delay.",
            ),
            (
                "OaseSynth",
                OaseSynth,
                "synth",
                ["swtd", "synth", "dual-filter", "ring-mod", "poly", "pad"],
                list(OASE_PRESETS),
                "SWTD OASE dual-filter morphing (LP/notch/BP) poly synthesizer with ring modulation & stereo chorus.",
            ),
            (
                "MonsunSynth",
                MonsunSynth,
                "synth",
                ["swtd", "synth", "fm", "acid", "industrial", "crush", "bass"],
                list(MONSUN_PRESETS),
                "SWTD MONSUN stormy FM/acid/bitcrush synthesizer with aggressive drive, resonant filter & wet ambience.",
            ),
            (
                "OffworldSynth",
                OffworldSynth,
                "synth",
                ["swtd", "synth", "cinematic", "cyberpunk", "blade-runner", "brass"],
                list(OFFWORLD_PRESETS),
                "SWTD OFFWORLD Blade Runner-inspired cyberpunk brass & pad synthesizer with ambient neon rain & huge hall.",
            ),
            (
                "StrangerSynth",
                StrangerSynth,
                "synth",
                ["swtd", "synth", "synthwave", "80s", "tape", "arpeggio"],
                list(STRANGER_PRESETS),
                "SWTD STRANGER 80s dark-synthwave analog poly synth with tape warp wobble, Juno chorus & vintage reverb.",
            ),
            (
                "InsertCoinSynth",
                InsertCoinSynth,
                "synth",
                ["swtd", "synth", "chiptune", "arcade", "8-bit", "nes", "fm"],
                list(INSERT_COIN_SOUNDS),
                "SWTD INSERT-COIN 12-sound arcade chiptune & 2-op FM synthesizer with duty cycle, bitcrush & fast arp shimmer.",
            ),
            (
                "ChordRunSynth",
                ChordRunSynth,
                "synth",
                ["swtd", "synth", "chords", "keys", "pad", "strings", "brass"],
                list(CHORD_RUN_SOUNDS),
                "SWTD CHORD-RUN 13-sound chord & keys workstation (paper strings, velvet tape, e-piano, kalimba, 80s brass).",
            ),
        )
        _aq_extra_ranges: dict[str, tuple[float | None, float | None]] = {
            "attack_s": (0.001, 5.0),
            "decay_s": (0.001, 10.0),
            "sustain": (0.0, 1.0),
            "release_s": (0.002, 10.0),
            "seed": (0.0, 2147483647.0),
            "algorithm": (1.0, 32.0),
            "feedback": (0.0, 7.0),
            "detune_cents": (-100.0, 100.0),
            "pos_env_s": (0.01, 10.0),
            "chain_count": (1.0, 16.0),
        }
        _aq_extra_choices: dict[str, tuple[str, ...]] = {
            "osc1_wave": ("saw", "square", "triangle", "sine"),
            "osc2_wave": ("saw", "square", "triangle", "sine"),
            "character": ("classic", "native"),
            "spacing": ("equidistant", "exponential", "harmonic"),
            "mode": ("droplet", "stream", "river"),
            "topology": (
                "parallel_pairs",
                "cascade",
                "oceanic_cluster",
                "metallic_bell",
            ),
            "waveform": ("sine", "triangle", "saw", "square"),
            "archetype": PHIZM_ARCHETYPES,
            "archetype_b": PHIZM_ARCHETYPES,
            "layer_a": TIDEBREEZE_WAVES,
            "layer_b": TIDEBREEZE_WAVES,
            "default_bol": TABLA_BOLS,
        }
        for aq_name, aq_cls, aq_cat, aq_tags, aq_presets, aq_desc in aquanode_specs:
            aq_pspecs = (
                aq_cls.default_parameter_specs()
                if hasattr(aq_cls, "default_parameter_specs")
                else aq_cls().parameter_specs()
            )
            engine_choices = dict(_aq_extra_choices)
            engine_ranges = dict(_aq_extra_ranges)
            if aq_name == "TuneySynth":
                engine_choices["waveform"] = (
                    "pulse12",
                    "pulse25",
                    "pulse50",
                    "triangle",
                    "noise",
                )
            elif aq_name == "BubblesSynth":
                engine_choices["mode"] = BUBBLES_MODES
            elif aq_name == "CanticleSynth":
                engine_choices["vowel"] = CANTICLE_VOWELS
            elif aq_name == "SaitensprungSynth":
                engine_choices["mode"] = SAITENSPRUNG_MODES
            elif aq_name == "SandmanSynth":
                engine_choices["mode"] = SANDMAN_MODES
            elif aq_name == "T000RDrumSynth":
                engine_choices["mode"] = T000R_MODES
            elif aq_name == "VorspielSynth":
                engine_choices["multi_mode"] = VORSPIEL_MULTI_MODES
            elif aq_name == "GargoyleSynth":
                engine_choices["chip_a"] = GARGOYLE_CHIPS
                engine_choices["chip_b"] = GARGOYLE_CHIPS
            elif aq_name == "Ba55Synth":
                engine_choices["filter_mode"] = BA55_FILTER_MODES
            elif aq_name == "DoppelkopfSynth":
                engine_choices["mode"] = DOPPELKOPF_MODES
            elif aq_name == "DiggatoniSynth":
                engine_choices["machine"] = DIGGATONI_MACHINES
                engine_choices["filter_machine"] = DIGGATONI_FILTERS
            elif aq_name == "MatratzeSynth":
                engine_choices.pop("spacing", None)
                engine_choices["filter_mode"] = MATRATZE_FILTER_MODES
            elif aq_name == "CruiseSynth":
                engine_choices["routing"] = CRUISE_ROUTINGS
            elif aq_name == "DrohneSynth":
                engine_choices["mode"] = DROHNE_MODES
            elif aq_name == "HolzwegSynth":
                engine_choices["order"] = HOLZWEG_ORDERS
            elif aq_name == "Suedpol1ASynth":
                engine_choices["config"] = SUEDPOL1A_CONFIGS
            elif aq_name == "TreegoneSynth":
                engine_choices["filter_type"] = TREEGONE_FILTERS
            elif aq_name == "HydrateSynth":
                engine_choices["mutator"] = HYDRATE_MUTATORS
            elif aq_name == "FikhStSynth":
                engine_ranges.pop("algorithm", None)
                engine_choices["algorithm"] = FIKH_ALGORITHMS
            elif aq_name == "Problem10Synth":
                engine_choices["rev"] = PROBLEM10_REVS
            elif aq_name == "UnfassbarMSynth":
                engine_choices["mode"] = UNFASSBAR_MODES
            elif aq_name == "InsertCoinSynth":
                engine_choices["sound"] = INSERT_COIN_SOUNDS
            elif aq_name == "ChordRunSynth":
                engine_choices["sound"] = CHORD_RUN_SOUNDS
            entries[aq_name] = {
                "name": aq_name,
                "kind": "instrument",
                "engine": "python",
                "category": aq_cat,
                "tags": aq_tags,
                "presets": aq_presets,
                "capabilities": _derive_capabilities(aq_cls.render),
                "parameters": param_meta(
                    aq_cls.__init__,
                    specs=aq_pspecs,
                    extra_ranges=engine_ranges,
                    extra_choices=engine_choices,
                ),
                "render_parameters": param_meta(
                    aq_cls.render,
                    specs=aq_pspecs,
                    extra_ranges={
                        "duration_beats": (0.0, None),
                        "duration_seconds": (0.0, None),
                        "tail_seconds": (0.0, None),
                    },
                ),
                "parameter_specs": _serialize_specs(aq_pspecs),
                "render_kind": "notes",
                "description": aq_desc,
            }
        from vibewhl.instruments.modular_synth import (
            MODULAR_SYNTH_PRESETS,
            ModularSynth,
        )

        mod_pspecs = ModularSynth().parameter_specs()
        entries["ModularSynth"] = {
            "name": "ModularSynth",
            "kind": "instrument",
            "engine": "python",
            "category": "modular",
            "tags": ["modular", "synth", "patch", "cv", "poly", "aquanode"],
            "presets": list(MODULAR_SYNTH_PRESETS),
            "capabilities": _derive_capabilities(ModularSynth.render),
            "parameters": param_meta(
                ModularSynth.__init__,
                specs=mod_pspecs,
                extra_choices={"starter_patch": MODULAR_SYNTH_PRESETS},
            ),
            "render_parameters": param_meta(
                ModularSynth.render,
                specs=mod_pspecs,
                extra_ranges={
                    "duration_beats": (0.0, None),
                    "duration_seconds": (0.0, None),
                    "tail_seconds": (0.0, None),
                },
            ),
            "parameter_specs": _serialize_specs(mod_pspecs),
            "render_kind": "notes",
            "description": (
                "Playable polyphonic/monophonic modular synthesizer wrapping "
                "AquanodeModularPatch with starter patches and 8 macro bindings."
            ),
        }

        for key, entry in entries.items():
            entry["capability_details"] = dict(_ENGINE_CAPABILITY_DETAILS.get(key, {}))
            entry.setdefault("import_path", f"vibewhl.instruments.{key}")
            if key in _PRESET_PARAM_MAP:
                entry["preset_param"] = _PRESET_PARAM_MAP[key]
        from vibewhl.assembly._catalog_choices import _enrich_catalog_choices

        _enrich_catalog_choices(entries)
        return entries

    def create(self, name: str, **kwargs: Any) -> Any:
        """Lazily instantiate a registered instrument or invoke a registered generator by catalog name."""
        import vibewhl.instruments as _instruments_pkg
        from vibewhl.core.errors import LookupValidationError

        cat, _ = self._get_catalog_snapshot()
        if name not in cat:
            raise LookupValidationError(
                f"Unknown instrument/generator '{name}'. Available: {', '.join(sorted(cat))}",
                valid_values=sorted(cat),
            )
        entry = cat[name]
        import_path = str(entry.get("import_path") or f"vibewhl.instruments.{name}")
        attr_name = import_path.rsplit(".", 1)[-1]
        target = getattr(_instruments_pkg, attr_name)

        call_kwargs = dict(kwargs)
        if name == "Foley":
            if "preset" in call_kwargs and "kind" not in call_kwargs:
                call_kwargs["kind"] = call_kwargs.pop("preset")
            if call_kwargs:
                return target.render(**call_kwargs)
            return target()

        if name == "SFX":
            if "preset" in call_kwargs and "kind" not in call_kwargs:
                call_kwargs["kind"] = call_kwargs.pop("preset")
            if call_kwargs:
                return target.render(**call_kwargs)
            return target()

        if name == "DrumKit" and "preset" in call_kwargs and "pads" not in call_kwargs:
            preset_val = call_kwargs.pop("preset")
            return target(pads={36: preset_val}, **call_kwargs)

        if name == "StudioBundle" and "preset" in call_kwargs:
            preset_val = str(call_kwargs.pop("preset"))
            bundle = target(**call_kwargs)
            if hasattr(bundle, preset_val):
                return getattr(bundle, preset_val)
            return bundle

        if name == "sms_synth" and "preset" in call_kwargs:
            from vibewhl.core import sms_synth as _sms_mod

            preset_val = str(call_kwargs.pop("preset"))
            fn = getattr(_sms_mod, preset_val, None)
            if fn is None:
                raise LookupValidationError(
                    f"Unknown sms_synth preset '{preset_val}'.",
                    valid_values=list(entry.get("presets") or ()),
                )
            return fn(**call_kwargs) if call_kwargs else fn

        if (
            name == "SFZInstrument"
            and "preset" in call_kwargs
            and "sfz_path" not in call_kwargs
        ):
            from vibewhl.assets import get_starter_sfz, list_starter_sfz

            preset_val = str(call_kwargs.pop("preset"))
            starter_key = preset_val.strip().lower().removesuffix(".sfz")
            if starter_key in list_starter_sfz():
                call_kwargs["sfz_path"] = get_starter_sfz(starter_key)
            else:
                call_kwargs["sfz_path"] = preset_val

        if "preset" in call_kwargs:
            mapped_param = _PRESET_PARAM_MAP.get(name) or entry.get("preset_param")
            if (
                mapped_param
                and mapped_param != "preset"
                and mapped_param not in call_kwargs
            ):
                call_kwargs[mapped_param] = call_kwargs.pop("preset")

        return target(**call_kwargs)

    def get(self, name: str) -> dict[str, Any]:
        """Return catalog metadata for a single registered instrument/generator."""
        cat, _ = self._get_catalog_snapshot()
        if name not in cat:
            raise KeyError(
                f"Unknown instrument/generator '{name}'. Available: {', '.join(sorted(cat))}"
            )
        return _clone_catalog_value(cat[name])  # type: ignore[no-any-return]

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
            cat = {
                k: v
                for k, v in cat.items()
                if str(v.get("category", "")).lower() == c_low
            }
        if kind is not None:
            k_low = kind.lower()
            cat = {
                k: v for k, v in cat.items() if str(v.get("kind", "")).lower() == k_low
            }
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
