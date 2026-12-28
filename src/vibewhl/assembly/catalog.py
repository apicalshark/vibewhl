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

from vibewhl.assembly._catalog_cache import (
    _CatalogSnapshotCache,
    matches_catalog_entry,
)
from vibewhl.assembly._catalog_choices import _enrich_catalog_choices
from vibewhl.core.catalog import (
    _param_meta,
    matches_tokenized_query,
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
    "analyzer",
    "utility_helper",
)

_NON_PROCESSOR_CATALOG_KINDS: dict[str, str] = {
    "EcoSee": "analyzer",
    "measure_true_peak_dbtp": "utility_helper",
    "generate_ir": "utility_helper",
}

_CATALOG_SNAPSHOT_CACHE = _CatalogSnapshotCache()


def clear_catalog_caches() -> None:
    """Clear cached catalog snapshots for effects, MIDI FX, modulators, export, subsystems, and instruments."""
    _CATALOG_SNAPSHOT_CACHE.clear()
    from vibewhl.assembly.registry import get_instrument_registry

    get_instrument_registry().invalidate_catalog_cache()


_matches = matches_catalog_entry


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
        entries = {
            k: v
            for k, v in entries.items()
            if matches_tokenized_query(
                " ".join(
                    [
                        k,
                        str(v.get("category", "")),
                        str(v.get("tier", "")),
                        str(v.get("description", "")),
                        str(v.get("license", "")),
                        str(v.get("attribution", "")),
                    ]
                ),
                query,
            )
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


def _stage_param_meta(
    fn: Any, desc: Any, *, include_deprecated: bool = False
) -> list[dict[str, Any]]:
    raw = _param_meta(fn)
    alias_by_canonical: dict[str, list[str]] = {}
    for alias, canonical in sorted(getattr(desc, "param_aliases", {}).items()):
        alias_by_canonical.setdefault(canonical, []).append(alias)
    out: list[dict[str, Any]] = []
    for item in raw:
        if not include_deprecated and item.get("deprecated"):
            continue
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


def _get_effect_catalog_snapshot(
    *,
    include_standalone: bool = False,
    include_deprecated: bool = False,
) -> tuple[dict[str, dict[str, Any]], str | None]:
    inc_standalone = bool(include_standalone)
    inc_deprecated = bool(include_deprecated)
    return _CATALOG_SNAPSHOT_CACHE.get_or_build(
        ("effect", inc_standalone, inc_deprecated),
        lambda: _build_effect_catalog_snapshot(
            include_standalone=inc_standalone,
            include_deprecated=inc_deprecated,
        ),
    )


def effect_catalog(
    query: str | None = None,
    *,
    include_standalone: bool = False,
    include_deprecated: bool = False,
) -> dict[str, dict[str, Any]]:
    """Return structured metadata for every registered FXChain stage, studio chain builder, and standalone processor."""
    snapshot, cached_json = _get_effect_catalog_snapshot(
        include_standalone=include_standalone,
        include_deprecated=include_deprecated,
    )
    return _CATALOG_SNAPSHOT_CACHE.clone_snapshot(snapshot, cached_json, query)


def _build_effect_catalog_snapshot(
    *,
    include_standalone: bool = False,
    include_deprecated: bool = False,
) -> dict[str, dict[str, Any]]:
    from vibewhl.fx._stage_meta import ParallelFX
    from vibewhl.fx.amp_cab import cabinet_ir, guitar_amp
    from vibewhl.fx.aquanode_filters_eq import (
        AquaFilter,
        AutoMorphEQ,
        BandpassModulator,
        CenterComb,
        CepstralIR,
        CombFilterStereo,
        EqualLoudness,
        FilterTableEQ,
        FlowEQ,
        FullFilter,
        Graphic7EQ,
        IRConvolve,
        IRForge,
        ModalBody,
        PanFilter,
        PitchControlEQ,
        PitchLockFilter,
        PlayableEQ,
        ProgramEQ,
        ResonanceSuppressor,
        ResonateBank,
        WarmLadder,
    )
    from vibewhl.fx.aquanode_mod_dynamics import (
        AlphaBetaFX,
        AnyFM,
        AquaChorus,
        BandSplitter,
        Circulator,
        ClipFold,
        ClipPreserve,
        Ensemble,
        FETComp,
        LiquidChorus,
        LivePitchFormant,
        NoiseExciter,
        NyquistFolder,
        OptoComp,
        PhorestPhaser,
        PrecisionUtility,
        QuadratureStereo,
        Reverser,
        Rotary,
        SidechainComp,
        SineRetuner,
        SplineFolder,
        SRReduce,
        StereoPhaser,
        Stutter,
        TapElectric,
        TapeStop,
        TapeWobble,
        ThreeBandComp,
        TranceGate,
        VitaFX,
        VocodeBank,
    )
    from vibewhl.fx.aquanode_reverb_delay import (
        ADelaySR,
        AquatonReverb,
        AudioStretcher,
        BeatRepeat,
        BeatStretcher,
        BloomReverb,
        ChorusVerb83,
        DubEcho,
        FreeDelay,
        MultibandDelay,
        ShimmerReverb,
        SmoothHall,
        SpringerReverb,
        SpringTank,
        TapeEcho,
    )
    from vibewhl.fx.aquanode_spectral import (
        CepstralMorph,
        EcoSee,
        SpecDiff,
        SpectralCompare,
        SpectralCompress,
        SpectralEdit,
        SpectralEnhance,
        SpectralFilter,
        SpectralGate,
        SpectralLatency,
        SpectralLock,
        SpectralMorph,
        SpectralResolve,
        SpectralSmoothe,
        SpectralStereoize,
    )
    from vibewhl.fx.chain import FX_STAGE_REGISTRY, FXChain
    from vibewhl.fx.console import console_strip
    from vibewhl.fx.downspout_dynamics_mix import (
        ChipperFX,
        EMixFX,
        EnergiseFX,
        GateFX,
        GlueFX,
        GristFX,
        GuardianFX,
        HelterskelterFX,
        NamFX,
        PaunchladFX,
        PMixFX,
        PrimefoldFX,
        ScopeAnalyzer,
        SkreamFX,
        SpliffFX,
        TMixFX,
        TreatmentFX,
    )
    from vibewhl.fx.downspout_filters_spectral import (
        BassopsFX,
        BeardsFX,
        InfraFX,
        InterleaverFX,
        KeyframeFX,
        LadderFX,
        MouthFX,
        OctetFX,
        PrismFX,
        QuefrencyFX,
        QuneFX,
        SieveFX,
        SilkenFX,
        SinevoxFX,
        TiltFX,
        VoxmodFX,
        ZmorphFX,
    )
    from vibewhl.fx.downspout_space_time import (
        AmboFX,
        BoxFX,
        ChoraleFX,
        DamianoFX,
        FrescoFX,
        HeavyverbFX,
        LightverbFX,
        LoopdelayFX,
        OrbitFX,
        OrchidFX,
        ResonanceGardenFX,
        RiftFX,
        SpenseFX,
        SpindownFX,
        SplayFX,
        TrioFX,
        WhirligigFX,
    )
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
    from vibewhl.fx.swtd_fx_dynamics_drive import (
        BlutdruckFX,
        DreckschleuderFX,
        EndstationFX,
        FaustschlagFX,
        FettnapfFX,
        GewaltenteilungFX,
        HellseherFX,
        KlebstoffFX,
        LuftpumpeFX,
        Pump3FX,
        TuersteherFX,
        WachhundFX,
        ZahnarztFX,
    )
    from vibewhl.fx.swtd_fx_space_color import (
        BandsalatFX,
        BreitwandFX,
        DoppelgaengerFX,
        GlanzstueckFX,
        KarussellFX,
        KornkreisFX,
        ReplikantFX,
        SchallRaumFX,
        SchattenmannFX,
        SchlafwagenFX,
        SchluckaufFX,
        TiefgarageFX,
        TimezoneFX,
    )
    from vibewhl.fx.vocal_dsp import formant_shift, pitch_correct, vocoder

    entries: dict[str, dict[str, Any]] = {}
    for name in sorted(FX_STAGE_REGISTRY):
        desc = FX_STAGE_REGISTRY[name]
        if desc.deprecated and not include_deprecated:
            continue
        fn = getattr(FXChain, name, None)
        params = (
            _stage_param_meta(fn, desc, include_deprecated=include_deprecated)
            if callable(fn)
            else []
        )
        presets = list(desc.presets)
        if name == "master_bus" and not presets:
            presets = sorted(MASTER_LOOKS)
        category = desc.category
        tags = list(desc.tags)
        if category == "utility" and name in _EFFECT_TAGS:
            category, tags = _EFFECT_TAGS[name]
        entry: dict[str, Any] = {
            "name": name,
            "kind": "fx_chain_stage",
            "category": category,
            "tags": list(tags),
            "presets": presets,
            "parameters": params,
            "render_parameters": [],
            "dispatch": {
                "mode": desc.dispatch_mode,
                "factory_mode": (
                    "studio_fx"
                    if desc.dispatch_mode == "studio_fx"
                    else "fx_chain_method"
                ),
                "chain_method": (
                    "studio_fx" if desc.dispatch_mode == "studio_fx" else name
                ),
                "unified_method": "apply_stage",
            },
            "capabilities": {
                "stream_safe": bool(desc.stream_safe),
                "supports_sidechain_context": bool(desc.supports_sidechain_context),
                "sidechain_param": desc.sidechain_param,
                "has_internal_mix": bool(desc.has_internal_mix),
            },
            "param_aliases": dict(desc.param_aliases),
            "description": desc.description,
        }
        if desc.deprecated:
            entry["deprecated"] = True
        entries[name] = entry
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
        # Wave 3: Aquanode Reverbs, Delays & Time/Stretch
        ("AquatonReverb", "reverb", AquatonReverb, []),
        ("BloomReverb", "reverb", BloomReverb, []),
        ("SmoothHall", "reverb", SmoothHall, []),
        ("ShimmerReverb", "reverb", ShimmerReverb, []),
        ("SpringerReverb", "reverb", SpringerReverb, []),
        ("SpringTank", "reverb", SpringTank, []),
        ("ADelaySR", "delay", ADelaySR, []),
        ("DubEcho", "delay", DubEcho, []),
        ("TapeEcho", "delay", TapeEcho, []),
        ("MultibandDelay", "delay", MultibandDelay, []),
        ("FreeDelay", "delay", FreeDelay, []),
        ("BeatRepeat", "timing", BeatRepeat, []),
        ("BeatStretcher", "timing", BeatStretcher, []),
        ("AudioStretcher", "timing", AudioStretcher, []),
        ("ChorusVerb83", "reverb", ChorusVerb83, []),
        # Wave 3: Aquanode Filters, EQs & Resonance/Convolution
        ("BandpassModulator", "filter", BandpassModulator, []),
        ("AutoMorphEQ", "eq", AutoMorphEQ, []),
        ("FlowEQ", "eq", FlowEQ, []),
        ("FullFilter", "filter", FullFilter, []),
        ("PlayableEQ", "eq", PlayableEQ, []),
        ("PitchControlEQ", "eq", PitchControlEQ, []),
        ("PitchLockFilter", "filter", PitchLockFilter, []),
        ("CenterComb", "filter", CenterComb, []),
        ("CombFilterStereo", "filter", CombFilterStereo, []),
        ("EqualLoudness", "eq", EqualLoudness, []),
        ("FilterTableEQ", "eq", FilterTableEQ, []),
        ("Graphic7EQ", "eq", Graphic7EQ, []),
        ("ProgramEQ", "eq", ProgramEQ, []),
        ("ResonanceSuppressor", "eq", ResonanceSuppressor, []),
        ("WarmLadder", "filter", WarmLadder, []),
        ("AquaFilter", "filter", AquaFilter, []),
        ("PanFilter", "stereo", PanFilter, []),
        ("ResonateBank", "filter", ResonateBank, []),
        ("ModalBody", "filter", ModalBody, []),
        ("CepstralIR", "reverb", CepstralIR, []),
        ("IRConvolve", "reverb", IRConvolve, []),
        ("IRForge", "reverb", IRForge, []),
        # Wave 3: Aquanode Distortion, Modulation, Glitch & Dynamics
        ("ClipPreserve", "distortion", ClipPreserve, []),
        ("SplineFolder", "distortion", SplineFolder, []),
        ("NyquistFolder", "distortion", NyquistFolder, []),
        ("ClipFold", "distortion", ClipFold, []),
        ("SRReduce", "distortion", SRReduce, []),
        ("NoiseExciter", "distortion", NoiseExciter, []),
        ("LiquidChorus", "modulation", LiquidChorus, []),
        ("AquaChorus", "modulation", AquaChorus, []),
        ("PhorestPhaser", "modulation", PhorestPhaser, []),
        ("StereoPhaser", "modulation", StereoPhaser, []),
        ("Circulator", "modulation", Circulator, []),
        ("Ensemble", "modulation", Ensemble, []),
        ("Rotary", "modulation", Rotary, []),
        ("TapeWobble", "modulation", TapeWobble, []),
        ("TapElectric", "modulation", TapElectric, []),
        ("QuadratureStereo", "stereo", QuadratureStereo, []),
        ("TapeStop", "timing", TapeStop, []),
        ("Stutter", "timing", Stutter, []),
        ("Reverser", "timing", Reverser, []),
        ("TranceGate", "timing", TranceGate, []),
        ("VocodeBank", "vocal", VocodeBank, []),
        ("AlphaBetaFX", "modulation", AlphaBetaFX, []),
        ("VitaFX", "modulation", VitaFX, []),
        ("AnyFM", "modulation", AnyFM, []),
        ("FETComp", "dynamics", FETComp, []),
        ("OptoComp", "dynamics", OptoComp, []),
        ("ThreeBandComp", "dynamics", ThreeBandComp, []),
        ("SidechainComp", "dynamics", SidechainComp, []),
        ("PrecisionUtility", "utility", PrecisionUtility, []),
        ("BandSplitter", "routing", BandSplitter, []),
        ("SineRetuner", "pitch", SineRetuner, []),
        ("LivePitchFormant", "pitch", LivePitchFormant, []),
        # Wave 3: Aquanode Spectral Suite & EcoSee
        ("SpectralCompare", "spectral", SpectralCompare, []),
        ("SpectralCompress", "spectral", SpectralCompress, []),
        ("SpectralEdit", "spectral", SpectralEdit, []),
        ("SpectralEnhance", "spectral", SpectralEnhance, []),
        ("SpectralFilter", "spectral", SpectralFilter, []),
        ("SpectralGate", "spectral", SpectralGate, []),
        ("SpectralLatency", "spectral", SpectralLatency, []),
        ("SpectralLock", "spectral", SpectralLock, []),
        ("SpectralMorph", "spectral", SpectralMorph, []),
        ("CepstralMorph", "spectral", CepstralMorph, []),
        ("SpectralSmoothe", "spectral", SpectralSmoothe, []),
        ("SpectralResolve", "spectral", SpectralResolve, []),
        ("SpectralStereoize", "spectral", SpectralStereoize, []),
        ("SpecDiff", "spectral", SpecDiff, []),
        ("EcoSee", "analysis", EcoSee, []),
        # Wave 5: Downspout Reverbs, Delays, Spatial, Resonators & Time FX
        ("AmboFX", "reverb", AmboFX, []),
        ("BoxFX", "reverb", BoxFX, []),
        ("ChoraleFX", "modulation", ChoraleFX, []),
        ("FrescoFX", "reverb", FrescoFX, []),
        ("HeavyverbFX", "reverb", HeavyverbFX, []),
        ("LightverbFX", "reverb", LightverbFX, []),
        ("LoopdelayFX", "delay", LoopdelayFX, []),
        ("OrbitFX", "stereo", OrbitFX, []),
        ("OrchidFX", "reverb", OrchidFX, []),
        ("ResonanceGardenFX", "filter", ResonanceGardenFX, []),
        ("RiftFX", "delay", RiftFX, []),
        ("SpenseFX", "stereo", SpenseFX, []),
        ("SpindownFX", "timing", SpindownFX, []),
        ("SplayFX", "stereo", SplayFX, []),
        ("TrioFX", "delay", TrioFX, []),
        ("WhirligigFX", "modulation", WhirligigFX, []),
        ("DamianoFX", "delay", DamianoFX, []),
        # Wave 5: Downspout Filters, EQs, Spectral, Vocal & Morph FX
        ("BassopsFX", "eq", BassopsFX, []),
        ("BeardsFX", "filter", BeardsFX, []),
        ("InfraFX", "eq", InfraFX, []),
        ("InterleaverFX", "spectral", InterleaverFX, []),
        ("KeyframeFX", "filter", KeyframeFX, []),
        ("LadderFX", "filter", LadderFX, []),
        ("MouthFX", "vocal", MouthFX, []),
        ("OctetFX", "eq", OctetFX, []),
        ("PrismFX", "spectral", PrismFX, []),
        ("QuefrencyFX", "spectral", QuefrencyFX, []),
        ("QuneFX", "filter", QuneFX, []),
        ("SieveFX", "spectral", SieveFX, []),
        ("SinevoxFX", "spectral", SinevoxFX, []),
        ("TiltFX", "eq", TiltFX, []),
        ("VoxmodFX", "vocal", VoxmodFX, []),
        ("ZmorphFX", "filter", ZmorphFX, []),
        ("SilkenFX", "eq", SilkenFX, []),
        # Wave 5: Downspout Distortion, Dynamics, Safety, Mixers & Analyzers
        ("ChipperFX", "distortion", ChipperFX, []),
        ("EnergiseFX", "distortion", EnergiseFX, []),
        ("GateFX", "dynamics", GateFX, []),
        ("GlueFX", "dynamics", GlueFX, []),
        ("GristFX", "distortion", GristFX, []),
        ("GuardianFX", "mastering", GuardianFX, []),
        ("HelterskelterFX", "distortion", HelterskelterFX, []),
        (
            "NamFX",
            "amp",
            NamFX,
            ["clean_twin", "crunch_plex", "high_gain_5150", "warm_bass"],
        ),
        ("PaunchladFX", "distortion", PaunchladFX, []),
        ("PrimefoldFX", "distortion", PrimefoldFX, []),
        ("SkreamFX", "distortion", SkreamFX, []),
        ("SpliffFX", "distortion", SpliffFX, []),
        ("TreatmentFX", "distortion", TreatmentFX, []),
        ("EMixFX", "utility", EMixFX, []),
        ("PMixFX", "stereo", PMixFX, []),
        ("TMixFX", "eq", TMixFX, []),
        ("ScopeAnalyzer", "analysis", ScopeAnalyzer, []),
        # Wave 8: SWTD Audio Space, Time, Modulation & Color FX (13)
        ("KornkreisFX", "granular", KornkreisFX, []),
        ("SchallRaumFX", "reverb", SchallRaumFX, []),
        ("ReplikantFX", "delay", ReplikantFX, []),
        ("TimezoneFX", "reverb", TimezoneFX, []),
        ("SchlafwagenFX", "dynamics", SchlafwagenFX, []),
        ("BandsalatFX", "creative", BandsalatFX, []),
        ("TiefgarageFX", "eq", TiefgarageFX, []),
        ("BreitwandFX", "stereo", BreitwandFX, []),
        ("DoppelgaengerFX", "modulation", DoppelgaengerFX, []),
        ("KarussellFX", "modulation", KarussellFX, []),
        ("SchluckaufFX", "timing", SchluckaufFX, []),
        ("GlanzstueckFX", "distortion", GlanzstueckFX, []),
        ("SchattenmannFX", "eq", SchattenmannFX, []),
        # Wave 8: SWTD Audio Dynamics, Drive, EQ, Filter, Utility & Sidechain FX (13)
        ("DreckschleuderFX", "distortion", DreckschleuderFX, []),
        ("KlebstoffFX", "dynamics", KlebstoffFX, []),
        ("BlutdruckFX", "dynamics", BlutdruckFX, []),
        ("GewaltenteilungFX", "dynamics", GewaltenteilungFX, []),
        ("FaustschlagFX", "dynamics", FaustschlagFX, []),
        ("EndstationFX", "mastering", EndstationFX, []),
        ("HellseherFX", "eq", HellseherFX, []),
        ("ZahnarztFX", "spectral", ZahnarztFX, []),
        ("FettnapfFX", "distortion", FettnapfFX, []),
        ("WachhundFX", "filter", WachhundFX, []),
        ("TuersteherFX", "dynamics", TuersteherFX, []),
        ("LuftpumpeFX", "dynamics", LuftpumpeFX, []),
        ("Pump3FX", "dynamics", Pump3FX, []),
    ]
    from vibewhl.fx._studio_meta_a import _AQUANODE_FX_RANGES

    for name, category, fn, presets in extras:
        doc = (inspect.getdoc(fn) or "").splitlines()
        is_duplicate_stage = name in entries
        stage_desc = FX_STAGE_REGISTRY.get(name)
        stage_ranges = dict(stage_desc.param_ranges) if stage_desc is not None else {}
        if not stage_ranges and getattr(fn, "__module__", "").startswith(
            "vibewhl.fx.aquanode_"
        ):
            stage_ranges.update(_AQUANODE_FX_RANGES)
        downspout_specs: dict[str, dict[str, Any]] = {}
        if getattr(fn, "__module__", "").startswith(
            ("vibewhl.fx.downspout_", "vibewhl.fx.swtd_")
        ) and hasattr(fn, "parameter_specs"):
            downspout_specs = fn.parameter_specs()
            for pname, pspec in downspout_specs.items():
                if "min" in pspec or "max" in pspec:
                    lo_v = pspec.get("min")
                    hi_v = pspec.get("max")
                    stage_ranges[pname] = (
                        float(lo_v) if lo_v is not None else None,
                        float(hi_v) if hi_v is not None else None,
                    )
        if name == "soft_clipper" and "mix" not in stage_ranges:
            clipper_desc = FX_STAGE_REGISTRY.get("clipper")
            if clipper_desc is not None and "mix" in clipper_desc.param_ranges:
                stage_ranges["mix"] = clipper_desc.param_ranges["mix"]
        params = param_meta(fn, extra_ranges=stage_ranges or None)
        if not include_deprecated:
            params = [p for p in params if not p.get("deprecated")]
        if downspout_specs:
            for item in params:
                pspec = downspout_specs.get(item["name"])
                if pspec is None:
                    continue
                if item.get("choices") is None and "choices" in pspec:
                    item["choices"] = list(pspec["choices"])
                if item.get("unit") is None and "unit" in pspec:
                    item["unit"] = pspec["unit"]
        if is_duplicate_stage:
            entries[name]["standalone_callable"] = f"{fn.__module__}.{fn.__name__}"
            if not entries[name].get("parameters"):
                stage_params_copy: list[dict[str, Any]] = []
                for item in params:
                    entry_param = dict(item)
                    entry_param.setdefault("aliases", [])
                    stage_params_copy.append(entry_param)
                entries[name]["parameters"] = stage_params_copy
            if not include_standalone:
                continue
        key = f"standalone:{name}" if is_duplicate_stage else name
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
        entry_kind = (
            "standalone"
            if is_duplicate_stage
            else _NON_PROCESSOR_CATALOG_KINDS.get(name, "standalone")
        )
        extra_factory_mode = "callable"
        if entry_kind == "standalone" and not inspect.isclass(fn):
            try:
                sig_params = list(inspect.signature(fn).parameters.values())
            except (TypeError, ValueError):
                sig_params = []
            if sig_params and sig_params[0].name in ("buf", "buffer", "audio"):
                extra_factory_mode = "standalone_buffer_fn"
        entries[key] = {
            "name": key,
            "kind": entry_kind,
            "category": category,
            "tags": [category],
            "presets": presets,
            "parameters": params,
            "render_parameters": [],
            "dispatch": {
                "factory_mode": extra_factory_mode,
                "chain_method": None,
            },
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
        "dispatch": {"factory_mode": "callable", "chain_method": None},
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
        "dispatch": {"factory_mode": "callable", "chain_method": None},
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
        "dispatch": {"factory_mode": "constant", "chain_method": None},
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
            "dispatch": {"factory_mode": "callable", "chain_method": None},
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
            "dispatch": {"factory_mode": "constant", "chain_method": None},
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
        "dispatch": {"factory_mode": "constant", "chain_method": None},
        "description": "Named mastering looks for Session.render(master_look=...).",
    }
    import vibewhl.fx as _fx_pkg

    fx_exports = set(_fx_pkg.__all__)
    special_import_paths: dict[str, str] = {
        "get_channel_chain": "vibewhl.fx.studio_chains.get_channel_chain",
        "CHANNEL_CHAIN_PRESETS": "vibewhl.fx.studio_chains.CHANNEL_CHAIN_PRESETS",
        "master_looks": "vibewhl.fx.MASTER_LOOKS",
    }
    for key, entry in entries.items():
        if "import_path" in entry:
            continue
        if key in special_import_paths:
            entry["import_path"] = special_import_paths[key]
        elif key.startswith("standalone:"):
            base = key.split(":", 1)[1]
            entry["import_path"] = f"vibewhl.fx.{base}"
        elif key in fx_exports:
            entry["import_path"] = f"vibewhl.fx.{key}"
        elif hasattr(FXChain, key):
            entry["import_path"] = f"vibewhl.fx.FXChain.{key}"
        else:
            entry["import_path"] = f"vibewhl.fx.{key}"
    _enrich_catalog_choices(entries)
    return entries


def _get_midi_fx_catalog_snapshot() -> tuple[dict[str, dict[str, Any]], str | None]:
    return _CATALOG_SNAPSHOT_CACHE.get_or_build(
        "midi_fx", _build_midi_fx_catalog_snapshot
    )


def midi_fx_catalog(query: str | None = None) -> dict[str, dict[str, Any]]:
    """Return structured metadata for every built-in fluent ``MidiFXChain`` stage builder."""
    snapshot, cached_json = _get_midi_fx_catalog_snapshot()
    return _CATALOG_SNAPSHOT_CACHE.clone_snapshot(snapshot, cached_json, query)


def _build_midi_fx_catalog_snapshot() -> dict[str, dict[str, Any]]:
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
        "arpgen": (
            "arpeggiator",
            ["midi", "midi_fx", "arpeggiator", "pattern", "downspout"],
            [],
            [],
        ),
        "bassgen": (
            "generative",
            ["midi", "midi_fx", "bass", "generative", "downspout"],
            [],
            [],
        ),
        "cadence": (
            "harmony",
            ["midi", "midi_fx", "cadence", "chords", "harmony", "downspout"],
            [],
            [],
        ),
        "conductor": (
            "expression",
            ["midi", "midi_fx", "dynamics", "rubato", "phrasing", "downspout"],
            [],
            [],
        ),
        "counterpointer": (
            "harmony",
            ["midi", "midi_fx", "counterpoint", "species", "melody", "downspout"],
            [],
            [],
        ),
        "drift": (
            "generative",
            ["midi", "midi_fx", "drift", "stochastic", "evolution", "downspout"],
            [],
            [],
        ),
        "drumgen": (
            "generative",
            ["midi", "midi_fx", "drums", "rhythm", "generative", "downspout"],
            [],
            [],
        ),
        "ghost": (
            "rhythm",
            ["midi", "midi_fx", "ghost", "grace-notes", "syncopation", "downspout"],
            [],
            [],
        ),
        "harmonic_atlas": (
            "harmony",
            ["midi", "midi_fx", "tonnetz", "neo-riemannian", "chords", "downspout"],
            [],
            [],
        ),
        "lifeform": (
            "sequencer",
            ["midi", "midi_fx", "cellular-automaton", "game-of-life", "downspout"],
            [],
            [],
        ),
        "markov": (
            "generative",
            ["midi", "midi_fx", "markov", "melody", "stochastic", "downspout"],
            [],
            [],
        ),
        "melevolve": (
            "generative",
            ["midi", "midi_fx", "genetic", "evolution", "melody", "downspout"],
            [],
            [],
        ),
        "melgen": (
            "generative",
            ["midi", "midi_fx", "melody", "contour", "generative", "downspout"],
            [],
            [],
        ),
        "mnemosyne": (
            "generative",
            ["midi", "midi_fx", "motif", "memory", "variation", "downspout"],
            [],
            [],
        ),
        "oracle": (
            "generative",
            ["midi", "midi_fx", "factor-oracle", "improvisation", "downspout"],
            [],
            [],
        ),
        "padseq": (
            "sequencer",
            ["midi", "midi_fx", "pad", "chords", "voice-leading", "downspout"],
            [],
            [],
        ),
        "polymeter": (
            "sequencer",
            ["midi", "midi_fx", "polymeter", "euclidean", "polyrhythm", "downspout"],
            [],
            [],
        ),
        "sprout": (
            "generative",
            ["midi", "midi_fx", "l-system", "fractal", "grammar", "downspout"],
            [],
            [],
        ),
        "worms": (
            "generative",
            ["midi", "midi_fx", "worms", "trajectory", "generative", "downspout"],
            [],
            [],
        ),
        "xoxolo": (
            "sequencer",
            ["midi", "midi_fx", "x0x", "ratchet", "step-sequencer", "downspout"],
            [],
            [],
        ),
        "gater": (
            "routing",
            ["midi", "midi_fx", "router", "split", "gater", "downspout"],
            [],
            [],
        ),
        "gremlin_driver": (
            "modulation",
            ["midi", "midi_fx", "chaos", "glitch", "jitter", "downspout"],
            [],
            [],
        ),
        "ground": (
            "harmony",
            ["midi", "midi_fx", "bass", "pedal-tone", "grounding", "downspout"],
            [],
            [],
        ),
        "m_mix": (
            "routing",
            ["midi", "midi_fx", "mixer", "probabilistic", "merge", "downspout"],
            [],
            [],
        ),
        "mixgen": (
            "modulation",
            ["midi", "midi_fx", "mix", "cc", "curve", "downspout"],
            [],
            [],
        ),
        "retune": (
            "tuning",
            ["midi", "midi_fx", "microtonal", "edo", "just-intonation", "downspout"],
            [],
            [],
        ),
        "sidecar": (
            "harmony",
            ["midi", "midi_fx", "harmony", "companion", "follower", "downspout"],
            [],
            [],
        ),
        "t0x1c": (
            "sequencer",
            ["midi", "midi_fx", "sequencer", "chords", "euclid", "generative", "swtd"],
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
            "import_path": f"vibewhl.core.midi_fx.MidiFXChain.{name}",
            "dispatch": {
                "factory_mode": "midi_fx_chain_method",
                "chain_method": name,
            },
        }

    from vibewhl.core.midi_fx_rack import MidiFXRack

    rack_doc = (inspect.getdoc(MidiFXRack) or "").splitlines()
    entries["MidiFXRack"] = {
        "name": "MidiFXRack",
        "kind": "midi_fx_rack",
        "category": "routing",
        "tags": ["midi", "midi_fx", "rack", "routing", "macros"],
        "aliases": [],
        "presets": [],
        "parameters": _param_meta(MidiFXRack),
        "description": rack_doc[0] if rack_doc else "",
        "import_path": "vibewhl.core.midi_fx_rack.MidiFXRack",
        "dispatch": {
            "factory_mode": "callable",
            "chain_method": None,
        },
    }

    _enrich_catalog_choices(entries)
    return entries


def _get_modulator_catalog_snapshot() -> tuple[dict[str, dict[str, Any]], str | None]:
    return _CATALOG_SNAPSHOT_CACHE.get_or_build(
        "modulator", _build_modulator_catalog_snapshot
    )


def modulator_catalog(query: str | None = None) -> dict[str, dict[str, Any]]:
    """Return structured metadata for every built-in modulation source class."""
    snapshot, cached_json = _get_modulator_catalog_snapshot()
    return _CATALOG_SNAPSHOT_CACHE.clone_snapshot(snapshot, cached_json, query)


def _build_modulator_catalog_snapshot() -> dict[str, dict[str, Any]]:
    from vibewhl.core._modulator_registry import (
        MODULATOR_REGISTRY,
        load_modulator_class,
    )

    entries: dict[str, dict[str, Any]] = {}
    for cls_name, spec in MODULATOR_REGISTRY.items():
        cls = load_modulator_class(cls_name)
        doc = (inspect.getdoc(cls) or "").splitlines()
        entries[cls_name] = {
            "name": cls_name,
            "kind": "modulator",
            "category": spec.category,
            "tags": list(spec.tags),
            "parameters": _param_meta(cls.__init__),
            "description": doc[0] if doc else "",
            "import_path": f"{spec.module_path}.{cls_name}",
            "dispatch": {
                "factory_mode": "callable",
                "chain_method": None,
            },
        }
    return entries


def _get_export_catalog_snapshot() -> tuple[dict[str, dict[str, Any]], str | None]:
    return _CATALOG_SNAPSHOT_CACHE.get_or_build(
        "export", _build_export_catalog_snapshot
    )


def export_catalog(query: str | None = None) -> dict[str, dict[str, Any]]:
    """Return structured metadata for audio export formats, configs, metadata tags, and dithering."""
    snapshot, cached_json = _get_export_catalog_snapshot()
    return _CATALOG_SNAPSHOT_CACHE.clone_snapshot(snapshot, cached_json, query)


def _build_export_catalog_snapshot() -> dict[str, dict[str, Any]]:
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


def _get_subsystem_catalog_snapshot() -> tuple[dict[str, dict[str, Any]], str | None]:
    return _CATALOG_SNAPSHOT_CACHE.get_or_build(
        "subsystem", _build_subsystem_catalog_snapshot
    )


def subsystem_catalog(query: str | None = None) -> dict[str, dict[str, Any]]:
    """Return structured metadata for high-level DAW subsystems and workflows."""
    snapshot, cached_json = _get_subsystem_catalog_snapshot()
    return _CATALOG_SNAPSHOT_CACHE.clone_snapshot(snapshot, cached_json, query)


def _build_subsystem_catalog_snapshot() -> dict[str, dict[str, Any]]:
    from vibewhl.core.pro_cue_sheet import PRO_USAGE_CODES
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
        SubsystemSpec(
            name="modular_cv",
            category="modulation",
            tags=("modular", "cv", "lfo", "envelope", "v0lt", "aquanode", "patch"),
            symbol_refs=(
                ("vibewhl.core.aquanode_modular", "AquanodeModularPatch"),
                ("vibewhl.core.aquanode_modular", "AquanodeModularPatchModulator"),
                ("vibewhl.core.aquanode_modular", "SkewLFO"),
                ("vibewhl.core.aquanode_modular", "StateMorphModulator"),
                ("vibewhl.core.swtd_control", "V0ltControl"),
                ("vibewhl.core.swtd_control", "V0ltJackModulator"),
                ("vibewhl.core.swtd_control", "T0x1cSequencer"),
            ),
            description="Fixed-48 kHz modular CV blocks, patch graphs, and Eurorack V0ltControl/T0x1c adapters unified with ModulationGraph.",
        ),
        SubsystemSpec(
            name="aquanode_palettes",
            category="sound-design",
            tags=("aquanode", "palette", "genre", "presets", "synths", "fx"),
            symbol_refs=(
                ("vibewhl.assembly.aquanode_palettes", "AQUANODE_PALETTES"),
                ("vibewhl.assembly.aquanode_palettes", "AquanodePalette"),
                ("vibewhl.assembly.aquanode_palettes", "get_aquanode_palette"),
                ("vibewhl.assembly.aquanode_palettes", "list_aquanode_palettes"),
            ),
            description="Curated multi-track Aquanode synth, drum, and FX genre palettes.",
        ),
        SubsystemSpec(
            name="aquanode_presets",
            category="presets",
            tags=("aquanode", "dx7", "vital", "fxp", "sysex", "preset", "wavetable"),
            symbol_refs=(
                ("vibewhl.instruments.aquanode_presets", "AlphaPreset"),
                ("vibewhl.instruments.aquanode_presets", "DX7Patch"),
                ("vibewhl.instruments.aquanode_presets", "VitalPreset"),
                ("vibewhl.instruments.aquanode_presets", "load_alpha_fxp"),
                ("vibewhl.instruments.aquanode_presets", "load_dx7_bank"),
                ("vibewhl.instruments.aquanode_presets", "load_vital_preset"),
                ("vibewhl.instruments.aquanode_presets", "load_aquanode_midi_pattern"),
            ),
            description="Binary preset importers for DX7 SysEx banks, Vital presets/wavetables, Alpha FXP, and Aquanode MIDI patterns.",
        ),
        SubsystemSpec(
            name="downspout_midi",
            category="midi-fx",
            tags=("downspout", "midi", "generative", "sequencer", "harmony", "rhythm"),
            symbol_refs=(
                ("vibewhl.core.downspout_midi", "ArpgenMidi"),
                ("vibewhl.core.downspout_midi", "BassgenMidi"),
                ("vibewhl.core.downspout_midi", "CadenceMidi"),
                ("vibewhl.core.downspout_midi", "ConductorMidi"),
                ("vibewhl.core.downspout_midi", "CounterpointerMidi"),
                ("vibewhl.core.downspout_midi", "DriftMidi"),
                ("vibewhl.core.downspout_midi", "DrumgenMidi"),
                ("vibewhl.core.downspout_midi", "GaterMidi"),
                ("vibewhl.core.downspout_midi", "GhostMidi"),
            ),
            description="Pure-Python generative MIDI sequencers, harmonizers, and rhythmic processors.",
        ),
        SubsystemSpec(
            name="spatial_ambisonics",
            category="spatial",
            tags=(
                "spatial",
                "ambisonics",
                "foa",
                "binaural",
                "surround",
                "multichannel",
            ),
            symbol_refs=(
                ("vibewhl.core.multichannel", "MultichannelBuffer"),
                ("vibewhl.core.multichannel", "ChannelLayout"),
                ("vibewhl.fx.ambisonics", "encode_foa_ambix"),
                ("vibewhl.fx.ambisonics", "decode_foa_binaural"),
                ("vibewhl.fx.ambisonics", "rotate_foa_ambix"),
                ("vibewhl.assembly.spatial_scene", "SpatialScene"),
                ("vibewhl.assembly.spatial_scene", "SpatialSource"),
            ),
            description="Multichannel layouts, First-Order Ambisonics (AmbiX/FuMa) encoding/decoding/rotation, and 3D SpatialScene rendering.",
        ),
        SubsystemSpec(
            name="audio_alignment",
            category="audio",
            tags=("alignment", "phase", "multi-mic", "vocal-double", "warp", "timing"),
            symbol_refs=(
                ("vibewhl.core.alignment", "AlignmentReport"),
                ("vibewhl.core.alignment", "align_clip_to_guide"),
                ("vibewhl.core.alignment", "align_audio_warp_markers"),
                ("vibewhl.core.alignment", "align_audio_pitch_map"),
            ),
            description="Phase-coherent multi-mic time alignment and vocal double/harmony timing alignment.",
        ),
        SubsystemSpec(
            name="control_room_dsp",
            category="mixing",
            tags=(
                "control-room",
                "monitor",
                "speaker-profile",
                "crossfeed",
                "headphone-cal",
            ),
            symbol_refs=(
                ("vibewhl.fx.control_room", "SPEAKER_PROFILES"),
                ("vibewhl.fx.control_room", "CHANNEL_MODES"),
                ("vibewhl.fx.control_room", "HeadphoneCalBand"),
                ("vibewhl.fx.control_room", "apply_binaural_crossfeed"),
                ("vibewhl.fx.control_room", "apply_headphone_cal"),
                ("vibewhl.fx.control_room", "apply_control_room_dsp"),
            ),
            description="Control Room monitoring DSP: speaker translation profiles, binaural crossfeed, headphone calibration, and channel audition modes.",
        ),
        SubsystemSpec(
            name="spectral_dynamics",
            category="dynamics",
            tags=("spectral", "dynamics", "sidechain", "ducking", "vocal-rider"),
            symbol_refs=(
                ("vibewhl.fx.spectral_dynamics", "spectral_sidechain_duck"),
                ("vibewhl.fx.spectral_dynamics", "vocal_rider"),
                ("vibewhl.fx.spectral_dynamics", "analyze_vocal_rider_lane"),
            ),
            description="Frequency-selective STFT spectral sidechain ducking and automated vocal level riding.",
        ),
        SubsystemSpec(
            name="scene_matrix",
            category="workflow",
            tags=("scene", "matrix", "clip", "launcher", "follow-action", "session"),
            symbol_refs=(
                ("vibewhl.core.scene_matrix", "SceneMatrix"),
                ("vibewhl.core.scene_matrix", "Scene"),
                ("vibewhl.core.scene_matrix", "ClipSlot"),
                ("vibewhl.core.scene_matrix", "FollowAction"),
            ),
            description="Non-linear clip-launching scene matrix with follow actions compiling to deterministic playlists.",
        ),
        SubsystemSpec(
            name="articulation_maps",
            category="midi",
            tags=("articulation", "keyswitch", "expression", "orchestral", "midi"),
            symbol_refs=(
                ("vibewhl.core.articulation", "ArticulationMap"),
                ("vibewhl.core.articulation", "ArticulationRule"),
            ),
            description="Declarative orchestral articulation maps translating symbolic note articulations to keyswitches, CC, and program changes.",
        ),
        SubsystemSpec(
            name="album_mastering",
            category="mastering",
            tags=("album", "montage", "ddp", "cue-sheet", "mastering", "crossfade"),
            symbol_refs=(
                ("vibewhl.assembly.album", "AlbumTrack"),
                ("vibewhl.assembly.album", "AlbumMontage"),
                ("vibewhl.assembly.album", "AlbumMasterReport"),
            ),
            description="Multi-track album mastering montage with loudness normalization, gap/crossfade sequencing, and CUE sheet generation.",
        ),
        SubsystemSpec(
            name="timeline_interchange",
            category="interchange",
            tags=("timeline", "cues", "markers", "srt", "vtt", "edl", "fcpxml", "csv"),
            presets=("csv", "edl", "fcpxml", "srt", "vtt"),
            symbol_refs=(
                ("vibewhl.core.timeline_interchange", "TimelineCue"),
                ("vibewhl.core.timeline_interchange", "export_timeline_cues"),
                ("vibewhl.core.timeline_interchange", "import_timeline_cues"),
                ("vibewhl.core.timeline_interchange", "apply_cues_to_lanes"),
            ),
            description="Timeline marker, section, and subtitle cue interchange across CSV, CMX3600 EDL, FCPXML, SRT, and WebVTT.",
        ),
        SubsystemSpec(
            name="reaper_rpp",
            category="interchange",
            tags=("reaper", "rpp", "interchange", "export", "import", "daw"),
            symbol_refs=(
                ("vibewhl.assembly.rpp", "export_rpp"),
                ("vibewhl.assembly.rpp", "import_rpp"),
            ),
            description="REAPER (.rpp) project interchange for tracks, tempo maps, regions, markers, and MIDI items.",
        ),
        SubsystemSpec(
            name="autosampler",
            category="instruments",
            tags=("autosampler", "sfz", "sampling", "multisample", "instrument"),
            symbol_refs=(
                ("vibewhl.instruments.autosampler", "AutoSampleConfig"),
                ("vibewhl.instruments.autosampler", "AutoSampleResult"),
                ("vibewhl.instruments.autosampler", "auto_sample"),
            ),
            description="Automated instrument multi-sampling and SFZ bank generation across pitch and velocity layers.",
        ),
        SubsystemSpec(
            name="otio_interchange",
            category="interchange",
            tags=(
                "otio",
                "opentimelineio",
                "timeline",
                "interchange",
                "export",
                "import",
            ),
            symbol_refs=(
                ("vibewhl.assembly.otio", "export_otio"),
                ("vibewhl.assembly.otio", "import_otio"),
            ),
            description="OpenTimelineIO (.otio) timeline interchange with clip trim/polarity metadata and ADR 0025 drop reporting.",
        ),
        SubsystemSpec(
            name="session_players",
            category="midi",
            tags=(
                "session-player",
                "bass",
                "drums",
                "keyboard",
                "generative",
                "arrangement",
            ),
            symbol_refs=(
                ("vibewhl.core.session_players", "SessionPlayer"),
                ("vibewhl.core.session_players", "BassPlayer"),
                ("vibewhl.core.session_players", "DrummerPlayer"),
                ("vibewhl.core.session_players", "KeyboardPlayer"),
                ("vibewhl.core.session_players", "ArrangementContext"),
            ),
            description="Arrangement-aware generative MIDI session players following chord and section timelines.",
        ),
        SubsystemSpec(
            name="pitch_map",
            category="audio",
            tags=("pitch", "melodyne", "tuning", "formant", "notes", "audio"),
            symbol_refs=(
                ("vibewhl.core.pitch_map", "AudioPitchMap"),
                ("vibewhl.core.pitch_map", "PitchNote"),
            ),
            description="Note-level audio pitch analysis, editing, and resynthesis map.",
        ),
        SubsystemSpec(
            name="ir_capture",
            category="audio",
            tags=("ir", "impulse-response", "sine-sweep", "deconvolution", "reverb"),
            symbol_refs=(
                ("vibewhl.core.ir_capture", "generate_log_sine_sweep"),
                ("vibewhl.core.ir_capture", "deconvolve_sine_sweep"),
            ),
            description="Logarithmic sine-sweep generation and FFT deconvolution for room/cabinet impulse response capture.",
        ),
        SubsystemSpec(
            name="reverse_engineer",
            category="analysis",
            tags=("reverse-engineer", "reference", "timbre", "eq-match", "analysis"),
            symbol_refs=(
                ("vibewhl.core.reverse_engineer", "reverse_engineer_mix"),
                ("vibewhl.core.reverse_engineer", "analyze_reference_timbre"),
            ),
            description="Reference-track timbre, stereo, and mix reverse-engineering analysis.",
        ),
        SubsystemSpec(
            name="groove_pool",
            category="workflow",
            tags=("groove", "quantize", "swing", "groove-track", "warp", "midi"),
            symbol_refs=(
                ("vibewhl.theory.groove", "GrooveTemplate"),
                ("vibewhl.theory.groove", "apply_groove"),
                ("vibewhl.core.warp", "quantize_audio_warp_markers"),
                ("vibewhl.assembly", "Session.add_groove"),
                ("vibewhl.assembly", "Session.set_groove_track"),
            ),
            description="Session Groove Pool, Groove Track leader sync, and non-destructive audio/MIDI groove quantization.",
        ),
        SubsystemSpec(
            name="preflight_mix_check",
            category="analysis",
            tags=(
                "preflight",
                "mono-loss",
                "hygiene",
                "masking",
                "tonal-balance",
                "delivery",
            ),
            symbol_refs=(
                ("vibewhl.assembly", "PreflightMixReport"),
                ("vibewhl.assembly", "PreflightCheckItem"),
                ("vibewhl.assembly", "run_session_preflight"),
                ("vibewhl.core.analysis", "measure_mono_sum_loss"),
                ("vibewhl.assembly", "Session.preflight_check"),
            ),
            description="Unified pre-flight mix diagnostics combining session hygiene, per-band mono-sum level loss, stem masking, tonal balance, and delivery compliance.",
        ),
        SubsystemSpec(
            name="dialogue_post",
            category="mixing",
            tags=(
                "dialogue",
                "automix",
                "dugan",
                "podcast",
                "ripple",
                "pause-tightening",
            ),
            symbol_refs=(
                ("vibewhl.fx.dialogue_automix", "dialogue_automix"),
                ("vibewhl.fx.dialogue_automix", "DialogueAutomixResult"),
                ("vibewhl.core.dialogue", "tighten_multitrack_pauses"),
                ("vibewhl.core.dialogue", "TightenPausesResult"),
            ),
            description="Multitrack Dugan-style dialogue automixing and synchronized ripple pause tightening.",
        ),
        SubsystemSpec(
            name="pro_cue_sheet",
            category="interchange",
            tags=("pro", "cue-sheet", "ascap", "bmi", "rapidcue", "ipi", "royalties"),
            presets=tuple(sorted(PRO_USAGE_CODES)),
            symbol_refs=(
                ("vibewhl.core.pro_cue_sheet", "ProCueSheet"),
                ("vibewhl.core.pro_cue_sheet", "ProCueEntry"),
                ("vibewhl.core.pro_cue_sheet", "CueCredit"),
                ("vibewhl.core.pro_cue_sheet", "PRO_USAGE_CODES"),
                ("vibewhl.assembly", "Session.export_pro_cue_sheet"),
            ),
            description="ASCAP/BMI RapidCue CSV and JSON PRO music cue sheet model with usage codes, IPI/CAE validation, and ownership split checks.",
        ),
        SubsystemSpec(
            name="render_matrix",
            category="workflow",
            tags=("render-matrix", "variants", "regions", "batch", "session"),
            symbol_refs=(
                ("vibewhl.assembly", "Session.add_mix_variant"),
                ("vibewhl.assembly", "Session.set_render_matrix"),
                ("vibewhl.assembly", "Session.render_matrix_batch"),
                ("vibewhl.assembly.render_queue", "RenderJob"),
            ),
            description="Persisted named MixVariants and region x variant render matrix with DAWproject sidecar v5 persistence and CLI execution.",
        ),
        SubsystemSpec(
            name="batch_processor",
            category="workflow",
            tags=("batch", "audio", "loudness", "wildcards", "convert", "fx"),
            symbol_refs=(
                ("vibewhl.assembly.batch_processor", "batch_process_audio"),
                ("vibewhl.assembly.batch_processor", "BatchProcessReport"),
                ("vibewhl.assembly.batch_processor", "expand_batch_inputs"),
                ("vibewhl.assembly.batch_processor", "format_batch_output_name"),
            ),
            description="Multi-file batch audio processor with FXChain, loudness targeting, format conversion, wildcard naming, and dry-run/overwrite guards.",
        ),
        SubsystemSpec(
            name="video_audio_io",
            category="io",
            tags=("video", "mp4", "mov", "ffmpeg", "extract", "mux", "timecode"),
            symbol_refs=(
                ("vibewhl.core.video", "probe_video_metadata"),
                ("vibewhl.core.video", "extract_audio_from_video"),
                ("vibewhl.core.video", "mux_audio_into_video"),
                ("vibewhl.core.video", "VideoMetadata"),
                ("vibewhl.core.video", "VideoMuxResult"),
            ),
            description="Opt-in FFmpeg MP4/MOV video metadata probing, audio stream selection/extraction, and stream-copy video muxing with timecode sync.",
        ),
    )

    return {spec.name: spec.to_entry() for spec in specs}


class CatalogRegistry:
    """Unified registry aggregating all vibewhl discovery catalogs and their emitted kinds."""

    GROUP_NAMES: ClassVar[tuple[str, ...]] = (
        "instruments",
        "effects",
        "midi_fx",
        "modulators",
        "export",
        "subsystems",
    )

    GROUP_ALIASES: ClassVar[dict[str, str]] = {
        "instrument": "instruments",
        "instruments": "instruments",
        "effect": "effects",
        "effects": "effects",
        "midi_fx": "midi_fx",
        "modulator": "modulators",
        "modulators": "modulators",
        "export": "export",
        "subsystem": "subsystems",
        "subsystems": "subsystems",
    }

    GROUP_ENTRY_KINDS: ClassVar[dict[str, tuple[str, ...]]] = {
        "instruments": ("instrument", "generator"),
        "effects": CATALOG_EFFECT_KINDS,
        "midi_fx": ("midi_fx_stage", "midi_fx_rack"),
        "modulators": ("modulator",),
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
            "modulators": modulator_catalog(query) if _want("modulators") else {},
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

    @staticmethod
    def _resolve_import_path(import_path: str) -> Any:
        from vibewhl.core.errors import LookupValidationError

        parts = import_path.split(".")
        if len(parts) < 2:
            raise LookupValidationError(
                f"Could not resolve import path '{import_path}'."
            )

        mod_path = ".".join(parts[:-1])
        attr_name = parts[-1]
        module: Any = None
        if mod_path == "vibewhl.fx":
            import vibewhl.fx as _fx_pkg

            module = _fx_pkg
        elif mod_path == "vibewhl.fx.studio_chains":
            from vibewhl.fx import studio_chains as _studio_chains

            module = _studio_chains
        elif mod_path == "vibewhl.core.midi_fx_rack":
            from vibewhl.core import midi_fx_rack as _midi_fx_rack

            module = _midi_fx_rack
        elif mod_path == "vibewhl.core":
            import vibewhl.core as _core_pkg

            module = _core_pkg
        elif mod_path == "vibewhl.instruments":
            import vibewhl.instruments as _inst_pkg

            module = _inst_pkg
        elif mod_path == "vibewhl.theory":
            import vibewhl.theory as _theory_pkg

            module = _theory_pkg

        if module is not None and hasattr(module, attr_name):
            return getattr(module, attr_name)
        raise LookupValidationError(f"Could not resolve import path '{import_path}'.")

    @staticmethod
    def _bind_or_raise(
        target: Any,
        name: str,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> None:
        from vibewhl.core.errors import ParameterValidationError

        try:
            sig = inspect.signature(target)
        except (TypeError, ValueError):
            return
        try:
            sig.bind(*args, **kwargs)
        except TypeError as exc:
            raise ParameterValidationError(
                f"Invalid arguments for catalog entry '{name}': {exc}"
            ) from exc

    def create(
        self,
        name: str,
        *,
        kind: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Lazily instantiate a cataloged instrument, effect, MIDI FX, or modulator by name."""
        from vibewhl.assembly.registry import get_instrument_registry
        from vibewhl.core.errors import LookupValidationError, ParameterValidationError

        kind_norm = (
            kind.strip().lower() if isinstance(kind, str) and kind.strip() else None
        )

        if kind_norm in (None, "instrument", "instruments", "generator"):
            inst_reg = get_instrument_registry()
            inst_cat, _ = inst_reg._get_catalog_snapshot()
            if name in inst_cat:
                try:
                    return inst_reg.create(name, **kwargs)
                except TypeError as exc:
                    raise ParameterValidationError(
                        f"Invalid arguments for instrument '{name}': {exc}"
                    ) from exc
            if kind_norm is not None:
                raise LookupValidationError(
                    f"Unknown instrument '{name}'.",
                    valid_values=sorted(inst_cat),
                )

        if kind_norm in (None, "effect", "effects", *CATALOG_EFFECT_KINDS):
            fx_cat, _ = _get_effect_catalog_snapshot(
                include_standalone=True, include_deprecated=True
            )
            lookup_name = (
                f"standalone:{name}"
                if kind_norm == "standalone" and f"standalone:{name}" in fx_cat
                else name
            )
            if lookup_name in fx_cat:
                entry = fx_cat[lookup_name]
                dispatch = entry.get("dispatch") or {}
                factory_mode = str(dispatch.get("factory_mode") or "callable")
                chain_method = dispatch.get("chain_method")
                import_path = str(entry.get("import_path") or f"vibewhl.fx.{name}")

                if factory_mode == "studio_fx":
                    from vibewhl.fx.chain import FXChain

                    return FXChain().studio_fx(name, **kwargs)
                if factory_mode == "fx_chain_method":
                    from vibewhl.fx.chain import FXChain

                    method_name = str(chain_method or name)
                    method = getattr(FXChain(), method_name)
                    self._bind_or_raise(method, name, (), kwargs)
                    return method(**kwargs)

                target = self._resolve_import_path(import_path)
                if factory_mode == "constant":
                    if kwargs:
                        raise ParameterValidationError(
                            f"Catalog entry '{name}' is a constant and does not accept keyword arguments."
                        )
                    return target
                if factory_mode == "standalone_buffer_fn":
                    sig = inspect.signature(target)
                    sig_params = list(sig.parameters.values())
                    buf_param = sig_params[0].name if sig_params else "buf"
                    if buf_param in kwargs:
                        self._bind_or_raise(target, name, (), kwargs)
                        return target(**kwargs)
                    self._bind_or_raise(target, name, (None,), kwargs)
                    from vibewhl.fx.chain import FXChain

                    bound_kwargs = dict(kwargs)
                    stage_name = name.split(":", 1)[-1]

                    def _standalone_stage(buf: Any) -> Any:
                        return target(buf, **bound_kwargs)

                    _standalone_stage.__name__ = stage_name
                    return FXChain().add_stage(_standalone_stage, name=stage_name)

                if callable(target):
                    self._bind_or_raise(target, name, (), kwargs)
                    return target(**kwargs)
                return target
            if kind_norm is not None:
                raise LookupValidationError(
                    f"Unknown effect '{name}'.",
                    valid_values=sorted(fx_cat),
                )

        if kind_norm in (None, "midi_fx", "midi_fx_stage", "midi_fx_rack"):
            mfx_cat, _ = _get_midi_fx_catalog_snapshot()
            if name in mfx_cat:
                entry = mfx_cat[name]
                dispatch = entry.get("dispatch") or {}
                factory_mode = str(
                    dispatch.get("factory_mode") or "midi_fx_chain_method"
                )
                chain_method = dispatch.get("chain_method")
                if factory_mode == "midi_fx_chain_method":
                    from vibewhl.core.midi_fx import MidiFXChain

                    method = getattr(MidiFXChain(), str(chain_method or name))
                    self._bind_or_raise(method, name, (), kwargs)
                    return method(**kwargs)
                import_path = str(entry.get("import_path") or "")
                target = self._resolve_import_path(import_path)
                self._bind_or_raise(target, name, (), kwargs)
                return target(**kwargs)
            if kind_norm is not None:
                raise LookupValidationError(
                    f"Unknown MIDI FX entry '{name}'.",
                    valid_values=sorted(mfx_cat),
                )

        if kind_norm in (None, "modulator", "modulators"):
            mod_cat, _ = _get_modulator_catalog_snapshot()
            if name in mod_cat:
                from vibewhl.core._modulator_registry import load_modulator_class

                mod_cls = load_modulator_class(name)
                self._bind_or_raise(mod_cls, name, (), kwargs)
                return mod_cls(**kwargs)
            if kind_norm is not None:
                raise LookupValidationError(
                    f"Unknown modulator '{name}'.",
                    valid_values=sorted(mod_cat),
                )

        raise LookupValidationError(
            f"Unknown catalog entry '{name}'"
            + (f" for kind '{kind}'." if kind else "."),
        )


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
        from vibewhl.assembly.registry import get_instrument_registry

        inst_snap, _ = get_instrument_registry()._get_catalog_snapshot()
        for name, meta in inst_snap.items():
            if query and not matches_catalog_entry(meta, query):
                continue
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
        fx_snap, _ = _get_effect_catalog_snapshot()
        for name, meta in fx_snap.items():
            if query and not _matches(meta, query):
                continue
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
        mfx_snap, _ = _get_midi_fx_catalog_snapshot()
        for name, meta in mfx_snap.items():
            if query and not _matches(meta, query):
                continue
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
        mod_snap, _ = _get_modulator_catalog_snapshot()
        for name, meta in mod_snap.items():
            if query and not _matches(meta, query):
                continue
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
