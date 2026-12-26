"""Agent-facing discovery catalogs: `instrument_catalog()`, `effect_catalog()`, `midi_fx_catalog()`, `export_catalog()`.

Read-only introspection (ADR 0008): structured metadata derived from the live
registries, ``typing.Annotated[..., Param(...)]`` Python signatures, and static
Faust ``hslider`` parsing. Parameter *ranges* are emitted as ``None`` where
upstream code does not declare them -- never invented.
"""

from __future__ import annotations

import inspect
import threading
from dataclasses import dataclass
from typing import Any, ClassVar, get_args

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

_CATALOG_CACHE_LOCK = threading.RLock()
_EFFECT_CATALOG_CACHE: dict[tuple[bool, bool], dict[str, dict[str, Any]]] = {}
_MIDI_FX_CATALOG_CACHE: dict[str, dict[str, Any]] | None = None


from vibewhl.assembly._catalog_choices import _enrich_catalog_choices


def _clone_catalog_value(val: Any) -> Any:
    if isinstance(val, dict):
        return {k: _clone_catalog_value(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_clone_catalog_value(v) for v in val]
    return val


def clear_catalog_caches() -> None:
    """Clear cached catalog snapshots for effects, MIDI FX, and instruments."""
    global _MIDI_FX_CATALOG_CACHE
    with _CATALOG_CACHE_LOCK:
        _EFFECT_CATALOG_CACHE.clear()
        _MIDI_FX_CATALOG_CACHE = None
    from vibewhl.assembly.registry import get_instrument_registry

    get_instrument_registry().invalidate_catalog_cache()


def _matches(entry: dict[str, Any], query: str) -> bool:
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
    )
    return matches_tokenized_query(hay, query)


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
    cache_key = (bool(include_standalone), bool(include_deprecated))
    with _CATALOG_CACHE_LOCK:
        snapshot = _EFFECT_CATALOG_CACHE.get(cache_key)
        if snapshot is None:
            snapshot = _build_effect_catalog_snapshot(
                include_standalone=cache_key[0],
                include_deprecated=cache_key[1],
            )
            _EFFECT_CATALOG_CACHE[cache_key] = snapshot
    if query:
        return {
            k: _clone_catalog_value(v)
            for k, v in snapshot.items()
            if _matches(v, query)
        }
    return {k: _clone_catalog_value(v) for k, v in snapshot.items()}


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
        params = _stage_param_meta(fn, desc) if callable(fn) else []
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
    _aquanode_fx_ranges: dict[str, tuple[float | None, float | None]] = {
        "adi_max_hz": (500.0, 24000.0),
        "adi_num_bands": (2.0, 32.0),
        "amount": (0.0, 2.0),
        "attack_ms": (0.05, 100.0),
        "bands": (1.0, 32.0),
        "bandwidth": (0.3, 4.0),
        "bandwidth_hz": (20.0, 10000.0),
        "bin_shift": (-256.0, 256.0),
        "bits": (1.0, 24.0),
        "bloom_s": (0.01, 5.0),
        "bpm": (30.0, 300.0),
        "carrier_hz": (1.0, 12000.0),
        "ceiling": (0.1, 1.0),
        "center_hz": (60.0, 12000.0),
        "chorus_depth_ms": (0.1, 15.0),
        "chorus_mix": (0.0, 1.0),
        "chorus_rate_hz": (0.05, 8.0),
        "chunk_beats": (0.0625, 8.0),
        "crossover_hz": (80.0, 12000.0),
        "curve": (0.25, 5.0),
        "cutoff_hz": (20.0, 22000.0),
        "damping": (0.05, 1.0),
        "damping_hz": (200.0, 20000.0),
        "decay": (0.1, 1.0),
        "decay_s": (0.1, 20.0),
        "delay_feedback": (0.0, 0.9),
        "delay_l_ms": (0.5, 2000.0),
        "delay_ms": (1.0, 2000.0),
        "delay_r_ms": (0.5, 2000.0),
        "depth": (0.0, 1.0),
        "depth_ms": (0.2, 25.0),
        "depth_oct": (0.0, 3.0),
        "dispersion": (0.0, 0.95),
        "division_beats": (0.03125, 2.0),
        "downsample": (1.0, 16.0),
        "downsample_factor": (1.0, 32.0),
        "drip": (0.0, 1.0),
        "drive": (0.25, 20.0),
        "drive_db": (-12.0, 36.0),
        "drum_rate_hz": (0.1, 10.0),
        "duration_s": (0.02, 8.0),
        "feedback": (-0.95, 0.96),
        "feedforward": (-1.0, 1.0),
        "floor_db": (-96.0, 0.0),
        "flutter_depth": (0.0, 1.0),
        "flutter_depth_ms": (0.0, 5.0),
        "focus_hz": (300.0, 18000.0),
        "fold_blend": (0.0, 1.0),
        "fold_threshold": (0.05, 1.0),
        "folds": (0.5, 8.0),
        "formant_semitones": (-12.0, 12.0),
        "freq_hz": (30.0, 6000.0),
        "freq_l_hz": (20.0, 8000.0),
        "freq_r_hz": (20.0, 8000.0),
        "freq_smooth_bins": (1.0, 31.0),
        "gain_db": (-60.0, 36.0),
        "grid_beats": (0.0625, 4.0),
        "harmonic_mult": (0.25, 16.0),
        "harmonics": (1.0, 8.0),
        "heads": (1.0, 4.0),
        "high_atten_db": (0.0, 14.0),
        "high_boost_db": (0.0, 14.0),
        "high_crossover_hz": (400.0, 16000.0),
        "high_cut_hz": (40.0, 24000.0),
        "high_delay_ms": (1.0, 2000.0),
        "high_feedback": (0.0, 0.95),
        "high_freq_hz": (2000.0, 16000.0),
        "high_gain_db": (-36.0, 24.0),
        "high_pan": (-1.0, 1.0),
        "hiss_db": (-96.0, -12.0),
        "hop_length": (16.0, 4096.0),
        "horn_rate_hz": (0.1, 15.0),
        "hp_hz": (20.0, 4000.0),
        "ir_len": (32.0, 8192.0),
        "knee": (0.0, 1.0),
        "lifter_order": (4.0, 128.0),
        "liquid_depth": (0.0, 1.0),
        "low_atten_db": (0.0, 14.0),
        "low_boost_db": (0.0, 14.0),
        "low_crossover_hz": (40.0, 2000.0),
        "low_cut_hz": (0.0, 22000.0),
        "low_delay_ms": (1.0, 2000.0),
        "low_feedback": (0.0, 0.95),
        "low_freq_hz": (20.0, 300.0),
        "low_gain_db": (-36.0, 24.0),
        "low_pan": (-1.0, 1.0),
        "lp_hz": (400.0, 20000.0),
        "makeup_db": (-12.0, 24.0),
        "max_delay_frames": (0.0, 128.0),
        "max_hz": (100.0, 22000.0),
        "mid_amount": (0.0, 1.0),
        "mid_delay_ms": (1.0, 2000.0),
        "mid_feedback": (0.0, 0.95),
        "mid_gain_db": (-36.0, 24.0),
        "midi_note": (12.0, 115.0),
        "min_hz": (20.0, 16000.0),
        "mix": (0.0, 1.0),
        "mod_depth": (0.0, 1.0),
        "mod_depth_ms": (0.0, 50.0),
        "mod_index": (0.0, 12.0),
        "mod_rate_hz": (0.01, 20.0),
        "mono_below_hz": (0.0, 500.0),
        "morph": (0.0, 1.0),
        "n_fft": (64.0, 8192.0),
        "ott_amount": (0.0, 1.0),
        "pan": (-1.0, 1.0),
        "peak_reduction": (0.0, 1.0),
        "phase_drift": (0.0, 1.0),
        "phaser_mix": (0.0, 1.0),
        "pitch_decay_semitones": (-12.0, 12.0),
        "pitch_semitones": (-24.0, 24.0),
        "position": (0.0, 1.0),
        "predelay_ms": (0.0, 250.0),
        "probability": (0.0, 1.0),
        "q": (0.3, 60.0),
        "rate_hz": (0.02, 20.0),
        "ratio": (1.0, 20.0),
        "reference_phon": (20.0, 100.0),
        "release_ms": (5.0, 2000.0),
        "repeats": (1.0, 16.0),
        "resonance": (0.0, 20.0),
        "room_size": (0.1, 1.0),
        "saturation": (0.5, 8.0),
        "seed": (0.0, 2147483647.0),
        "sensitivity": (0.0, 5.0),
        "sharpness": (0.0, 1.0),
        "shift_hz": (-500.0, 500.0),
        "shift_semitones": (-24.0, 24.0),
        "shimmer_amount": (0.0, 1.0),
        "side_amount": (0.0, 1.0),
        "size": (0.4, 2.5),
        "slice_beats": (0.0625, 2.0),
        "smooth_ms": (0.1, 50.0),
        "spring_splash": (0.0, 1.0),
        "springs": (1.0, 6.0),
        "stages": (2.0, 12.0),
        "stereo_offset_ms": (-200.0, 200.0),
        "stereo_phase_deg": (0.0, 360.0),
        "stereo_spread": (0.0, 1.0),
        "stretch_ratio": (0.25, 4.0),
        "symmetry": (-0.5, 0.5),
        "target_midi": (12.0, 115.0),
        "target_phon": (20.0, 100.0),
        "target_sr": (500.0, 48000.0),
        "tension": (0.0, 1.0),
        "threshold_db": (-90.0, 0.0),
        "tilt_db": (-24.0, 24.0),
        "time_smooth": (0.0, 0.98),
        "tonal_balance": (0.0, 1.0),
        "tone_hz": (500.0, 20000.0),
        "tremolo_depth": (0.0, 1.0),
        "tremolo_hz": (0.1, 16.0),
        "upward_amount": (0.0, 1.0),
        "vibrato_hz": (1.0, 12.0),
        "voices": (1.0, 6.0),
        "width": (0.0, 2.0),
        "wow_depth": (0.0, 1.0),
        "wow_depth_ms": (0.0, 20.0),
    }
    for name, category, fn, presets in extras:
        doc = (inspect.getdoc(fn) or "").splitlines()
        is_duplicate_stage = name in entries
        stage_desc = FX_STAGE_REGISTRY.get(name)
        stage_ranges = dict(stage_desc.param_ranges) if stage_desc is not None else {}
        if getattr(fn, "__module__", "").startswith("vibewhl.fx.aquanode_"):
            stage_ranges.update(_aquanode_fx_ranges)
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
        entries[key] = {
            "name": key,
            "kind": (
                "standalone"
                if is_duplicate_stage
                else _NON_PROCESSOR_CATALOG_KINDS.get(name, "standalone")
            ),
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


def midi_fx_catalog(query: str | None = None) -> dict[str, dict[str, Any]]:
    """Return structured metadata for every built-in fluent ``MidiFXChain`` stage builder."""
    global _MIDI_FX_CATALOG_CACHE
    with _CATALOG_CACHE_LOCK:
        snapshot = _MIDI_FX_CATALOG_CACHE
        if snapshot is None:
            snapshot = _build_midi_fx_catalog_snapshot()
            _MIDI_FX_CATALOG_CACHE = snapshot
    if query:
        return {
            k: _clone_catalog_value(v)
            for k, v in snapshot.items()
            if _matches(v, query)
        }
    return {k: _clone_catalog_value(v) for k, v in snapshot.items()}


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
        }

    _enrich_catalog_choices(entries)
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

    def create(
        self,
        name: str,
        *,
        kind: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Lazily instantiate a cataloged instrument, effect, or MIDI FX stage by name."""
        from vibewhl.assembly.registry import get_instrument_registry
        from vibewhl.core.errors import LookupValidationError

        kind_norm = (
            kind.strip().lower() if isinstance(kind, str) and kind.strip() else None
        )

        if kind_norm in (None, "instrument", "instruments", "generator"):
            inst_reg = get_instrument_registry()
            inst_cat = inst_reg.to_catalog()
            if name in inst_cat:
                return inst_reg.create(name, **kwargs)
            if kind_norm is not None:
                raise LookupValidationError(
                    f"Unknown instrument '{name}'.",
                    valid_values=sorted(inst_cat),
                )

        if kind_norm in (None, "effect", "effects", *CATALOG_EFFECT_KINDS):
            fx_cat = effect_catalog(include_standalone=True, include_deprecated=True)
            if name in fx_cat:
                entry = fx_cat[name]
                import_path = str(entry.get("import_path") or f"vibewhl.fx.{name}")
                attr_name = import_path.rsplit(".", 1)[-1]
                if import_path.startswith("vibewhl.fx.FXChain."):
                    from vibewhl.fx.chain import FXChain

                    return getattr(FXChain(), attr_name)(**kwargs)
                if import_path.startswith("vibewhl.fx.studio_chains."):
                    import vibewhl.fx.studio_chains as _studio_chains_mod

                    target = getattr(_studio_chains_mod, attr_name)
                else:
                    import vibewhl.fx as _fx_pkg

                    target = getattr(_fx_pkg, attr_name)
                if callable(target):
                    return target(**kwargs)
                return target
            if kind_norm is not None:
                raise LookupValidationError(
                    f"Unknown effect '{name}'.",
                    valid_values=sorted(fx_cat),
                )

        if kind_norm in (None, "midi_fx", "midi_fx_stage"):
            mfx_cat = midi_fx_catalog()
            if name in mfx_cat:
                from vibewhl.core.midi_fx import MidiFXChain

                return getattr(MidiFXChain(), name)(**kwargs)
            if kind_norm is not None:
                raise LookupValidationError(
                    f"Unknown MIDI FX stage '{name}'.",
                    valid_values=sorted(mfx_cat),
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
