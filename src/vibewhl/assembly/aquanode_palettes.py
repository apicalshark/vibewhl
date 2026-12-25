"""Curated Aquatic, Ambient, Dub, and Colorbass studio palettes for Aquanode."""

from __future__ import annotations

from dataclasses import dataclass

from vibewhl.core.errors import LookupValidationError

__all__ = [
    "AQUANODE_PALETTES",
    "AquanodePalette",
    "get_aquanode_palette",
    "list_aquanode_palettes",
]


@dataclass(frozen=True)
class AquanodePalette:
    """Curated studio palette pairing Aquanode synths, FX, and mixing targets."""

    name: str
    description: str
    synths: tuple[str, ...]
    fx_chain: tuple[str, ...]
    spectral_fx: tuple[str, ...]
    bpm_range: tuple[int, int]
    target_lufs: float
    tags: tuple[str, ...]


AQUANODE_PALETTES: dict[str, AquanodePalette] = {
    "aquatic_ambient": AquanodePalette(
        name="aquatic_ambient",
        description=(
            "Submerged hydrophone ambience pairing liquid wavetable pads, "
            "Minnaert droplets, deep AquatonReverb, and SpectralSmoothe."
        ),
        synths=(
            "AquanovaSynth",
            "DropletsSynth",
            "TidebreezeSynth",
            "SoundscapeEcologySynth",
        ),
        fx_chain=("AquaFilter", "AquaChorus", "AquatonReverb", "BloomReverb"),
        spectral_fx=("SpectralSmoothe", "SpectralStereoize"),
        bpm_range=(68, 92),
        target_lufs=-16.0,
        tags=("aquatic", "ambient", "underwater", "pads"),
    ),
    "deep_ocean_dub": AquanodePalette(
        name="deep_ocean_dub",
        description=(
            "Hypnotic dub chords and sub pressure with DubEcho tape feedback, "
            "SpringTank splash, and WarmLadder filtering."
        ),
        synths=(
            "AlphaBetaSynth",
            "Acid303Synth",
            "Drum808Synth",
            "AquaDrumkitSynth",
        ),
        fx_chain=("WarmLadder", "DubEcho", "SpringTank", "OptoComp"),
        spectral_fx=("SpectralGate", "SpectralFilter"),
        bpm_range=(114, 126),
        target_lufs=-11.5,
        tags=("dub", "dub-techno", "echo", "bass"),
    ),
    "colorbass_shimmer": AquanodePalette(
        name="colorbass_shimmer",
        description=(
            "Harmonic colorbass design combining GrowlSynth, pitched ResonateBank, "
            "ThreeBandComp OTT glue, and SpectralMorph vocoding."
        ),
        synths=("GrowlSynth", "VitaSynth", "CombWeaveSynth", "SupersawSynth"),
        fx_chain=(
            "ResonateBank",
            "ClipFold",
            "ThreeBandComp",
            "ShimmerReverb",
        ),
        spectral_fx=("SpectralMorph", "SpectralEnhance", "SpectralResolve"),
        bpm_range=(140, 155),
        target_lufs=-8.5,
        tags=("colorbass", "melodic-dubstep", "resonator", "spectral"),
    ),
    "hydro_idm": AquanodePalette(
        name="hydro_idm",
        description=(
            "Polyrhythmic aquatic IDM with BeatRepeat stutters, ADelaySR aliasing, "
            "granular freezing, and SpectralLatency dispersion."
        ),
        synths=(
            "AliasSynth",
            "GrainFreezeSynth",
            "CoveGrooveSynth",
            "FM12Synth",
        ),
        fx_chain=("BeatRepeat", "ADelaySR", "SRReduce", "Stutter"),
        spectral_fx=("SpectralLatency", "SpectralEdit", "SpecDiff"),
        bpm_range=(128, 148),
        target_lufs=-11.0,
        tags=("idm", "glitch", "granular", "experimental"),
    ),
    "coral_lofi": AquanodePalette(
        name="coral_lofi",
        description=(
            "Warm sun-bleached coastal lo-fi with TapeWobble, TapeEcho, "
            "ChorusVerb83, and electric piano harmonics."
        ),
        synths=(
            "ElectricPianoSynth",
            "SoftPadSynth",
            "Drum909Synth",
            "SummerWindsSynth",
        ),
        fx_chain=("TapeWobble", "TapeEcho", "ChorusVerb83", "ProgramEQ"),
        spectral_fx=("SpectralSmoothe",),
        bpm_range=(76, 94),
        target_lufs=-14.0,
        tags=("lofi", "tape", "chill", "coastal"),
    ),
    "tidal_drone": AquanodePalette(
        name="tidal_drone",
        description=(
            "Infinite harmonic drone textures using SpectralLock freeze, "
            "PhizmOscSynth transwaves, and CepstralMorph timbral blending."
        ),
        synths=(
            "PhizmOscSynth",
            "AdditiveWavetableSynth",
            "BowedSynth",
            "AquatiqueSynth",
        ),
        fx_chain=("BandpassModulator", "Circulator", "BloomReverb", "SmoothHall"),
        spectral_fx=("SpectralLock", "CepstralMorph", "SpectralStereoize"),
        bpm_range=(60, 80),
        target_lufs=-17.0,
        tags=("drone", "ambient", "spectral", "cinematic"),
    ),
    "bioacoustic_soundscape": AquanodePalette(
        name="bioacoustic_soundscape",
        description=(
            "Ecological field-recording synthesis paired with EcoSee bioacoustic "
            "analysis, spatial convolution, and natural acoustic bodies."
        ),
        synths=(
            "SoundscapeEcologySynth",
            "SampleFieldSynth",
            "WindSynth",
            "PluckHarpSynth",
        ),
        fx_chain=("IRForge", "IRConvolve", "ModalBody", "PanFilter"),
        spectral_fx=("SpectralCompare", "SpectralCompress"),
        bpm_range=(64, 100),
        target_lufs=-18.0,
        tags=("bioacoustic", "ecology", "soundscape", "organic"),
    ),
}


def get_aquanode_palette(name: str) -> AquanodePalette:
    """Return a curated :class:`AquanodePalette` by name."""
    key = name.strip().lower()
    if key not in AQUANODE_PALETTES:
        valid = ", ".join(sorted(AQUANODE_PALETTES))
        raise LookupValidationError(
            f"Unknown Aquanode palette {name!r}. Available palettes: {valid}",
            code="unknown_aquanode_palette",
        )
    return AQUANODE_PALETTES[key]


def list_aquanode_palettes(tag: str | None = None) -> list[AquanodePalette]:
    """List curated Aquanode palettes, optionally filtered by tag."""
    palettes = [AQUANODE_PALETTES[k] for k in sorted(AQUANODE_PALETTES)]
    if tag is not None:
        needle = tag.strip().lower()
        palettes = [p for p in palettes if needle in p.tags]
    return palettes
