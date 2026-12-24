"""Assembly-layer preset builders aggregating all playable instruments and FX chains."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, TypeAlias

from vibewhl.core.presets import (
    ALLOWED_MIDI_FX_STAGES,
    CCSpec,
    FXStageSpec,
    MidiFXStageSpec,
    NoteSpec,
    PitchBendSpec,
    Preset,
    PresetKind,
    load_preset,
    notes_from_preset,
    pattern_from_preset,
    preset_from_instrument,
    preset_from_midi_fx_chain,
    preset_from_pattern,
    save_preset,
)
from vibewhl.fx.presets import (
    _build_chain_from_specs,
    _fx_chain_to_specs,
    build_fx_chain_from_preset,
    fx_chain_to_specs,
    preset_from_fx_chain,
)
from vibewhl.instruments.drum_kit import DrumKit
from vibewhl.instruments.drum_synth import DrumSynth
from vibewhl.instruments.faust_synths import Synth
from vibewhl.instruments.granular import GranularSynth
from vibewhl.instruments.parameterized_synths import (
    DrawbarOrgan,
    FMSynth,
    SubtractiveSynth,
)
from vibewhl.instruments.physical_synth import PhysicalSynth
from vibewhl.instruments.rack import InstrumentRack
from vibewhl.instruments.sampler import BeatSlicer, MultiZoneSampler, SampleInstrument
from vibewhl.instruments.sfz import SFZInstrument
from vibewhl.instruments.soundfont import SoundFont
from vibewhl.instruments.spectral_synth import SpectralSynth
from vibewhl.instruments.wavetable import WavetableSynth

PlayableInstrument: TypeAlias = (
    Synth
    | DrumKit
    | SampleInstrument
    | BeatSlicer
    | WavetableSynth
    | SFZInstrument
    | SoundFont
    | InstrumentRack
    | GranularSynth
    | MultiZoneSampler
    | SubtractiveSynth
    | FMSynth
    | DrawbarOrgan
    | PhysicalSynth
    | SpectralSynth
    | DrumSynth
)

__all__ = [
    "ALLOWED_MIDI_FX_STAGES",
    "CCSpec",
    "FXStageSpec",
    "MidiFXStageSpec",
    "NoteSpec",
    "PitchBendSpec",
    "PlayableInstrument",
    "Preset",
    "PresetKind",
    "_build_chain_from_specs",
    "_fx_chain_to_specs",
    "_validate_preset_paths",
    "_validate_preset_source",
    "build_fx_chain_from_preset",
    "build_instrument_from_preset",
    "build_midi_fx_chain_from_preset",
    "fx_chain_to_specs",
    "load_preset",
    "notes_from_preset",
    "pattern_from_preset",
    "preset_from_fx_chain",
    "preset_from_instrument",
    "preset_from_midi_fx_chain",
    "preset_from_pattern",
    "save_preset",
]


_FALLBACK_PATH_KEYS: tuple[str, ...] = ("path", "sfz_path", "sf2_path", "source")


def build_midi_fx_chain_from_preset(preset: Preset) -> Any:
    """Instantiate a ``MidiFXChain`` from a ``kind='midi_fx_chain'`` Preset."""
    from vibewhl.core.midi_fx import MidiFXChain

    return MidiFXChain.from_preset(preset)


def _looks_like_filesystem_path(source: str) -> bool:
    """Return True if ``source`` uses filesystem path syntax rather than a registry/bundled ID."""
    stripped = source.strip()
    if not stripped:
        return True
    if stripped in (".", ".."):
        return True
    if stripped.startswith(("/", "\\", "~", "./", "../", ".\\", "..\\")):
        return True
    if "\\" in stripped:
        return True
    if PurePosixPath(stripped).is_absolute() or PureWindowsPath(stripped).drive:
        return True
    parts = stripped.split("/")
    return any(part in ("", ".", "..") for part in parts)


def _is_known_bundled_source(source: str, *, kind: PresetKind) -> bool:
    """Return True if ``source`` is a known bundled or registry identifier for ``kind``.

    Does not probe arbitrary filesystem paths with ``Path.exists()``.
    """
    from vibewhl.assets import SOUNDFONT_REGISTRY, list_starter_sfz
    from vibewhl.instruments.drum_kit import DRUM_PRESETS
    from vibewhl.instruments.sample_library import list_wavetables, resolve_sample

    if kind in ("sampler", "beat_slicer", "drum_kit", "granular", "multi_zone_sampler"):
        if _looks_like_filesystem_path(source):
            return False
        if source in DRUM_PRESETS:
            return True
        try:
            resolve_sample(source)
            return True
        except (KeyError, ValueError):
            return False

    if kind == "wavetable":
        if _looks_like_filesystem_path(source):
            return False
        if source.lower() in list_wavetables():
            return True
        try:
            resolve_sample(source)
            return True
        except (KeyError, ValueError):
            return False

    if kind in ("sfz", "sfz_instrument"):
        starter_patches = list_starter_sfz()
        if not _looks_like_filesystem_path(source) and "/" not in source:
            starter_key = source.strip().lower().removesuffix(".sfz")
            if starter_key in starter_patches:
                return True
        bundled_paths = {p.resolve() for p in starter_patches.values()}
        return Path(source).expanduser().resolve() in bundled_paths

    if kind in ("spectral_synth", "spectral"):
        if _looks_like_filesystem_path(source):
            return False
        from vibewhl.instruments.spectral_synth import SPECTRAL_PRESETS

        if source.strip().lower() in SPECTRAL_PRESETS:
            return True
        try:
            resolve_sample(source)
            return True
        except (KeyError, ValueError):
            return False

    if kind == "soundfont":
        if _looks_like_filesystem_path(source):
            return False
        return source in SOUNDFONT_REGISTRY

    return False


def _validate_preset_source(
    source: str,
    *,
    kind: PresetKind,
    preset_name: str,
    field_name: str,
    allow_external_paths: bool = False,
    allowed_root: str | Path | None = None,
) -> tuple[str, bool]:
    """Validate a single preset source string against path-gate and root-containment rules.

    Returns ``(validated_source, is_bundled)``.
    """
    is_bundled = _is_known_bundled_source(source, kind=kind)
    if is_bundled:
        if allow_external_paths and kind in (
            "sampler",
            "beat_slicer",
            "drum_kit",
            "wavetable",
            "granular",
            "multi_zone_sampler",
        ):
            return source, False
        return source, True

    if allow_external_paths:
        return source, False

    if allowed_root is not None:
        root = Path(allowed_root).expanduser().resolve()
        candidate = Path(source).expanduser().resolve()
        if not candidate.is_relative_to(root):
            raise ValueError(
                f"Preset '{preset_name}' ({kind}) field '{field_name}' references path "
                f"'{source}' outside allowed_root '{root}'; pass a path inside allowed_root "
                "or allow_external_paths=True for trusted presets."
            )
        return str(candidate), False

    raise ValueError(
        f"Preset '{preset_name}' ({kind}) field '{field_name}' references external or unknown "
        f"source '{source}'; only bundled/registry identifiers are permitted by default. "
        "Pass allowed_root=<dir> to confine local files to a directory, or "
        "allow_external_paths=True for trusted presets."
    )


def _validate_preset_paths(
    preset: Preset,
    *,
    allow_external_paths: bool = False,
    allowed_root: str | Path | None = None,
) -> None:
    """Validate every source/path field on a file-backed instrument ``Preset`` before any I/O."""
    kind = preset.kind
    if kind not in (
        "drum_kit",
        "sampler",
        "beat_slicer",
        "wavetable",
        "sfz",
        "sfz_instrument",
        "soundfont",
        "spectral_synth",
        "spectral",
        "granular",
        "multi_zone_sampler",
    ):
        return

    if kind not in ("drum_kit", "multi_zone_sampler") and preset.instrument:
        _validate_preset_source(
            preset.instrument,
            kind=kind,
            preset_name=preset.name,
            field_name="instrument",
            allow_external_paths=allow_external_paths,
            allowed_root=allowed_root,
        )

    for key in _FALLBACK_PATH_KEYS:
        val = preset.params.get(key)
        if val is not None and str(val).strip():
            _validate_preset_source(
                str(val),
                kind=kind,
                preset_name=preset.name,
                field_name=f"params.{key}",
                allow_external_paths=allow_external_paths,
                allowed_root=allowed_root,
            )

    if kind == "wavetable":
        for wt_key in ("wavetable_b", "osc2_wavetable"):
            wt_val = preset.params.get(wt_key)
            if wt_val is not None and (not isinstance(wt_val, str) or wt_val.strip()):
                _validate_preset_source(
                    str(wt_val),
                    kind=kind,
                    preset_name=preset.name,
                    field_name=f"params.{wt_key}",
                    allow_external_paths=allow_external_paths,
                    allowed_root=allowed_root,
                )

    if kind == "drum_kit":
        for note_id, src in preset.pads.items():
            if src:
                _validate_preset_source(
                    str(src),
                    kind=kind,
                    preset_name=preset.name,
                    field_name=f"pads[{note_id}]",
                    allow_external_paths=allow_external_paths,
                    allowed_root=allowed_root,
                )
        pad_configs_data = preset.params.get("pad_configs")
        if isinstance(pad_configs_data, Mapping):
            for note_key, cfg in pad_configs_data.items():
                if not isinstance(cfg, Mapping):
                    continue
                layers_raw = cfg.get("layers") or []
                for idx, ly in enumerate(layers_raw):
                    if isinstance(ly, Mapping) and ly.get("source") is not None:
                        _validate_preset_source(
                            str(ly["source"]),
                            kind=kind,
                            preset_name=preset.name,
                            field_name=f"params.pad_configs[{note_key}].layers[{idx}].source",
                            allow_external_paths=allow_external_paths,
                            allowed_root=allowed_root,
                        )

    if kind == "multi_zone_sampler":
        from vibewhl.core.buffer import AudioBuffer

        zones_raw = preset.params.get("zones")
        if isinstance(zones_raw, list):
            for idx, item in enumerate(zones_raw):
                if not isinstance(item, Mapping):
                    continue
                zone_src = item.get("source")
                if zone_src is not None and not isinstance(zone_src, AudioBuffer):
                    _validate_preset_source(
                        str(zone_src),
                        kind=kind,
                        preset_name=preset.name,
                        field_name=f"params.zones[{idx}].source",
                        allow_external_paths=allow_external_paths,
                        allowed_root=allowed_root,
                    )


def _preset_path(preset: Preset) -> str | None:
    if preset.instrument:
        return preset.instrument
    for key in ("path", "sfz_path", "sf2_path", "source"):
        if preset.params.get(key):
            return str(preset.params[key])
    return None


_InstrumentPresetBuilder = Callable[
    [Preset, bool, bool, str | Path | None], PlayableInstrument
]


def _wrap_simple_builder(
    builder: Callable[[Preset], PlayableInstrument],
) -> _InstrumentPresetBuilder:
    def _decode(
        preset: Preset,
        _allow_custom_dsp: bool,
        _allow_external_paths: bool,
        _allowed_root: str | Path | None,
    ) -> PlayableInstrument:
        return builder(preset)

    return _decode


def _wrap_path_gated_builder(
    builder: Callable[..., PlayableInstrument],
) -> _InstrumentPresetBuilder:
    def _decode(
        preset: Preset,
        _allow_custom_dsp: bool,
        allow_external_paths: bool,
        allowed_root: str | Path | None,
    ) -> PlayableInstrument:
        return builder(
            preset,
            allow_external_paths=allow_external_paths,
            allowed_root=allowed_root,
        )

    return _decode


_INSTRUMENT_PRESET_BUILDERS: dict[str, _InstrumentPresetBuilder] = {
    "synth": lambda p, dsp, _ext, _root: Synth.from_preset(p, allow_custom_dsp=dsp),
    "drum_kit": _wrap_path_gated_builder(DrumKit.from_preset),
    "drum_synth": _wrap_simple_builder(DrumSynth.from_preset),
    "sampler": _wrap_path_gated_builder(SampleInstrument.from_preset),
    "beat_slicer": _wrap_path_gated_builder(BeatSlicer.from_preset),
    "wavetable": _wrap_path_gated_builder(WavetableSynth.from_preset),
    "sfz": _wrap_path_gated_builder(SFZInstrument.from_preset),
    "sfz_instrument": _wrap_path_gated_builder(SFZInstrument.from_preset),
    "soundfont": _wrap_path_gated_builder(SoundFont.from_preset),
    "instrument_rack": lambda p, dsp, ext, root: InstrumentRack.from_preset(
        p,
        allow_custom_dsp=dsp,
        allow_external_paths=ext,
        allowed_root=root,
    ),
    "granular": _wrap_path_gated_builder(GranularSynth.from_preset),
    "multi_zone_sampler": _wrap_path_gated_builder(MultiZoneSampler.from_preset),
    "subtractive_synth": _wrap_simple_builder(SubtractiveSynth.from_preset),
    "subtractive": _wrap_simple_builder(SubtractiveSynth.from_preset),
    "fm_synth": _wrap_simple_builder(FMSynth.from_preset),
    "fm": _wrap_simple_builder(FMSynth.from_preset),
    "drawbar_organ": _wrap_simple_builder(DrawbarOrgan.from_preset),
    "physical_synth": _wrap_simple_builder(PhysicalSynth.from_preset),
    "physical": _wrap_simple_builder(PhysicalSynth.from_preset),
    "spectral_synth": _wrap_path_gated_builder(SpectralSynth.from_preset),
    "spectral": _wrap_path_gated_builder(SpectralSynth.from_preset),
}


def build_instrument_from_preset(
    preset: Preset,
    *,
    allow_custom_dsp: bool = False,
    allow_external_paths: bool = False,
    allowed_root: str | Path | None = None,
) -> PlayableInstrument:
    """Instantiate a vibewhl instrument from a `Preset` via the declarative codec registry."""
    builder = _INSTRUMENT_PRESET_BUILDERS.get(preset.kind)
    if builder is not None:
        return builder(preset, allow_custom_dsp, allow_external_paths, allowed_root)
    raise ValueError(
        f"Preset kind '{preset.kind}' does not define an instrument; "
        "use pattern_from_preset() for kind='pattern' or build_midi_fx_chain_from_preset() for kind='midi_fx_chain'."
    )
