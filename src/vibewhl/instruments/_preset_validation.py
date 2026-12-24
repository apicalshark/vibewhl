"""Layer 2 preset source and path-gate validation for file-backed instruments.

Validates bundled/registry identifiers versus local filesystem paths before
any instrument performs disk I/O. Reads ``DRUM_PRESETS`` and
``SPECTRAL_PRESETS`` key sets via ``vibewhl.core._hooks`` to preserve acyclic
sibling boundaries inside ``vibewhl.instruments``.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import TYPE_CHECKING

from vibewhl.core._hooks import get_preset_key_providers
from vibewhl.core.errors import ParameterValidationError

if TYPE_CHECKING:
    from vibewhl.core.presets import Preset, PresetKind

_FALLBACK_PATH_KEYS: tuple[str, ...] = ("path", "sfz_path", "sf2_path", "source")

__all__ = [
    "_FALLBACK_PATH_KEYS",
    "_is_known_bundled_source",
    "_looks_like_filesystem_path",
    "_validate_preset_paths",
    "_validate_preset_source",
]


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
    from vibewhl.instruments.sample_library import list_wavetables, resolve_sample

    drum_preset_keys, spectral_preset_keys = get_preset_key_providers()

    if kind in ("sampler", "beat_slicer", "drum_kit", "granular", "multi_zone_sampler"):
        if _looks_like_filesystem_path(source):
            return False
        if source in drum_preset_keys():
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
        if source.strip().lower() in spectral_preset_keys():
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
            raise ParameterValidationError(
                f"Preset '{preset_name}' ({kind}) field '{field_name}' references path "
                f"'{source}' outside allowed_root '{root}'; pass a path inside allowed_root "
                "or allow_external_paths=True for trusted presets."
            )
        return str(candidate), False

    raise ParameterValidationError(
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

    if (
        kind not in ("drum_kit", "multi_zone_sampler")
        and preset.instrument
        and not (
            kind in ("spectral_synth", "spectral")
            and preset.instrument.strip().lower() in ("spectral_synth", "spectral")
        )
    ):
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
