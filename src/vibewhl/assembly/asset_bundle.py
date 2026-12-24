"""Portable asset bundle collection (``collect``) and relinking (``relink``).

Walks all 7 asset surfaces on a :class:`~vibewhl.assembly.Session`
(``AudioClip``, ``SampleInstrument``, ``SFZInstrument``, ``SoundFont``,
``convolution_reverb``, ``DrumKit``, ``WavetableSynth``) plus optional
traced resolver records to build self-contained portable project bundles
with ``vibewhl.assets.json`` checksum manifests and to relink moved assets.
"""

from __future__ import annotations

import json
import re
import shutil
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from vibewhl.core._asset_resolver import (
    MANIFEST_FILENAME,
    MANIFEST_VERSION,
    AssetRecord,
    compute_file_sha256,
    load_asset_manifest,
    looks_like_filesystem_path,
    resolve_asset_path,
)
from vibewhl.core.errors import AssetNotFoundError, ParameterValidationError

if TYPE_CHECKING:
    from vibewhl.assembly.session import Session

_SAFE_SEGMENT_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_filename(name: str) -> str:
    cleaned = _SAFE_SEGMENT_RE.sub("_", name).strip("._")
    return cleaned or "asset"


def _assert_contained(candidate: Path, root: Path) -> Path:
    root_resolved = root.resolve()
    cand_resolved = candidate.resolve()
    try:
        cand_resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise ParameterValidationError(
            f"Bundle target path '{candidate}' escapes output directory '{root_resolved}'",
            parameter="out_dir",
            value=str(candidate),
        ) from exc
    return cand_resolved


@dataclass(frozen=True)
class _DiscoveredAsset:
    original_path: str
    resolved_path: Path | None
    asset_type: str
    source_surface: str
    sfz_root: Path | None = None


def _collect_fx_assets(
    fx: Any,
    surface_prefix: str,
    out: list[_DiscoveredAsset],
) -> None:
    if fx is None:
        return
    stages = getattr(fx, "_stages", None)
    if not isinstance(stages, (list, tuple)):
        return
    for stage in stages:
        method_name = getattr(stage, "method_name", None)
        params = getattr(stage, "params", None)
        if method_name == "convolution_reverb" and isinstance(params, dict):
            ir_path = params.get("ir_path")
            if ir_path is not None and isinstance(ir_path, (str, Path)):
                resolved = resolve_asset_path(
                    ir_path,
                    asset_type="ir",
                    source_surface=f"{surface_prefix}.convolution_reverb",
                    must_exist=False,
                )
                out.append(
                    _DiscoveredAsset(
                        original_path=str(ir_path),
                        resolved_path=resolved,
                        asset_type="ir",
                        source_surface="convolution_reverb",
                    )
                )
        # Recurse into ParallelFX / nested chains if present
        proc = getattr(stage, "processor", None)
        if proc is not None and hasattr(proc, "chains"):
            for sub in getattr(proc, "chains", ()):
                _collect_fx_assets(sub, surface_prefix, out)


def _collect_instrument_assets(
    inst: Any,
    out: list[_DiscoveredAsset],
) -> None:
    if inst is None:
        return
    cls_name = type(inst).__name__

    # 1. SampleInstrument
    if cls_name == "SampleInstrument":
        src = getattr(inst, "source", None)
        if isinstance(src, (str, Path)) and looks_like_filesystem_path(src):
            resolved = resolve_asset_path(
                src,
                asset_type="audio",
                source_surface="SampleInstrument",
                must_exist=False,
            )
            out.append(
                _DiscoveredAsset(
                    original_path=str(src),
                    resolved_path=resolved,
                    asset_type="audio",
                    source_surface="SampleInstrument",
                )
            )
        return

    # 2. SFZInstrument (+ transitive #include & region samples)
    if cls_name == "SFZInstrument":
        orig = getattr(inst, "source_path", None) or str(getattr(inst, "sfz_path", ""))
        sfz_path = getattr(inst, "sfz_path", None)
        resolved_sfz = (
            Path(sfz_path).resolve()
            if sfz_path is not None and Path(sfz_path).is_file()
            else resolve_asset_path(
                orig, asset_type="sfz", source_surface="SFZInstrument", must_exist=False
            )
        )
        sfz_root = resolved_sfz.parent if resolved_sfz is not None else None
        out.append(
            _DiscoveredAsset(
                original_path=str(orig),
                resolved_path=resolved_sfz,
                asset_type="sfz",
                source_surface="SFZInstrument",
                sfz_root=sfz_root,
            )
        )
        # Collect region sample files
        seen_region_paths: set[Path] = set()
        for region in getattr(inst, "regions", ()) or ():
            sp = getattr(region, "sample", None)
            if sp is not None:
                p = Path(sp)
                if p not in seen_region_paths:
                    seen_region_paths.add(p)
                    out.append(
                        _DiscoveredAsset(
                            original_path=str(p),
                            resolved_path=p.resolve() if p.is_file() else None,
                            asset_type="sfz",
                            source_surface="SFZInstrument.region",
                            sfz_root=sfz_root,
                        )
                    )
        return

    # 3. SoundFont
    if cls_name == "SoundFont":
        orig = getattr(inst, "source_path", None) or str(getattr(inst, "sf2_path", ""))
        sf2_path = getattr(inst, "sf2_path", None)
        resolved_sf2 = (
            Path(sf2_path).resolve()
            if sf2_path is not None and Path(sf2_path).is_file()
            else resolve_asset_path(
                orig, asset_type="sf2", source_surface="SoundFont", must_exist=False
            )
        )
        out.append(
            _DiscoveredAsset(
                original_path=str(orig),
                resolved_path=resolved_sf2,
                asset_type="sf2",
                source_surface="SoundFont",
            )
        )
        return

    # 4. DrumKit
    if cls_name == "DrumKit":
        pad_configs = getattr(inst, "_pad_configs", {}) or {}
        for cfg in pad_configs.values():
            for layer in getattr(cfg, "layers", ()) or ():
                src = getattr(layer, "source", None)
                if isinstance(src, (str, Path)) and looks_like_filesystem_path(src):
                    resolved = resolve_asset_path(
                        src,
                        asset_type="drums",
                        source_surface="DrumKit",
                        must_exist=False,
                    )
                    out.append(
                        _DiscoveredAsset(
                            original_path=str(src),
                            resolved_path=resolved,
                            asset_type="drums",
                            source_surface="DrumKit",
                        )
                    )
                gen = getattr(layer, "generator", None)
                if gen is not None:
                    _collect_instrument_assets(gen, out)
            _collect_fx_assets(getattr(cfg, "fx", None), "DrumKit.pad", out)
        return

    # 5. WavetableSynth
    if cls_name == "WavetableSynth":
        for attr in (
            "_wavetable_source",
            "_wavetable_b_source",
            "_osc2_wavetable_source",
        ):
            src = getattr(inst, attr, None)
            if isinstance(src, (str, Path)) and looks_like_filesystem_path(src):
                resolved = resolve_asset_path(
                    src,
                    asset_type="wavetable",
                    source_surface="WavetableSynth",
                    must_exist=False,
                )
                out.append(
                    _DiscoveredAsset(
                        original_path=str(src),
                        resolved_path=resolved,
                        asset_type="wavetable",
                        source_surface="WavetableSynth",
                    )
                )
        return


def _collect_clips_assets(
    clips: Any,
    surface_prefix: str,
    out: list[_DiscoveredAsset],
) -> None:
    if not clips:
        return
    for clip in clips:
        src_path = getattr(clip, "source_path", None)
        if isinstance(src_path, (str, Path)) and src_path:
            resolved = resolve_asset_path(
                src_path,
                asset_type="audio",
                source_surface="AudioClip",
                must_exist=False,
            )
            out.append(
                _DiscoveredAsset(
                    original_path=str(src_path),
                    resolved_path=resolved,
                    asset_type="audio",
                    source_surface="AudioClip",
                )
            )
        _collect_fx_assets(getattr(clip, "fx", None), f"{surface_prefix}.clip", out)


def _collect_playlist_assets(
    playlist: Any,
    surface_prefix: str,
    out: list[_DiscoveredAsset],
) -> None:
    if playlist is None:
        return
    clips_by_track = getattr(playlist, "clips_by_track", None)
    if isinstance(clips_by_track, dict):
        for tname, clips in clips_by_track.items():
            _collect_clips_assets(clips, f"{surface_prefix}:{tname}", out)
    _collect_clips_assets(getattr(playlist, "clips", None), surface_prefix, out)


def discover_session_assets(
    session: Session,
    *,
    traced_records: Sequence[AssetRecord] | None = None,
) -> list[_DiscoveredAsset]:
    """Discover all external filesystem assets referenced across a Session's 7 surfaces."""
    discovered: list[_DiscoveredAsset] = []

    # Session-level playlist
    _collect_playlist_assets(getattr(session, "playlist", None), "session", discovered)

    # Tracks
    tracks = getattr(session, "tracks", {}) or {}
    for name, track in tracks.items():
        _collect_clips_assets(
            getattr(track, "clips", None), f"track:{name}", discovered
        )
        _collect_playlist_assets(
            getattr(track, "playlist", None), f"track:{name}", discovered
        )
        _collect_instrument_assets(getattr(track, "instrument", None), discovered)
        _collect_fx_assets(getattr(track, "fx", None), f"track:{name}", discovered)

    # Buses & Auxes
    for attr in ("buses", "auxes"):
        mapping = getattr(session, attr, {}) or {}
        for name, bus in mapping.items():
            _collect_fx_assets(getattr(bus, "fx", None), f"{attr}:{name}", discovered)

    # Master FX
    _collect_fx_assets(getattr(session, "master_fx", None), "master", discovered)

    # Traced records (captures transitive SFZ #include files and any dynamic loads)
    if traced_records:
        for rec in traced_records:
            if rec.asset_type == "sfz_default_path":
                continue
            resolved = (
                Path(rec.resolved_path).resolve()
                if rec.resolved_path and Path(rec.resolved_path).is_file()
                else None
            )
            atype = (
                "sfz"
                if rec.asset_type in ("sfz_include", "sfz_sample")
                else rec.asset_type
            )
            discovered.append(
                _DiscoveredAsset(
                    original_path=rec.original_path,
                    resolved_path=resolved,
                    asset_type=atype,
                    source_surface=rec.source_surface or "trace",
                )
            )

    # Deduplicate by (original_path, asset_type) preserving first-seen order
    seen: set[tuple[str, str]] = set()
    unique: list[_DiscoveredAsset] = []
    for item in discovered:
        key = (item.original_path, item.asset_type)
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return unique


def _unique_dest_path(target_dir: Path, filename: str, used: set[Path]) -> Path:
    safe = _safe_filename(filename)
    stem = Path(safe).stem
    suffix = Path(safe).suffix
    cand = target_dir / safe
    idx = 1
    while cand in used or cand.exists():
        cand = target_dir / f"{stem}_{idx}{suffix}"
        idx += 1
    used.add(cand)
    return cand


def collect_session_assets(
    session: Session,
    out_dir: str | Path,
    *,
    script_path: str | Path | None = None,
    include_types: Iterable[str] | None = None,
    copy_script: bool = True,
    traced_records: Sequence[AssetRecord] | None = None,
) -> dict[str, Any]:
    """Collect a Session's script and referenced assets into a portable bundle directory.

    Copies assets into ``<out_dir>/assets/<type>/`` with path-traversal guards,
    computes SHA-256 checksums, and writes ``<out_dir>/vibewhl.assets.json``.
    """
    out_root = Path(out_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    allowed_types = (
        {str(t).strip().lower() for t in include_types}
        if include_types is not None
        else None
    )

    copied_script_rel: str | None = None
    if script_path is not None and copy_script:
        sp = Path(script_path).expanduser().resolve()
        if not sp.is_file():
            raise AssetNotFoundError(
                f"Session script not found: '{script_path}'",
                path=str(script_path),
                location="collect_session_assets",
            )
        dest_script = _assert_contained(out_root / sp.name, out_root)
        if dest_script != sp:
            shutil.copy2(sp, dest_script)
        copied_script_rel = dest_script.relative_to(out_root).as_posix()

    assets = discover_session_assets(session, traced_records=traced_records)

    manifest_assets: dict[str, dict[str, Any]] = {}
    collected_entries: list[dict[str, Any]] = []
    missing_entries: list[dict[str, Any]] = []
    skipped_entries: list[dict[str, Any]] = []
    used_dests: set[Path] = set()
    copied_by_resolved: dict[Path, Path] = {}
    total_bytes = 0

    for item in assets:
        atype = _safe_filename(item.asset_type.lower())
        if allowed_types is not None and atype not in allowed_types:
            skipped_entries.append(
                {
                    "original_path": item.original_path,
                    "type": atype,
                    "surface": item.source_surface,
                    "reason": "filtered_by_type",
                }
            )
            continue

        if item.resolved_path is None or not item.resolved_path.is_file():
            missing_entries.append(
                {
                    "original_path": item.original_path,
                    "type": atype,
                    "surface": item.source_surface,
                }
            )
            continue

        src_resolved = item.resolved_path.resolve()
        if src_resolved in copied_by_resolved:
            dest_path = copied_by_resolved[src_resolved]
        else:
            type_dir = out_root / "assets" / atype
            if item.sfz_root is not None:
                try:
                    rel_to_sfz = src_resolved.relative_to(item.sfz_root.resolve())
                    bundle_subdir = type_dir / _safe_filename(item.sfz_root.name)
                    dest_path = _assert_contained(bundle_subdir / rel_to_sfz, out_root)
                except ValueError:
                    dest_path = _assert_contained(
                        _unique_dest_path(type_dir, src_resolved.name, used_dests),
                        out_root,
                    )
            else:
                dest_path = _assert_contained(
                    _unique_dest_path(type_dir, src_resolved.name, used_dests),
                    out_root,
                )
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            if dest_path != src_resolved:
                shutil.copy2(src_resolved, dest_path)
            used_dests.add(dest_path)
            copied_by_resolved[src_resolved] = dest_path
            total_bytes += dest_path.stat().st_size

        rel_target = dest_path.relative_to(out_root).as_posix()
        sha256 = compute_file_sha256(dest_path)
        entry = {
            "path": rel_target,
            "type": atype,
            "sha256": sha256,
            "surface": item.source_surface,
        }
        manifest_assets[item.original_path] = entry
        collected_entries.append(
            {
                "original_path": item.original_path,
                **entry,
            }
        )

    manifest_data: dict[str, Any] = {
        "version": MANIFEST_VERSION,
        "script": copied_script_rel,
        "assets": manifest_assets,
    }
    manifest_file = out_root / MANIFEST_FILENAME
    manifest_file.write_text(
        json.dumps(manifest_data, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    return {
        "out_dir": str(out_root),
        "manifest_path": str(manifest_file),
        "script": copied_script_rel,
        "collected": collected_entries,
        "missing": missing_entries,
        "skipped": skipped_entries,
        "total_bytes": total_bytes,
    }


def _index_search_dirs(
    search_dirs: Sequence[Path],
) -> dict[str, list[Path]]:
    by_name: dict[str, list[Path]] = {}
    for root in search_dirs:
        if not root.is_dir():
            continue
        for p in root.rglob("*"):
            if p.is_file():
                by_name.setdefault(p.name.lower(), []).append(p.resolve())
    return by_name


def relink_session_assets(
    target: Session | str | Path,
    search_dirs: Sequence[str | Path],
    *,
    dry_run: bool = False,
    manifest_path: str | Path | None = None,
) -> dict[str, Any]:
    """Relink missing assets in a ``vibewhl.assets.json`` manifest or Session.

    Recursively scans ``search_dirs`` and matches missing entries by SHA-256
    checksum first, falling back to exact filename match. Updates the manifest
    in-place unless ``dry_run=True``.
    """
    resolved_dirs = [Path(d).expanduser().resolve() for d in search_dirs]
    if not resolved_dirs:
        raise ParameterValidationError(
            "relink_session_assets requires at least one search directory.",
            parameter="search_dirs",
        )

    mp: Path | None = None
    manifest_data: dict[str, Any] = {"version": MANIFEST_VERSION, "assets": {}}
    base_dir = Path.cwd().resolve()

    if isinstance(target, (str, Path)):
        tpath = Path(target).expanduser().resolve()
        if tpath.is_dir():
            mp = tpath / MANIFEST_FILENAME
        else:
            mp = tpath
        manifest_data = load_asset_manifest(mp)
        base_dir = mp.parent
    else:
        # Target is a Session instance
        if manifest_path is not None:
            mp = Path(manifest_path).expanduser().resolve()
            base_dir = mp.parent
            if mp.is_file():
                manifest_data = load_asset_manifest(mp)
        raw_assets = manifest_data.setdefault("assets", {})
        for item in discover_session_assets(target):
            if item.original_path not in raw_assets:
                raw_assets[item.original_path] = {
                    "path": (
                        str(item.resolved_path)
                        if item.resolved_path is not None
                        else item.original_path
                    ),
                    "type": item.asset_type,
                    "sha256": (
                        compute_file_sha256(item.resolved_path)
                        if item.resolved_path is not None
                        and item.resolved_path.is_file()
                        else None
                    ),
                    "surface": item.source_surface,
                }

    raw_assets_map = manifest_data.get("assets")
    if not isinstance(raw_assets_map, dict):
        raw_assets_map = {}
        manifest_data["assets"] = raw_assets_map

    by_name = _index_search_dirs(resolved_dirs)
    hash_cache: dict[Path, str] = {}

    def _get_hash(p: Path) -> str:
        h = hash_cache.get(p)
        if h is None:
            h = compute_file_sha256(p)
            hash_cache[p] = h
        return h

    already_ok: list[dict[str, Any]] = []
    relinked: list[dict[str, Any]] = []
    still_missing: list[dict[str, Any]] = []

    for orig_key, raw_entry in list(raw_assets_map.items()):
        if isinstance(raw_entry, str):
            entry: dict[str, Any] = {"path": raw_entry}
        elif isinstance(raw_entry, dict):
            entry = dict(raw_entry)
        else:
            continue

        cur_target = str(entry.get("path") or orig_key)
        cur_path = Path(cur_target).expanduser()
        if not cur_path.is_absolute():
            cur_path = (base_dir / cur_path).resolve()

        if cur_path.is_file():
            already_ok.append(
                {
                    "original_path": orig_key,
                    "path": cur_target,
                    "resolved_path": str(cur_path),
                }
            )
            continue

        expected_sha = entry.get("sha256")
        matched_path: Path | None = None
        match_method: str | None = None

        # 1. Match by SHA-256 across all indexed files (checking same-name candidates first)
        basename = Path(orig_key).name.lower()
        name_candidates = by_name.get(basename, [])
        if expected_sha:
            for cand in name_candidates:
                if _get_hash(cand) == expected_sha:
                    matched_path = cand
                    match_method = "sha256"
                    break
            if matched_path is None:
                for candidates in by_name.values():
                    for cand in candidates:
                        if _get_hash(cand) == expected_sha:
                            matched_path = cand
                            match_method = "sha256"
                            break
                    if matched_path is not None:
                        break

        # 2. Fall back to filename match
        if matched_path is None and name_candidates:
            matched_path = name_candidates[0]
            match_method = "filename"

        if matched_path is not None:
            try:
                new_target = matched_path.relative_to(base_dir).as_posix()
            except ValueError:
                new_target = str(matched_path)
            entry["path"] = new_target
            entry["sha256"] = _get_hash(matched_path)
            raw_assets_map[orig_key] = entry
            relinked.append(
                {
                    "original_path": orig_key,
                    "previous_path": cur_target,
                    "new_path": new_target,
                    "resolved_path": str(matched_path),
                    "match_method": match_method,
                }
            )
        else:
            still_missing.append(
                {
                    "original_path": orig_key,
                    "previous_path": cur_target,
                    "expected_sha256": expected_sha,
                }
            )

    if not dry_run and mp is not None:
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(
            json.dumps(manifest_data, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    return {
        "manifest_path": str(mp) if mp is not None else None,
        "dry_run": bool(dry_run),
        "search_dirs": [str(d) for d in resolved_dirs],
        "already_ok": already_ok,
        "relinked": relinked,
        "still_missing": still_missing,
    }


__all__ = [
    "collect_session_assets",
    "discover_session_assets",
    "relink_session_assets",
]
