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
    AssetProviderProtocol,
    AssetRecord,
    AssetReference,
    compute_file_sha256,
    iter_fx_assets,
    load_asset_manifest,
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


def _append_asset_ref(ref: Any, out: list[_DiscoveredAsset]) -> None:
    if isinstance(ref, AssetReference):
        out.append(
            _DiscoveredAsset(
                original_path=ref.original_path,
                resolved_path=ref.resolved_path,
                asset_type=ref.asset_type,
                source_surface=ref.source_surface,
                sfz_root=ref.sfz_root,
            )
        )
    elif isinstance(ref, tuple) and len(ref) >= 3:
        orig_path, asset_type, source_surface = ref[0], ref[1], ref[2]
        resolved = resolve_asset_path(
            orig_path,
            asset_type=str(asset_type),
            source_surface=str(source_surface),
            must_exist=False,
        )
        out.append(
            _DiscoveredAsset(
                original_path=str(orig_path),
                resolved_path=resolved,
                asset_type=str(asset_type),
                source_surface=str(source_surface),
            )
        )


def _collect_provider_assets(obj: Any, out: list[_DiscoveredAsset]) -> None:
    if obj is None or not isinstance(obj, AssetProviderProtocol):
        return
    for ref in obj.iter_assets():
        _append_asset_ref(ref, out)


def _collect_fx_assets(
    fx: Any,
    surface_prefix: str,
    out: list[_DiscoveredAsset],
) -> None:
    if fx is None:
        return
    for ref in iter_fx_assets(fx, surface_prefix=surface_prefix):
        _append_asset_ref(ref, out)


def _collect_instrument_assets(
    inst: Any,
    out: list[_DiscoveredAsset],
) -> None:
    if inst is None:
        return
    _collect_provider_assets(inst, out)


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
    take_lanes = getattr(playlist, "take_lanes", None)
    if isinstance(take_lanes, dict):
        for lane in take_lanes.values():
            _collect_provider_assets(lane, out)
    elif isinstance(take_lanes, (list, tuple)):
        for lane in take_lanes:
            _collect_provider_assets(lane, out)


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

    # Master FX & Post-Master FX
    _collect_fx_assets(getattr(session, "master_fx", None), "master", discovered)
    _collect_fx_assets(
        getattr(session, "post_master_fx", None), "post_master", discovered
    )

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


VALID_ASSET_TYPES: frozenset[str] = frozenset(
    {"audio", "ir", "sfz", "sf2", "wavetable", "midi"}
)


def collect_session_assets(
    session: Session,
    out_dir: str | Path,
    *,
    script_path: str | Path | None = None,
    include_types: Iterable[str] | None = None,
    copy_script: bool = True,
    traced_records: Sequence[AssetRecord] | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Collect a Session's script and referenced assets into a portable bundle directory.

    Copies assets into ``<out_dir>/assets/<type>/`` with path-traversal guards,
    computes SHA-256 checksums, and writes ``<out_dir>/vibewhl.assets.json``.
    When ``dry_run=True``, discovers and reports planned copies without writing files.
    """
    out_root = Path(out_dir).expanduser().resolve()
    allowed_types: set[str] | None = None
    if include_types is not None:
        allowed_types = {
            str(t).strip().lower() for t in include_types if str(t).strip()
        }
        invalid_types = sorted(allowed_types - VALID_ASSET_TYPES)
        if invalid_types:
            raise ParameterValidationError(
                f"Unsupported asset type filter(s): {', '.join(invalid_types)}. "
                f"Valid types: {', '.join(sorted(VALID_ASSET_TYPES))}.",
                parameter="include_types",
                value=invalid_types,
                hint="Choose from: audio, ir, sfz, sf2, wavetable, midi.",
            )
    if not dry_run:
        out_root.mkdir(parents=True, exist_ok=True)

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
        if not dry_run and dest_script != sp:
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
            if not dry_run:
                dest_path.parent.mkdir(parents=True, exist_ok=True)
                if dest_path != src_resolved:
                    shutil.copy2(src_resolved, dest_path)
            used_dests.add(dest_path)
            copied_by_resolved[src_resolved] = dest_path
            total_bytes += (
                dest_path.stat().st_size if not dry_run else src_resolved.stat().st_size
            )

        rel_target = dest_path.relative_to(out_root).as_posix()
        sha256 = compute_file_sha256(src_resolved if dry_run else dest_path)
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
    if not dry_run:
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
        "dry_run": dry_run,
    }


def _index_search_dirs(
    search_dirs: Sequence[Path],
) -> dict[str, list[Path]]:
    by_name: dict[str, list[Path]] = {}
    for root in search_dirs:
        if not root.is_dir():
            continue
        root_resolved = root.resolve()
        candidates: list[tuple[str, Path]] = []
        for p in root_resolved.rglob("*"):
            try:
                resolved_p = p.resolve()
                if not resolved_p.is_relative_to(root_resolved):
                    continue
                if not resolved_p.is_file():
                    continue
            except OSError:
                continue
            try:
                rel_key = p.relative_to(root_resolved).as_posix()
            except ValueError:
                rel_key = p.as_posix()
            candidates.append((rel_key, resolved_p))
        candidates.sort(key=lambda item: item[0])
        for _rel_key, resolved_p in candidates:
            by_name.setdefault(resolved_p.name.lower(), []).append(resolved_p)
    return by_name


def relink_session_assets(
    target: Session | str | Path,
    search_dirs: Sequence[str | Path],
    *,
    dry_run: bool = False,
    manifest_path: str | Path | None = None,
    allow_external_paths: bool = False,
) -> dict[str, Any]:
    """Relink missing assets in a ``vibewhl.assets.json`` manifest or Session.

    Recursively scans ``search_dirs`` in deterministic sorted relative-path order
    and matches missing entries by SHA-256 checksum first, falling back to exact
    filename match. When a matched asset resides outside the bundle root and
    ``allow_external_paths=False`` (default), the matched file is copied into
    ``<bundle>/assets/relinked/`` so the manifest stays strictly root-contained.
    Updates the manifest in-place unless ``dry_run=True``.
    """
    resolved_dirs = [Path(d).expanduser().resolve() for d in search_dirs]
    if not resolved_dirs:
        raise ParameterValidationError(
            "relink_session_assets requires at least one search directory.",
            parameter="search_dirs",
        )
    for raw_d, resolved_d in zip(search_dirs, resolved_dirs, strict=True):
        if not resolved_d.exists():
            raise AssetNotFoundError(
                f"Relink search directory does not exist: '{raw_d}'.",
                path=str(raw_d),
                location="relink_session_assets",
                hint="Pass an existing directory path via --search-dir.",
            )
        if not resolved_d.is_dir():
            raise ParameterValidationError(
                f"Relink search path is not a directory: '{raw_d}'.",
                parameter="search_dirs",
                value=str(raw_d),
                hint="Pass a directory path rather than a file path via --search-dir.",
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
    all_sorted_candidates = sorted(
        (cand for candidates in by_name.values() for cand in candidates),
        key=lambda p: p.as_posix(),
    )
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
                for cand in all_sorted_candidates:
                    if _get_hash(cand) == expected_sha:
                        matched_path = cand
                        match_method = "sha256"
                        break

        # 2. Fall back to filename match
        if matched_path is None and name_candidates:
            matched_path = name_candidates[0]
            match_method = "filename"

        if matched_path is not None:
            if not any(matched_path.is_relative_to(d) for d in resolved_dirs):
                still_missing.append(
                    {
                        "original_path": orig_key,
                        "previous_path": cur_target,
                        "expected_sha256": expected_sha,
                    }
                )
                continue
            matched_hash = _get_hash(matched_path)
            resolved_target_path = matched_path
            try:
                new_target = matched_path.relative_to(base_dir).as_posix()
            except ValueError:
                if allow_external_paths or mp is None:
                    new_target = str(matched_path)
                else:
                    relinked_dir = base_dir / "assets" / "relinked"
                    dest_name = f"{matched_hash[:12]}_{matched_path.name}"
                    dest_file = relinked_dir / dest_name
                    _assert_contained(dest_file, base_dir)
                    if not dry_run:
                        relinked_dir.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(matched_path, dest_file)
                    new_target = dest_file.relative_to(base_dir).as_posix()
                    resolved_target_path = dest_file
            entry["path"] = new_target
            entry["sha256"] = matched_hash
            raw_assets_map[orig_key] = entry
            relinked.append(
                {
                    "original_path": orig_key,
                    "previous_path": cur_target,
                    "new_path": new_target,
                    "resolved_path": str(resolved_target_path),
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
