"""Contextvars-scoped runtime asset path resolver, tracer, and non-fatal auditor.

Supports three operational modes via :func:`asset_resolver_context`:
1. Normal remap/search mode: resolves filesystem paths through an optional
   ``vibewhl.assets.json`` manifest, base directory, explicit ``search_dirs``,
   and the ``VIBEWHL_ASSET_DIRS`` environment variable.
2. Trace mode (``trace=True``): records every resolved/attempted asset path
   (including transitive SFZ ``#include``, ``default_path``, and region samples).
3. Non-fatal batch audit mode (``audit=True``): records missing assets instead
   of raising immediately so callers can report all missing dependencies in one pass.
"""

from __future__ import annotations

import contextvars
import hashlib
import json
import os
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from vibewhl.core.errors import AssetNotFoundError, ParameterValidationError

MANIFEST_FILENAME = "vibewhl.assets.json"
MANIFEST_VERSION = 1
ASSET_DIRS_ENV_VAR = "VIBEWHL_ASSET_DIRS"

_FILESYSTEM_ASSET_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".wav",
        ".wave",
        ".flac",
        ".ogg",
        ".oga",
        ".mp3",
        ".aif",
        ".aiff",
        ".aifc",
        ".m4a",
        ".aac",
        ".opus",
        ".caf",
        ".sfz",
        ".sf2",
        ".sf3",
        ".wt",
        ".ds",
        ".ir",
    }
)


@dataclass(frozen=True)
class AssetRecord:
    """One traced or audited asset resolution event."""

    original_path: str
    resolved_path: str | None
    asset_type: str = "audio"
    status: Literal["ok", "remapped", "missing"] = "ok"
    source_surface: str = ""
    sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "original_path": self.original_path,
            "resolved_path": self.resolved_path,
            "asset_type": self.asset_type,
            "status": self.status,
            "source_surface": self.source_surface,
            "sha256": self.sha256,
        }


@dataclass
class AssetResolverState:
    """Active contextvars state for runtime asset resolution."""

    manifest_path: Path | None = None
    base_dir: Path | None = None
    mappings: dict[str, str] = field(default_factory=dict)
    search_dirs: tuple[Path, ...] = ()
    trace: bool = False
    audit: bool = False
    records: list[AssetRecord] = field(default_factory=list)

    def missing_records(self) -> list[AssetRecord]:
        """Return all recorded missing asset entries."""
        return [r for r in self.records if r.status == "missing"]


_CURRENT_RESOLVER: contextvars.ContextVar[AssetResolverState | None] = (
    contextvars.ContextVar("vibewhl_asset_resolver", default=None)
)


def compute_file_sha256(path: str | Path) -> str:
    """Compute hex SHA-256 checksum for an existing file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def looks_like_filesystem_path(value: str | Path) -> bool:
    """Return True when *value* looks like a filesystem path rather than a bare library key."""
    if isinstance(value, Path):
        return True
    s = str(value).strip()
    if not s:
        return False
    if s.startswith((".", "~", "/", "\\")):
        return True
    if len(s) >= 2 and s[1] == ":" and s[0].isalpha():
        return True
    if "/" in s or "\\" in s:
        return True
    suffix = Path(s).suffix.lower()
    return suffix in _FILESYSTEM_ASSET_EXTENSIONS


def _env_search_dirs() -> tuple[Path, ...]:
    raw = os.environ.get(ASSET_DIRS_ENV_VAR, "").strip()
    if not raw:
        return ()
    dirs: list[Path] = []
    for part in raw.split(os.pathsep):
        cleaned = part.strip()
        if cleaned:
            dirs.append(Path(cleaned).expanduser())
    return tuple(dirs)


def _validate_manifest_target(target_str: str, base_dir: Path) -> Path:
    """Resolve a manifest target path, blocking relative traversal outside ``base_dir``."""
    raw = Path(target_str).expanduser()
    if raw.is_absolute():
        return raw.resolve()
    base_resolved = base_dir.resolve()
    resolved = (base_resolved / raw).resolve()
    try:
        resolved.relative_to(base_resolved)
    except ValueError as exc:
        raise ParameterValidationError(
            f"Asset manifest target '{target_str}' escapes manifest root '{base_resolved}'",
            parameter="manifest_target",
            value=target_str,
        ) from exc
    return resolved


def load_asset_manifest(manifest_path: str | Path) -> dict[str, Any]:
    """Load and parse a ``vibewhl.assets.json`` manifest file."""
    mp = Path(manifest_path).expanduser().resolve()
    if not mp.is_file():
        raise AssetNotFoundError(
            f"Asset manifest not found: {mp}",
            path=str(mp),
        )
    try:
        data = json.loads(mp.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ParameterValidationError(
            f"Failed to parse asset manifest '{mp}': {exc}",
            parameter="manifest_path",
            value=str(mp),
        ) from exc
    if not isinstance(data, dict):
        raise ParameterValidationError(
            f"Asset manifest '{mp}' must be a JSON object.",
            parameter="manifest_path",
            value=str(mp),
        )
    return data


def _extract_manifest_mappings(data: Mapping[str, Any]) -> dict[str, str]:
    """Extract ``original_path -> target_path`` mapping from manifest JSON."""
    raw_assets = data.get("assets", data)
    if not isinstance(raw_assets, Mapping):
        return {}
    mappings: dict[str, str] = {}
    for orig, entry in raw_assets.items():
        orig_key = str(orig)
        if isinstance(entry, str):
            mappings[orig_key] = entry
        elif isinstance(entry, Mapping):
            target = entry.get("path") or entry.get("target") or entry.get("local_path")
            if isinstance(target, str) and target.strip():
                mappings[orig_key] = target.strip()
    return mappings


def get_active_asset_resolver() -> AssetResolverState | None:
    """Return the active contextvars :class:`AssetResolverState`, or ``None``."""
    return _CURRENT_RESOLVER.get()


def is_asset_audit_mode() -> bool:
    """Return True when the active resolver is in non-fatal batch audit mode."""
    state = _CURRENT_RESOLVER.get()
    return bool(state is not None and state.audit)


def record_asset_trace(
    original_path: str | Path,
    resolved_path: str | Path | None,
    *,
    asset_type: str = "audio",
    status: Literal["ok", "remapped", "missing"] = "ok",
    source_surface: str = "",
) -> None:
    """Record an asset trace/audit event if an active resolver is tracing or auditing."""
    state = _CURRENT_RESOLVER.get()
    if state is None or not (state.trace or state.audit):
        return
    orig_str = str(original_path)
    res_str = str(resolved_path) if resolved_path is not None else None
    state.records.append(
        AssetRecord(
            original_path=orig_str,
            resolved_path=res_str,
            asset_type=asset_type,
            status=status,
            source_surface=source_surface,
        )
    )


def _lookup_manifest_mapping(
    raw_path: str | Path, state: AssetResolverState
) -> Path | None:
    if not state.mappings:
        return None
    raw_str = str(raw_path)
    candidates = [raw_str]
    posix_str = Path(raw_str).as_posix()
    if posix_str not in candidates:
        candidates.append(posix_str)
    try:
        expanded = str(Path(raw_str).expanduser())
        if expanded not in candidates:
            candidates.append(expanded)
    except RuntimeError:
        pass
    base_dir = (
        state.base_dir
        if state.base_dir is not None
        else (
            state.manifest_path.parent
            if state.manifest_path is not None
            else Path.cwd()
        )
    )
    for key in candidates:
        mapped = state.mappings.get(key)
        if mapped is not None:
            cand = _validate_manifest_target(mapped, base_dir)
            if cand.is_file():
                return cand
    return None


def resolve_asset_path(
    raw_path: str | Path,
    *,
    asset_type: str = "audio",
    source_surface: str = "",
    must_exist: bool = True,
) -> Path | None:
    """Resolve a filesystem asset path through the active contextvars resolver and env dirs.

    Resolution order:
    1. Manifest mapping from ``vibewhl.assets.json`` (if active)
    2. Direct filesystem path
    3. Relative to active resolver ``base_dir`` (e.g. script or manifest directory)
    4. Active ``search_dirs`` and ``VIBEWHL_ASSET_DIRS`` environment variable
       (matching relative subpath first, then basename)

    In ``audit=True`` mode, missing assets are recorded and ``None`` is returned
    instead of raising :class:`AssetNotFoundError`.
    """
    state = _CURRENT_RESOLVER.get()
    raw_str = str(raw_path)
    p = Path(raw_path).expanduser()

    # 1. Manifest mapping takes precedence when present (portable bundle remap)
    if state is not None:
        mapped = _lookup_manifest_mapping(raw_path, state)
        if mapped is not None:
            record_asset_trace(
                raw_str,
                mapped,
                asset_type=asset_type,
                status="remapped",
                source_surface=source_surface,
            )
            return mapped

    # 2. Direct filesystem path
    if p.is_file():
        resolved = p.resolve()
        record_asset_trace(
            raw_str,
            resolved,
            asset_type=asset_type,
            status="ok",
            source_surface=source_surface,
        )
        return resolved

    # 3. Relative to base_dir
    if state is not None and state.base_dir is not None and not p.is_absolute():
        cand = (state.base_dir / p).expanduser()
        if cand.is_file():
            resolved = cand.resolve()
            record_asset_trace(
                raw_str,
                resolved,
                asset_type=asset_type,
                status="remapped",
                source_surface=source_surface,
            )
            return resolved

    # 4. Search dirs (context + VIBEWHL_ASSET_DIRS)
    search_dirs: list[Path] = []
    if state is not None:
        search_dirs.extend(state.search_dirs)
    search_dirs.extend(_env_search_dirs())

    basename = p.name
    for d in search_dirs:
        if not d.is_dir():
            continue
        if not p.is_absolute():
            rel_cand = (d / p).expanduser()
            if rel_cand.is_file():
                resolved = rel_cand.resolve()
                record_asset_trace(
                    raw_str,
                    resolved,
                    asset_type=asset_type,
                    status="remapped",
                    source_surface=source_surface,
                )
                return resolved
        if basename:
            base_cand = d / basename
            if base_cand.is_file():
                resolved = base_cand.resolve()
                record_asset_trace(
                    raw_str,
                    resolved,
                    asset_type=asset_type,
                    status="remapped",
                    source_surface=source_surface,
                )
                return resolved

    # 5. Missing
    record_asset_trace(
        raw_str,
        None,
        asset_type=asset_type,
        status="missing",
        source_surface=source_surface,
    )
    if state is not None and state.audit:
        return None
    if must_exist:
        missing_msg = (
            f"Impulse response file not found: '{raw_str}'"
            if asset_type == "ir"
            else f"{asset_type.capitalize()} asset file not found: '{raw_str}'"
        )
        raise AssetNotFoundError(
            missing_msg,
            path=raw_str,
            hint=(
                "Check the file path, set VIBEWHL_ASSET_DIRS, or run "
                "`vibewhl relink` to locate moved assets."
            ),
            location=source_surface or None,
        )
    return None


@contextmanager
def asset_resolver_context(
    *,
    manifest_path: str | Path | None = None,
    base_dir: str | Path | None = None,
    mappings: Mapping[str, str] | None = None,
    search_dirs: Sequence[str | Path] | None = None,
    trace: bool = False,
    audit: bool = False,
) -> Iterator[AssetResolverState]:
    """Activate a scoped runtime asset resolver context via ``contextvars``."""
    resolved_manifest: Path | None = None
    merged_mappings: dict[str, str] = {}
    resolved_base: Path | None = (
        Path(base_dir).expanduser().resolve() if base_dir is not None else None
    )

    if manifest_path is not None:
        mp = Path(manifest_path).expanduser().resolve()
        if mp.is_file():
            resolved_manifest = mp
            data = load_asset_manifest(mp)
            merged_mappings.update(_extract_manifest_mappings(data))
            if resolved_base is None:
                resolved_base = mp.parent
    if mappings:
        for k, v in mappings.items():
            merged_mappings[str(k)] = str(v)

    resolved_search = tuple(Path(d).expanduser().resolve() for d in (search_dirs or ()))
    state = AssetResolverState(
        manifest_path=resolved_manifest,
        base_dir=resolved_base,
        mappings=merged_mappings,
        search_dirs=resolved_search,
        trace=bool(trace),
        audit=bool(audit),
    )
    token = _CURRENT_RESOLVER.set(state)
    try:
        yield state
    finally:
        _CURRENT_RESOLVER.reset(token)


__all__ = [
    "ASSET_DIRS_ENV_VAR",
    "MANIFEST_FILENAME",
    "MANIFEST_VERSION",
    "AssetRecord",
    "AssetResolverState",
    "asset_resolver_context",
    "compute_file_sha256",
    "get_active_asset_resolver",
    "is_asset_audit_mode",
    "load_asset_manifest",
    "looks_like_filesystem_path",
    "record_asset_trace",
    "resolve_asset_path",
]
