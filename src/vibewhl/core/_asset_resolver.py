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
from typing import Any, Literal, Protocol, runtime_checkable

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
class AssetReference:
    """One external filesystem asset reference yielded by :class:`AssetProviderProtocol`."""

    original_path: str
    asset_type: str = "audio"
    source_surface: str = ""
    resolved_path: Path | None = None
    sfz_root: Path | None = None


@runtime_checkable
class AssetProviderProtocol(Protocol):
    """Opt-in protocol for instruments, FX containers, and take lanes that reference external assets."""

    def iter_assets(self) -> Iterator[AssetReference]: ...


def iter_fx_assets(fx: Any, *, surface_prefix: str = "fx") -> Iterator[AssetReference]:
    """Yield external assets referenced by an FXChain, AudioEffectRack, or nested ParallelFX."""
    if fx is None:
        return
    if isinstance(fx, AssetProviderProtocol):
        yield from fx.iter_assets()
        return
    stages = getattr(fx, "_stages", None)
    if not isinstance(stages, (list, tuple)):
        return
    for stage in stages:
        method_name = getattr(stage, "method_name", None)
        params = getattr(stage, "params", None)
        if method_name in ("convolution_reverb", "cabinet_ir") and isinstance(
            params, dict
        ):
            ir_path = params.get("ir_path")
            if ir_path is not None and isinstance(ir_path, (str, Path)):
                resolved = resolve_asset_path(
                    ir_path,
                    asset_type="ir",
                    source_surface=f"{surface_prefix}.{method_name}",
                    must_exist=False,
                )
                yield AssetReference(
                    original_path=str(ir_path),
                    asset_type="ir",
                    source_surface=method_name,
                    resolved_path=resolved,
                )
        proc = getattr(stage, "processor", None)
        if proc is not None:
            if isinstance(proc, AssetProviderProtocol):
                yield from proc.iter_assets()
            elif hasattr(proc, "chains"):
                for sub in getattr(proc, "chains", ()):
                    yield from iter_fx_assets(sub, surface_prefix=surface_prefix)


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
    allow_external_paths: bool = False
    allowed_roots: tuple[Path, ...] = ()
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


def _is_within_root(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _validate_manifest_target(
    target_str: str,
    base_dir: Path,
    *,
    allow_external_paths: bool = False,
    allowed_roots: tuple[Path, ...] = (),
) -> Path:
    """Resolve a manifest target path, confining it to ``base_dir`` / ``allowed_roots`` by default."""
    raw = Path(target_str).expanduser()
    base_resolved = base_dir.resolve()
    resolved = raw.resolve() if raw.is_absolute() else (base_resolved / raw).resolve()
    if allow_external_paths:
        return resolved
    roots = (base_resolved, *(r.resolve() for r in allowed_roots))
    if any(_is_within_root(resolved, root) for root in roots):
        return resolved
    raise ParameterValidationError(
        f"Asset manifest target '{target_str}' escapes manifest root '{base_resolved}'",
        parameter="manifest_target",
        value=target_str,
    )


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
            cand = _validate_manifest_target(
                mapped,
                base_dir,
                allow_external_paths=state.allow_external_paths,
                allowed_roots=state.allowed_roots,
            )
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
        direct_allowed = True
        if (
            not p.is_absolute()
            and state is not None
            and state.base_dir is not None
            and not state.allow_external_paths
        ):
            roots = (
                state.base_dir.resolve(),
                *(r.resolve() for r in state.allowed_roots),
            )
            direct_allowed = any(_is_within_root(resolved, root) for root in roots)
        if direct_allowed:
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
        base_resolved = state.base_dir.resolve()
        cand = (base_resolved / p).expanduser()
        if cand.is_file():
            resolved = cand.resolve()
            if state.allow_external_paths or _is_within_root(resolved, base_resolved):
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

    allow_external = bool(state is not None and state.allow_external_paths)
    basename = p.name
    for d in search_dirs:
        if not d.is_dir():
            continue
        d_resolved = d.resolve()
        if not p.is_absolute():
            rel_cand = (d_resolved / p).expanduser()
            if rel_cand.is_file():
                resolved = rel_cand.resolve()
                if allow_external or _is_within_root(resolved, d_resolved):
                    record_asset_trace(
                        raw_str,
                        resolved,
                        asset_type=asset_type,
                        status="remapped",
                        source_surface=source_surface,
                    )
                    return resolved
        if basename:
            base_cand = d_resolved / basename
            if base_cand.is_file():
                resolved = base_cand.resolve()
                if allow_external or _is_within_root(resolved, d_resolved):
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
    allow_external_paths: bool = False,
    allowed_roots: Sequence[str | Path] | None = None,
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
    resolved_allowed = tuple(
        Path(r).expanduser().resolve() for r in (allowed_roots or ())
    )
    state = AssetResolverState(
        manifest_path=resolved_manifest,
        base_dir=resolved_base,
        mappings=merged_mappings,
        search_dirs=resolved_search,
        trace=bool(trace),
        audit=bool(audit),
        allow_external_paths=bool(allow_external_paths),
        allowed_roots=resolved_allowed,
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
