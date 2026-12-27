"""Shared thread-safe catalog snapshot cache, deep-clone, and query-matching helpers.

Lives in ``vibewhl.assembly._catalog_cache`` so ``assembly/catalog.py`` and
``assembly/registry.py`` share one canonical implementation of snapshot cloning,
JSON fast-path serialization, tokenized entry matching, and RLock-guarded
snapshot caching.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from typing import Any

from vibewhl.core.catalog import matches_tokenized_query

__all__ = [
    "_CatalogSnapshotCache",
    "clone_catalog_value",
    "matches_catalog_entry",
    "try_serialize_catalog_json",
]


def clone_catalog_value(val: Any) -> Any:
    """Recursively clone JSON-like dict/list structures without ``copy.deepcopy`` overhead."""
    if isinstance(val, dict):
        return {k: clone_catalog_value(v) for k, v in val.items()}
    if isinstance(val, list):
        return [clone_catalog_value(v) for v in val]
    return val


def try_serialize_catalog_json(snapshot: dict[str, dict[str, Any]]) -> str | None:
    """Serialize ``snapshot`` to a JSON string if round-tripping preserves exact equality."""
    try:
        raw = json.dumps(snapshot, allow_nan=False)
        if json.loads(raw) == snapshot:
            return raw
    except (TypeError, ValueError):
        pass
    return None


def matches_catalog_entry(entry: dict[str, Any], query: str) -> bool:
    """Return True if a catalog entry matches a whitespace-tokenized search query."""
    preset_tag_tokens = [
        str(t) for tags in (entry.get("preset_tags") or {}).values() for t in tags
    ]
    hay = " ".join(
        [
            str(entry.get("name", "")),
            str(entry.get("namespace", "")),
            " ".join(str(a) for a in entry.get("aliases", [])),
            " ".join(str(t) for t in entry.get("tags", [])),
            " ".join(preset_tag_tokens),
            " ".join(str(p) for p in entry.get("presets", [])),
            " ".join(str(p) for p in entry.get("qualified_presets", [])),
            str(entry.get("category", "")),
            str(entry.get("description", "")),
        ]
    )
    return matches_tokenized_query(hay, query)


class _CatalogSnapshotCache:
    """Thread-safe keyed catalog snapshot cache with JSON fast-path cloning."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._entries: dict[Any, tuple[dict[str, dict[str, Any]], str | None]] = {}

    def get_or_build(
        self,
        key: Any,
        builder: Callable[[], dict[str, dict[str, Any]]],
    ) -> tuple[dict[str, dict[str, Any]], str | None]:
        """Return ``(snapshot, cached_json)`` for ``key``, building on cache miss."""
        with self._lock:
            cached = self._entries.get(key)
            if cached is None:
                snapshot = builder()
                cached = (snapshot, try_serialize_catalog_json(snapshot))
                self._entries[key] = cached
            return cached

    def clone_snapshot(
        self,
        snapshot: dict[str, dict[str, Any]],
        cached_json: str | None,
        query: str | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Return an isolated copy of ``snapshot``, optionally filtered by ``query``."""
        if query:
            return {
                k: clone_catalog_value(v)
                for k, v in snapshot.items()
                if matches_catalog_entry(v, query)
            }
        if cached_json is not None:
            return json.loads(cached_json)  # type: ignore[no-any-return]
        return {k: clone_catalog_value(v) for k, v in snapshot.items()}

    def get_cloned(
        self,
        key: Any,
        builder: Callable[[], dict[str, dict[str, Any]]],
        query: str | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Look up or build ``key`` and return an isolated (optionally filtered) copy."""
        snapshot, cached_json = self.get_or_build(key, builder)
        return self.clone_snapshot(snapshot, cached_json, query)

    def clear(self) -> None:
        """Remove all cached snapshots."""
        with self._lock:
            self._entries.clear()
