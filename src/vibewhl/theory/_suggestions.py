"""Shared fuzzy-matching and error-formatting helpers for lookup diagnostics."""

from __future__ import annotations

import difflib
from collections.abc import Iterable


def close_matches(
    name: str,
    candidates: Iterable[str],
    *,
    n: int = 3,
    cutoff: float = 0.5,
    case_insensitive: bool = True,
) -> list[str]:
    """Return up to ``n`` close matches for ``name`` from ``candidates``."""
    pool = sorted(set(candidates))
    if not name or not pool or n <= 0:
        return []

    matches = difflib.get_close_matches(name, pool, n=n, cutoff=cutoff)
    if not case_insensitive or len(matches) >= n:
        return matches

    lower_to_canon: dict[str, list[str]] = {}
    for item in pool:
        lower_to_canon.setdefault(item.lower(), []).append(item)

    seen = set(matches)
    ci_hits = difflib.get_close_matches(
        name.lower(), list(lower_to_canon), n=n, cutoff=cutoff
    )
    for hit in ci_hits:
        for canon in lower_to_canon[hit]:
            if canon not in seen:
                matches.append(canon)
                seen.add(canon)
                if len(matches) >= n:
                    return matches
    return matches


def format_unknown_name_error(
    kind: str,
    name: str,
    candidates: Iterable[str],
    *,
    prefix: str | None = None,
    max_suggestions: int = 3,
    max_available: int = 12,
    cutoff: float = 0.5,
    case_insensitive: bool = True,
    available_label: str = "Available",
    empty_hint: str | None = None,
    extra_hint: str | None = None,
) -> str:
    """Format an actionable unknown-name error with fuzzy suggestions and capped options."""
    pool = sorted(set(candidates))
    base = prefix if prefix is not None else f"Unknown {kind} '{name}'."
    parts: list[str] = [base]

    suggestions = close_matches(
        name,
        pool,
        n=max_suggestions,
        cutoff=cutoff,
        case_insensitive=case_insensitive,
    )
    if suggestions:
        formatted = ", ".join(repr(s) for s in suggestions)
        parts.append(f"Did you mean: {formatted}?")

    if pool and max_available > 0:
        if len(pool) <= max_available:
            parts.append(f"{available_label}: {', '.join(pool)}")
        else:
            shown = ", ".join(pool[:max_available])
            parts.append(
                f"{available_label} ({max_available} of {len(pool)}): {shown}, ..."
            )
    elif not pool and empty_hint:
        parts.append(empty_hint)

    if extra_hint:
        parts.append(extra_hint)

    return " ".join(parts)
